"""Local FP32 E5 inference and transactional, content-addressed embedding cache."""

import hashlib
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl

from .encoder_assets import assets
from .experiment import fingerprint

NAMES = [
    "cosine",
    "rank",
    "percentile",
    "diff_max",
    "diff_mean",
    "zscore",
    "times_pctr",
    "times_bm25",
    "times_word",
    "times_char",
]
COLUMNS = ["f6_" + n for n in NAMES]


def pool(hidden, mask):
    masked = np.einsum("btd,bt->bd", hidden, mask.astype(np.float32))
    return masked / np.maximum(np.linalg.norm(masked, axis=1, keepdims=True), 1e-12)


class Encoder:
    def __init__(self, name, directory):
        import os

        os.environ["RAYON_NUM_THREADS"] = "4"
        import onnxruntime as ort
        import tokenizers
        from tokenizers import Tokenizer

        from .runtime import digest

        root, spec = assets(name)
        self.dim = spec["dimension"]
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=96)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML GPU provider required")
        self.session = ort.InferenceSession(
            str(root / "model.onnx"),
            sess_options=options,
            providers=[("DmlExecutionProvider", {"device_id": 0})],
        )
        if self.session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML session unavailable")
        self.spec = spec | {
            "max_length": 96,
            "pool": "masked mean, L2",
            "prefixes": ["query: ", "passage: "],
            "precision": "float32",
            "onnxruntime": ort.__version__,
            "tokenizers": tokenizers.__version__,
            "implementation": digest(Path(__file__)),
        }
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / (fingerprint(self.spec) + ".sqlite3")
        self.batch = 96

    def batch_encode(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        arrays = {
            key: np.asarray([getattr(e, attr) for e in encoded], dtype=np.int64)
            for key, attr in (
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            )
        }
        inputs = {n.name: arrays[n.name] for n in self.session.get_inputs()}
        hidden = self.session.run(None, inputs)[0]
        if hidden.ndim != 3 or hidden.shape[-1] != self.dim:
            raise ValueError("Unexpected ONNX output schema")
        return pool(hidden, arrays["attention_mask"])

    def vectors(self, texts, role):
        keys = [hashlib.sha256((role + t).encode()).digest() for t in texts]
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        conn = sqlite3.connect(self.path, timeout=60)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (k BLOB PRIMARY KEY,v BLOB NOT NULL,h BLOB NOT NULL) WITHOUT ROWID"
            )
            for start in range(0, len(keys), 512):
                chunk = keys[start : start + 512]
                found = {
                    k: (v, h)
                    for k, v, h in conn.execute(
                        "SELECT k,v,h FROM embeddings WHERE k IN ("
                        + ",".join("?" * len(chunk))
                        + ")",
                        chunk,
                    )
                }
                missing = []
                for i, k in enumerate(chunk, start):
                    if k in found:
                        v, h = found[k]
                        if len(v) != 4 * self.dim or hashlib.sha256(v).digest() != h:
                            raise ValueError("Embedding cache checksum mismatch")
                        out[i] = np.frombuffer(v, np.float32)
                    elif texts[i]:
                        missing.append(i)
                while missing:
                    ids = missing[: self.batch]
                    try:
                        vec = self.batch_encode([role + texts[i] for i in ids])
                    except Exception as exc:
                        if self.batch < 2 or not any(
                            s in str(exc).lower()
                            for s in (
                                "out of memory",
                                "e_outofmemory",
                                "8007000e",
                                "allocate memory",
                            )
                        ):
                            raise
                        self.batch = max(1, self.batch // 2)
                        continue
                    if not np.allclose(np.linalg.norm(vec, axis=1), 1, atol=2e-5):
                        raise ValueError("Invalid embedding norms")
                    if shutil.disk_usage(self.path.parent).free < 2_000_000_000:
                        raise OSError("Insufficient embedding cache space")
                    rows = []
                    for i, value in zip(ids, vec, strict=True):
                        v = value.tobytes()
                        rows.append((keys[i], v, hashlib.sha256(v).digest()))
                        out[i] = value
                    with conn:
                        conn.executemany("INSERT OR IGNORE INTO embeddings VALUES (?,?,?)", rows)
                    missing = missing[len(ids) :]
        finally:
            conn.close()
        return out

    def scores(self, frame):
        arrays = []
        for col, role in (("query", "query: "), ("title", "passage: ")):
            texts = frame[col].fill_null("").str.strip_chars()
            unique = texts.unique(maintain_order=True)
            index = pl.DataFrame({col: unique}).with_row_index("i")
            ids = (
                texts.to_frame()
                .join(index, on=col, how="left", validate="m:1", maintain_order="left")["i"]
                .to_numpy()
            )
            arrays.append((ids, self.vectors(unique.to_list(), role)))
        (qi, q), (ti, t) = arrays
        out = np.empty(len(frame), dtype=np.float32)
        for start in range(0, len(frame), 8192):
            s = slice(start, start + 8192)
            out[s] = np.einsum("ij,ij->i", q[qi[s]], t[ti[s]])
        return out


def attach(frame, scores):
    x = pl.col("f6_cosine")
    rank = x.rank(descending=True).over("search_id")
    size = pl.len().over("search_id")
    mean = x.mean().over("search_id")
    std = x.std(ddof=0).over("search_id")
    values = [
        rank,
        (rank - 1) / (size - 1).clip(lower_bound=1),
        x.max().over("search_id") - x,
        x - mean,
        pl.when(std > 1e-7).then((x - mean) / std).otherwise(0),
        *(x * pl.col(c) for c in ("pctr", "f5_bm25", "f5_word_tfidf", "f5_char_tfidf")),
    ]
    return frame.with_columns(pl.Series("f6_cosine", scores)).with_columns(
        v.cast(pl.Float32).alias(n) for v, n in zip(values, COLUMNS[1:], strict=True)
    )
