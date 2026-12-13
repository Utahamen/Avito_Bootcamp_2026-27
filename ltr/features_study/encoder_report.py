"""Audit cosine metrics from the benchmark cache and bootstrap the fixed sample."""

import hashlib
import sqlite3
from contextlib import closing

from ltr.runtime import configure_values


def cached(path, texts, role, dim):
    import numpy as np

    keys = [hashlib.sha256((role + t).encode()).digest() for t in texts]
    out = np.zeros((len(keys), dim), dtype=np.float32)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for i, (k, text) in enumerate(zip(keys, texts, strict=True)):
            if not text:
                continue
            row = conn.execute("SELECT v,h FROM embeddings WHERE k=?", (k,)).fetchone()
            if row is None or hashlib.sha256(row[0]).digest() != row[1]:
                raise ValueError("Missing or corrupt benchmark vector")
            out[i] = np.frombuffer(row[0], np.float32)
    return out


def evaluate():
    configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
    import numpy as np
    import polars as pl

    from ltr.experiment import fingerprint
    from ltr.experiment_config import FOLDS, NLP
    from ltr.experiment_worker import write_json
    from ltr.feature_pipeline import FeaturePipeline, keys_digest
    from ltr.metrics import paired_interval
    from ltr.screen import SearchMetric, load_fold, ordered_ids, select_ids

    from .analysis import read
    from .run import OUT, STUDY, setup

    t, v = load_fold({"cache": "data/processed", "screen": {"folds": FOLDS}}, "B", text=True)
    ids = ordered_ids(t, 42, "volume")
    t = select_ids(t, ids[: int(len(ids) * 0.3)])
    pipe = FeaturePipeline(
        {
            "features": ["F0", "F1", "F5", "F7"],
            "seed": 42,
            "nlp": NLP,
            "cache": {"directory": "data/processed", "features": True},
        },
        setup(),
        {"fold": "B", "fraction": 0.3},
    )
    parts = pipe.core_parts(t, valid=v)
    f = select_ids(
        parts["valid"], ordered_ids(v, 42, "encoder-benchmark")[: STUDY["encoder_sample_searches"]]
    )
    metric = SearchMetric(f)
    groups = {
        n: metric.groups(f[n].to_numpy()) for n in ("f5_bm25", "f5_word_tfidf", "f5_char_tfidf")
    }
    results = {}
    for name in ("small", "base"):
        a = read(OUT / "encoders" / f"{name}.json")
        if keys_digest(f, ["search_id", "item_id"]) != a["cohort_sha256"]:
            raise ValueError("Benchmark cohort mismatch")
        spec = a["encoder"]
        path = OUT / "benchmark-cache" / (fingerprint(spec) + ".sqlite3")
        q, t = [
            cached(path, f[col].fill_null("").str.strip_chars().to_list(), role, spec["dimension"])
            for col, role in (("query", "query: "), ("title", "passage: "))
        ]
        groups[name] = metric.groups(np.einsum("ij,ij->i", q, t))
        if abs(groups[name]["ndcg"].mean() - a["quality"]["cosine"]["ndcg"]) > 1e-12:
            raise ValueError("Persisted benchmark scores differ")
        results[name] = a
    summary = {
        "benchmarks": results,
        "contact_searches": int(metric.contact.sum()),
        "paired": {
            name + " vs " + ref: paired_interval(groups[name], groups[ref])
            for name, refs in (("small", list(groups)[:3]), ("base", [*list(groups)[:3], "small"]))
            for ref in refs
        },
    }
    if (OUT / "reports/control.json").exists():
        # This resource estimate is generated after the control evaluation.
        stats = (
            pl.scan_parquet("data/processed/train.parquet")
            .select(
                [
                    pl.col(c)
                    .drop_nulls()
                    .str.strip_chars()
                    .filter(pl.col(c).drop_nulls().str.strip_chars() != "")
                    .n_unique()
                    .alias(c)
                    for c in ("query", "title")
                ]
            )
            .collect()
            .row(0)
        )
        summary["five_day_text_counts"] = {"queries": stats[0], "titles": stats[1]}
        for a in results.values():
            a["estimated_seconds_full_five_days"] = sum(stats) / a["unique_per_second"]
    (OUT / "reports").mkdir(exist_ok=True, parents=True)
    write_json(OUT / "reports/encoders.json", summary)


if __name__ == "__main__":
    evaluate()
