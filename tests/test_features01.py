import sqlite3

import numpy as np
import polars as pl
import pytest

from ltr.semantic import Encoder, attach, pool


def data():
    return pl.DataFrame(
        {
            "day": [0, 0, 1, 3],
            "search_id": ["a", "a", "b", "d"],
            "item_id": ["1", "2", "1", "1"],
            "category": [1, 1, 1, 1],
            "location_id": [2, 2, 2, None],
            "query": [" КОТ ", "кот", "кот", "КОТ"],
            "title": ["рыжие коты", None, "кот", "чёрный кот"],
            "target": [1, 0, 3, 1],
        }
    )


def test_pool_cosine_and_relative_values():
    h = np.array([[[3.0, 4.0], [90.0, 10.0]], [[0.0, 1.0], [0.0, 3.0]]], dtype=np.float32)
    e = pool(h, np.array([[1, 0], [1, 1]]))
    assert np.allclose(e, [[0.6, 0.8], [0, 1]]) and np.dot(e[0], e[1]) == pytest.approx(0.8)
    d = (
        data()
        .head(2)
        .with_columns(
            pl.lit(0.5).alias(c) for c in ("pctr", "f5_bm25", "f5_word_tfidf", "f5_char_tfidf")
        )
    )
    out = attach(d, [0.8, 0.4])
    assert out["f6_percentile"].to_list() == [0, 1]
    assert out["f6_times_pctr"].to_list() == pytest.approx([0.4, 0.2])


def test_embedding_cache_resume_and_integrity(tmp_path):
    e = Encoder.__new__(Encoder)
    e.path, e.dim, e.batch = tmp_path / "vectors.sqlite", 2, 1
    calls = []

    def mock(texts):
        calls.extend(texts)
        if texts == ["query: b"]:
            raise KeyboardInterrupt
        return np.array([[0, 1]], dtype=np.float32)

    e.batch_encode = mock
    with pytest.raises(KeyboardInterrupt):
        e.vectors(["a", "b"], "query: ")
    e.batch_encode = lambda texts: np.array([[1, 0]], dtype=np.float32)
    assert e.vectors(["b", "a", ""], "query: ").tolist() == [[1, 0], [0, 1], [0, 0]]
    with sqlite3.connect(e.path) as conn:
        conn.execute("UPDATE embeddings SET h=x'00'")
    with pytest.raises(ValueError, match="checksum"):
        e.vectors(["a"], "query: ")


def test_semantic_release_restore_and_batch_equivalence(tmp_path, monkeypatch):
    import os

    from ltr.feature_pipeline import FeaturePipeline
    from ltr.personal import INPUTS
    from ltr.release_config import NLP
    from ltr.release_worker import build_matrix, state_for

    if os.environ.get("LTR_TEST_LOCAL_ENCODER") != "1":
        pytest.skip("Set LTR_TEST_LOCAL_ENCODER=1 with pinned ONNX assets and DirectML")
    from ltr.semantic import Encoder
    from ltr.text_features import TextFeatures

    d = data().with_columns(
        pl.lit(1.0).alias(k)
        for k in set(INPUTS) | {"price", "pctr", "item_age_days"}
        if k not in data().columns
    )
    cfg = {
        "features": ["F5", "F6_BASE"],
        "nlp": NLP,
        "seed": 42,
        "cache": {"directory": str(tmp_path), "features": False},
    }
    pipe = FeaturePipeline(cfg, {"data_sha256": "synthetic"}, {"fold": "B", "fraction": 1})
    t, v = d.head(3), d.tail(1)
    encoder = Encoder("base", tmp_path / "vectors")
    monkeypatch.setattr("ltr.semantic.Encoder", lambda *_: encoder)
    job = {
        "fit_identity": {
            "train_sha256": "synthetic",
            "train_days": [0, 1],
            "code_sha256": "example",
            "libraries": {},
        },
        "shared": str(tmp_path),
        "feature_cache": False,
    }
    expected = pipe.transform_parts(t, valid=v)
    _, sha = state_for(job, pipe, t)
    restored, again = state_for(job, pipe, expected_sha=sha)
    assert again == sha and isinstance(restored["text"], TextFeatures)
    inference = v.drop("target")
    assert (
        expected["valid"]
        .drop("target")
        .equals(build_matrix(job, pipe, restored, sha, inference, "valid"))
    )
    assert expected["train"]["f6_cosine"][1] == 0
    assert np.allclose(
        encoder.batch_encode(["query: кот", "passage: коты"])[0],
        encoder.batch_encode(["query: кот"])[0],
        atol=1e-4,
    )
    restored["extra"]["encoder"]["revision"] = "invalid"
    with pytest.raises(ValueError, match="state differs"):
        build_matrix(job, pipe, restored, sha, v, "valid")
