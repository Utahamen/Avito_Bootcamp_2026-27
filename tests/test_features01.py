import sqlite3

import numpy as np
import polars as pl
import pytest

from ltr.history_features import COVERAGE, FREQ, ExposureHistory
from ltr.lexical_extra import LexicalExtra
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


def test_strict_history_counts_order_and_target_independence():
    d = data()
    groups = ["F4_FREQ", "F4_COVERAGE"]
    h = ExposureHistory(d.head(3))
    out = h.transform(d, groups)
    assert out.select(d.columns).equals(d)
    assert out["f4_item_count"].to_list() == [0, 0, 1, 2]
    assert out["f4_query_count"].to_list() == [0, 0, 1, 2]
    assert out["f4_item_share"].to_list() == pytest.approx([0, 0, 0.5, 2 / 3])
    assert out["f4_query_share"].to_list() == [0, 0, 1, 1]
    assert out["f4_location_unknown"].to_list() == [1, 1, 0, 1]
    assert out["f4_history_rows"].to_list() == [0, 0, 2, 3]
    assert (
        ExposureHistory(d.drop("target").reverse())
        .transform(d.reverse(), groups)
        .reverse()
        .select(FREQ + COVERAGE)
        .equals(out.select(FREQ + COVERAGE))
    )
    later = d.tail(1).with_columns(pl.lit(4).cast(pl.Int64).alias("day"))
    assert h.transform(pl.concat([d.tail(1), later]), groups)["f4_item_count"].to_list() == [2, 2]


def test_empty_and_train_fitted_lemma_idf():
    d = data()
    state = LexicalExtra(d.head(2))
    before = dict(state.df)
    out = state.transform(d)
    assert state.df == before and out.height == d.height
    assert out["nlp_lemma_coverage"].to_list() == [1, 0, 1, 1]
    assert state.features(None, None)[0] == 0
    assert state.features("AB 12", "AB-12")[4]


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


def test_release_restored_state_matches_research(tmp_path):
    from ltr.feature_pipeline import FeaturePipeline
    from ltr.personal import INPUTS
    from ltr.release_worker import build_matrix, state_for

    d = data().with_columns(pl.lit(1.0).alias(k) for k in INPUTS if k not in data().columns)
    cfg = {
        "features": ["F4_FREQ", "F4_COVERAGE", "NLP_EXTRA"],
        "nlp": {},
        "seed": 42,
        "cache": {"directory": str(tmp_path), "features": False},
    }
    pipe = FeaturePipeline(cfg, {"data_sha256": "synthetic"}, {"fold": "B", "fraction": 1})
    t, v = d.head(3), d.tail(1)
    reference = pipe.transform_parts(t, valid=v)
    job = {
        "fit_identity": {
            "train_sha256": "synthetic",
            "train_days": [0, 1],
            "code_sha256": "example",
            "libraries": {},
        },
        "shared": str(tmp_path),
    }
    _, sha = state_for(job, pipe, t)
    restored, again = state_for(job, pipe)
    assert sha == again
    for frame, role in ((t, "train"), (v, "valid")):
        actual = build_matrix(job, pipe, restored, sha, frame, role)
        assert reference[role].equals(actual)


@pytest.mark.parametrize(("name", "group"), [("small", "F6_SMALL"), ("base", "F6_BASE")])
def test_semantic_release_restore_and_batch_equivalence(tmp_path, monkeypatch, name, group):
    import os

    from ltr.experiment_config import NLP
    from ltr.feature_pipeline import FeaturePipeline
    from ltr.personal import INPUTS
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
        "features": ["F5", group],
        "nlp": NLP,
        "seed": 42,
        "cache": {"directory": str(tmp_path), "features": False},
    }
    pipe = FeaturePipeline(cfg, {"data_sha256": "synthetic"}, {"fold": "B", "fraction": 1})
    t, v = d.head(3), d.tail(1)
    encoder = Encoder(name, tmp_path / "vectors")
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
    restored, again = state_for(job, pipe)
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


def test_semantic_schema_requirements():
    from ltr.experiment_config import validate_text_groups

    for invalid in (["F6_SMALL"], ["F5", "F6_SMALL", "F6_BASE"]):
        with pytest.raises(ValueError):
            validate_text_groups(invalid)
