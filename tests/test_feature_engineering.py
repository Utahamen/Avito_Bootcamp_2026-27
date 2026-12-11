import math

import numpy as np
import polars as pl
import pytest

from ltr.experiment import baseline_for, ranking
from ltr.experiment_config import NLP, load
from ltr.feature_pipeline import FeaturePipeline
from ltr.features import BASE
from ltr.relative import F1, F7, f1
from ltr.screen_models import ModelData, fit, predict
from ltr.text_features import F5, LEXICAL, TextFeatures, lexical, tokenise


def examples():
    return pl.DataFrame(
        {
            "search_id": ["a", "a", "a", "b"],
            "item_id": ["1", "2", "3", "1"],
            "price": [0.0, 0.0, None, 400.0],
            "pctr": [0.2, 0.2, 0.1, 0.4],
            "item_age_days": [3.0, 7.0, 6.0, 0.0],
            "category": [1, 1, None, 2],
            "location_id": [3, 4, 3, 7],
            "target": [0, 1, 3, 0],
            "query": ["Ёлка AB-12", None, "IP 20", "test"],
            "title": ["елка ab-12", "iphone", None, "Test 500"],
        }
    )


def scores(query, title):
    return dict(zip(LEXICAL, lexical(tokenise(query), tokenise(title)), strict=True))


def test_relative_ties_singleton_and_zeros():
    out = f1(examples())
    assert out.height == 4
    assert out["f1_pctr_rank"].to_list() == [1.5, 1.5, 3.0, 1.0]
    assert out["f1_pctr_percentile_rank"].to_list() == [0.25, 0.25, 1.0, 0.0]
    assert out["f1_price_relative_mean"].to_list() == [None, None, None, 1.0]
    assert out["f1_price_zscore"].to_list() == [0.0, 0.0, None, 0.0]
    assert out["f1_category_count"].to_list() == [1.0, 1.0, 1.0, 1.0]
    assert out["f1_category_share"].to_list()[:2] == pytest.approx([2 / 3, 2 / 3])
    assert out["f1_item_age_days_rank"].to_list() == [1.0, 3.0, 2.0, 1.0]


def test_empty_unicode_typo_and_technical_tokens():
    empty = scores(None, "  ")
    assert empty["query_missing"] and empty["title_missing"]
    assert not empty["exact_match"] and empty["ratio"] == 0
    exact = scores(" ЁЛКА  ＡＢ-１２ ", "елка ab-12")
    assert exact["exact_match"] and exact["alnum_match"] and exact["number_coverage"] == 1
    assert exact["first_token_match"] and exact["jaccard"] == 1 and not exact["number_mismatch"]
    typo = scores("Iphone 12", "iphnoe 13")
    assert 0 < typo["ratio"] < 1 and typo["number_mismatch"] and typo["number_coverage"] == 0
    assert scores("Модель ZX.50", "деталь zx.50 + кабель")["alnum_match"]


def test_tfidf_and_bm25_train_only():
    train = pl.DataFrame(
        {"query": ["red", "blue", "red"], "title": ["red apple", "blue", "red apple"]}
    )
    tx = TextFeatures(train, NLP | {"batch_size": 1})
    valid = pl.DataFrame(
        {"query": ["red", "blue", "zebra"], "title": ["red apple", "blue", "zebra"]}
    )
    pred = tx.transform(valid)
    assert pred["f5_bm25"][0] == pytest.approx(
        math.log(2) * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
    )
    assert pred["f5_word_tfidf"][1] == pytest.approx(1)
    assert pred["f5_char_tfidf"][1] == pytest.approx(1)
    assert pred["f5_word_tfidf"][2] == pred["f5_char_tfidf"][2] == pred["f5_bm25"][2] == 0
    different = TextFeatures(pl.DataFrame({"query": ["zebra"], "title": ["zebra"]}), NLP)
    assert different.transform(valid)["f5_word_tfidf"][2] == pytest.approx(1)


def test_pipeline_cache_order_no_labels_and_isolation(tmp_path):
    train = examples()
    test = train.reverse().drop("target")
    cfg = {
        "features": ["F0", "F1", "F5", "F7"],
        "nlp": NLP,
        "seed": 42,
        "cache": {"directory": str(tmp_path), "features": True},
    }

    def pipeline(fold):
        return FeaturePipeline(
            cfg, {"data_sha256": "data", "code_sha256": "code"}, {"fold": fold, "fraction": 1}
        )

    first = pipeline("A")
    fresh = first.transform_parts(train, test=test)
    second = pipeline("A")
    again = second.transform_parts(train.with_columns(pl.lit(3).alias("target")), test=test)
    assert all(x["hit"] for x in second.events)
    assert fresh["test"].equals(again["test"])
    assert fresh["test"].select(test.columns).equals(test)
    assert first.columns == BASE + F1 + F5 + F7
    assert all(c not in first.columns for c in ("target", "search_id", "item_id", "query", "title"))
    assert fresh["test"].get_column("f7_bm25_times_pctr").to_numpy() == pytest.approx(
        fresh["test"]["f5_bm25"].to_numpy() * test["pctr"].to_numpy()
    )
    other = pipeline("B")
    other.transform_parts(train, test=test)
    assert not any(x["hit"] for x in other.events)
    smaller = pipeline("A")
    smaller.transform_parts(train.head(3), test=test)
    assert not any(x["hit"] for x in smaller.events)


def test_config_groups_variants_baseline(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.yaml"
    base = "id: x\ntitle: T\nhypothesis: H\nmodels: {lgb_reg: {params: {num_leaves: [15,31]}}}\n"
    cfg.write_text(base + "features: [F5]\n")
    _, rows = load(cfg)
    assert len(rows) == 4 and rows[0]["axes"] == {"num_leaves": 15}
    cfg.write_text(base + "features: [F0,F7]\n")
    with pytest.raises(ValueError, match="requires"):
        load(cfg)
    common = {
        "experiment": "x",
        "status": "FINISHED",
        "model": "lgb_reg",
        "fraction": 1.0,
        "identity": {"raw_sha256": "raw", "data_sha256": "data", "config_sha256": "c"},
        "metrics": {"positive_searches": 1, "ndcg": 0.3},
    }
    finished = [r | common | {"run_id": str(i) * 32} for i, r in enumerate(rows)]
    assert [r["folds"] for r in ranking(finished)] == ["A+B", "A+B"]
    monkeypatch.setattr("ltr.experiment.records", lambda name: finished)
    assert baseline_for({"run_id": "0" * 32}, "A", "raw", "data")["ndcg"] == 0.3
    with pytest.raises(ValueError):
        baseline_for("x", "A", "raw", "data")


def test_ltr_adapters_text_only_and_f0_contract():
    base = examples()
    frame = TextFeatures(base, NLP).transform(base)
    data = ModelData("logistic", frame, columns=F5, valid=frame)
    model = fit(data, 8, 2, 42)
    assert np.isfinite(predict(model, data, "valid")).all()
    full = base.with_columns(pl.lit(1).alias(k) for k in BASE if k not in base.columns)
    assert list(ModelData("logistic", full).x["train"].columns) == BASE
