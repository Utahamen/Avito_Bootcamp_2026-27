import math

import polars as pl
import pytest

from ltr.experiment_config import NLP, load
from ltr.feature_pipeline import FeaturePipeline
from ltr.personal import ALIASES, MED, TC, TI, C, I, U, fit_priors, transform


def frame():
    return pl.DataFrame(
        {
            "search_id": ["a", "a", "a", "b"],
            "item_id": ["1", "2", "3", "1"],
            "price": [0.0, 100.0, 200.0, None],
            "item_age_days": [-1.0, 2.0, 3.0, 5.0],
            "pctr": [0.0, 0.5, 1.0, 0.2],
            "user_known": [1, 1, 1, 0],
            "user_history_present": [1, 1, 1, 0],
            U: [10, 10, 10, None],
            I: [2, 2, 6, None],
            C: [4, 4, 4, None],
            MED: [100.0, 100.0, 100.0, None],
            TI: [0.0, 24.0, 48.0, -1.0],
            TC: [0.0, 24.0, 48.0, None],
            "target": [0, 1, 3, 0],
        }
    )


def test_log_missing_recency_interactions_and_price():
    out = transform(frame(), [*ALIASES["F2"], "F3_RECENCY", "F3_INTENSITY", "F3_PRICE"])
    assert out["f2_log_log_price"].to_list() == pytest.approx(
        [0, math.log1p(100), math.log1p(200), None]
    )
    assert out["f2_log_log_item_age_days"][0] is None
    assert out["f2_logit_logit_pctr"].to_list()[:3] == pytest.approx(
        [-math.log(999999), 0, math.log(999999)]
    )
    assert out["f2_missing_price_zero"].to_list() == [1, 0, 0, 0]
    assert out["f2_missing_price_missing"].to_list() == [0, 0, 0, 1]
    assert out["f3_recency_item_decay_24"].to_list() == [1, 0.5, 0.25, 0]
    assert out["f3_intensity_item_interest_24"][1] == pytest.approx(math.log(3) / 2)
    assert out["f3_price_price_affinity"].to_list()[:2] == pytest.approx([1 / 101, 1])
    assert out["f3_price_price_affinity"][3] is None


def test_priors_invalid_counts_and_relative():
    x = frame()
    prior = fit_priors(x)
    assert prior == pytest.approx({"user": 0.4, "category": 0.5})
    out = transform(x, ["F3_RATIO", "F3_SMOOTH", "F3_RELATIVE"], prior)
    assert out["f3_ratio_item_share_category"][2] is None
    assert out["f3_smooth_item_share_category_unavailable"].to_list() == [0, 0, 1, 1]
    assert out["f3_smooth_item_share_user_smooth_5"][0] == pytest.approx(4 / 15)
    assert out["f3_smooth_item_share_user_smooth_5"][3] == pytest.approx(0.4)
    assert out["f3_relative_abs_log_price_diff_rank"][1] == 1
    assert out["f3_relative_item_interest_24_zscore"][3] == 0
    assert fit_priors(x.head(2))["user"] == pytest.approx(0.2)


def test_groups_and_fit_scope(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(
        "id: sample\ntitle: T\nhypothesis: H\nmodels: {cat_reg: {}}\nfeatures: [F2,F2_LOG,F3_SMOOTH]\nresources: {}"
    )
    cfg, _ = load(p)
    assert cfg["resources"]["memory_limit_gb"] == 24
    pipeline = FeaturePipeline(
        cfg, {"data_sha256": "a", "code_sha256": "b"}, {"fold": "A", "fraction": 1}
    )
    assert len(pipeline.columns) == 28 and "target" not in pipeline.columns
    for fold, expected in [(frame().head(2), 0.2), (frame().head(3), 0.4)]:
        out = pipeline.transform_parts(fold, valid=frame().tail(1).drop("target"))["valid"]
        assert out["f3_smooth_item_share_user_smooth_5"][0] == pytest.approx(expected)
    prior = FeaturePipeline(
        cfg | {"features": ["F0", "F1", "F5", "F7"], "nlp": NLP},
        {"data_sha256": "a", "code_sha256": "b"},
        {"fold": "A", "fraction": 1},
    )
    assert len(prior.columns) == 148
