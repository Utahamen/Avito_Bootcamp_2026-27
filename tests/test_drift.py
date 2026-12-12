import numpy as np
import polars as pl
import pytest

from ltr.drift_adversarial import (
    domain_frame,
    domain_weights,
    features_for,
    permute_groups,
    split_searches,
)
from ltr.drift_ranking import segment_metadata, segment_scores, temporal_contributions
from ltr.drift_stats import categorical, distributions, numerical, sample_searches
from ltr.metrics import per_search


def test_numeric_and_categorical_shift():
    assert numerical([0, 0, np.nan], [0, 0])["psi"] == 0
    shifted = numerical([1, 1], [3, 3])
    assert shifted["psi"] > 0
    assert shifted["ks"] == 1
    assert shifted["wasserstein"] == 2
    assert numerical([np.nan], [1])["psi"] is None
    js, unknown, categories = categorical({1: 1}, {2: 2, None: 1})
    assert js == pytest.approx(1)
    assert unknown == 1
    assert sum(c["delta"] for c in categories) == pytest.approx(0)


def test_distribution_separates_impressions_and_queries_with_partial_missing():
    a = pl.DataFrame(
        {
            "search_id": ["large", "large", "large", "small"],
            "item_id": ["i1", "i2", "i3", "i4"],
            "category": [1, 1, 1, 2],
            "location_id": [1, 1, 1, 1],
            "pctr": [None, 0.1, 0.1, 0.9],
            "search_size": [3, 3, 3, 1],
            "user_history_present": [0, 0, 0, 1],
            "user_views_7d": [0, 0, 0, 1],
            "user_item_hours_since_view": [None, None, None, 12.0],
            "user_logcat_hours_since_view": [None, None, None, 12.0],
        }
    )
    rows, freqs, profiles = distributions({0: a, 1: a}, 10)
    pctr = {r["unit"]: r for r in rows if r["feature"] == "pctr"}
    assert pctr["row"]["missing_reference"] == 0.25
    assert pctr["search"]["missing_reference"] == 0
    assert pctr["search"]["mean_missing_share_reference"] == pytest.approx(1 / 6)
    assert profiles[0]["median_search_size"] == 2
    cat = {
        r["unit"]: r["reference_frequency"]
        for r in freqs
        if r["feature"] == "category" and r["code"] == 1
    }
    assert cat == pytest.approx({"row": 0.75, "search": 0.5})


def test_domain_disjointness_balance_and_permutation():
    a = pl.DataFrame({"search_id": ["a", "a", "b", "c"], "x": [1, 2, 3, 4]})
    b = pl.DataFrame({"search_id": ["d", "d", "e"], "x": [5, 6, 7]})
    train, holdout = split_searches(a, 0.5, 42)
    assert set(train["search_id"]).isdisjoint(holdout["search_id"])
    assert (
        split_searches(a.reverse(), 0.5, 42)[1]["search_id"]
        .sort()
        .equals(holdout["search_id"].sort())
    )
    assert sample_searches(a.lazy(), 1, 42).collect()["search_id"].n_unique() == 1
    aligned = domain_frame(a, b)
    weights = domain_weights(aligned)
    assert sum(weights[: len(a)]) == pytest.approx(sum(weights[len(a) :]))
    assert weights[0] + weights[1] == pytest.approx(weights[2])
    order = permute_groups(aligned, np.random.default_rng(42))
    assert sorted(order) == list(range(len(aligned)))
    assert aligned["search_id"][int(order[0])] == aligned["search_id"][int(order[1])]
    with pytest.raises(ValueError, match="both domains"):
        domain_frame(a, a)
    cols = [
        "item_id",
        "search_id",
        "user_id",
        "day",
        "target",
        "query",
        "title",
        "price",
        "pctr",
        "user_views_7d",
        "f3_recency",
    ]
    assert features_for(cols, "without_personal") == ["price", "pctr"]
    assert features_for(cols, "with_personal") == cols[7:]


def test_rank_segments_follow_official_cohort_and_decompose_differences():
    rows = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "c"],
            "item_id": ["x", "y", "x", "z"],
            "category": [1, 2, 2, 3],
            "user_known": [1, 1, 1, 0],
            "user_history_present": [1, 1, 0, 0],
            "user_logcat_hours_since_view": [24.0, 100.0, None, None],
            "target": [3, 0, 1, 0],
            "score": [0.1, 0.9, 0.3, 0.1],
        }
    )
    metadata = segment_metadata(rows, pl.DataFrame({"item_id": ["x"]}))
    meta = metadata.filter(pl.col("search_id") == "a").row(0, named=True)
    assert (meta["category"], meta["earlier_items"], meta["recency"]) == ("mixed", "mixed", "0–24h")
    scores = {
        "cat-classifier": per_search(rows),
        "pairs-ab": per_search(rows.with_columns(-pl.col("score"))),
    }
    global_scores, segments = segment_scores(scores, metadata, "A", 2)
    action = [s for s in segments if s["axis"] == "action" and s["model"] == "pairs-ab"]
    assert {s["segment"]: s["searches"] for s in action} == {"contact": 1, "positive_no_contact": 1}
    delta = global_scores[1]["ndcg"] - global_scores[0]["ndcg"]
    assert sum(s["contribution_vs_baseline"] for s in action) == pytest.approx(delta)

    equalized = scores | {"pairs-ab": scores["cat-classifier"]}
    _, new = segment_scores(equalized, metadata, "B", 3)
    result = temporal_contributions(segments + new)
    changes = [r for r in result if r["model"] == "pairs-ab" and r["axis"] == "action"]
    assert sum(r["mix_contribution"] for r in changes) == 0
    assert sum(r["within_segment_contribution"] for r in changes) == pytest.approx(-delta)
