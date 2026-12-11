import math

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from ltr.features import BASE, relative_features
from ltr.splits import label_cutoff, temporal_split


def test_relative_features_no_target_no_cross_group_dependency():
    d = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "a"],
            "item_id": ["2", "1", "1", "3"],
            "pctr": [0.4, 0.4, 0.8, 0.2],
            "price": [10, 40, 0, None],
            "target": [1, 0, 0, 3],
        }
    )
    assert len(BASE) == 15 and not set(BASE).intersection({"target", "search_id", "item_id", "day"})
    result = relative_features(d.lazy()).collect()
    assert_frame_equal(result.select(d.columns), d)
    assert result["search_size"].to_list() == [3, 3, 1, 3]
    assert result["pctr_relative_rank"].to_list() == [0.25, 0.25, 0.0, 1.0]
    assert result["pctr_minus_best"].to_list() == [0.0, 0.0, 0.0, -0.2]
    assert result["log_price_minus_median"].to_list()[:2] == pytest.approx(
        [-math.log(2), math.log(2)]
    )
    assert result["log_price_minus_median"].to_list()[2:] == [None, None]
    other = d.filter(pl.col("search_id") == "a").drop("target").reverse()
    assert_frame_equal(
        relative_features(other.lazy()).collect().reverse(),
        result.filter(pl.col("search_id") == "a").drop("target"),
    )


def test_complete_searches_and_gap():
    d = pl.LazyFrame({"day": [0, 0, 1, 2, 3], "search_id": ["a", "a", "b", "c", "d"]})
    assert label_cutoff(4) == 2
    train, valid = temporal_split(d, [0, 1], 3)
    assert train.collect()["search_id"].to_list() == ["a", "a", "b"]
    assert valid.collect()["search_id"].to_list() == ["d"]
    for days in ([0, 2], [0, 3], [], [-1]):
        with pytest.raises(ValueError):
            temporal_split(d, days, 3)
    with pytest.raises(ValueError, match="Missing"):
        temporal_split(d, [0], 4)
    with pytest.raises(ValueError, match="crosses"):
        temporal_split(d.with_columns(pl.lit("a").alias("search_id")), [0], 3)
