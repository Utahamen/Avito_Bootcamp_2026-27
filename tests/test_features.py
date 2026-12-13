import polars as pl
import pytest

from ltr.splits import label_cutoff, temporal_split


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
