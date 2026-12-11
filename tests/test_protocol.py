from pathlib import Path

import polars as pl
import pytest
import yaml

from ltr.audit import profile
from ltr.splits import temporal_split


def test_plan_only_selects_on_development_days():
    plan = yaml.safe_load(Path("configs/plan.yaml").read_text(encoding="utf-8"))
    d = pl.LazyFrame({"day": range(5), "search_id": list("abcde")})
    for name, fold in plan["folds"].items():
        temporal_split(d, **fold)
        if name in plan["selection_folds"]:
            assert fold["validation_day"] < 4


@pytest.mark.parametrize("days, items", [([0, 1], ["a", "b"]), ([0, 0], ["a", "a"])])
def test_bad_keys_are_rejected(days, items):
    bad = pl.LazyFrame(
        {
            "day": days,
            "search_id": ["s", "s"],
            "item_id": items,
            "query": ["q", "q"],
            "category": [1, 1],
            "user_views_7d": [2, 2],
            "user_known": [1, 1],
            "pctr": [0.1, 0.2],
        }
    )
    with pytest.raises(ValueError, match="cross-day or duplicate"):
        profile(bad, False)
