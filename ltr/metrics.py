"""Evaluation follows data/raw/README.md and the official submission packer."""

import numpy as np
import polars as pl

from .data import KEY


def per_search(frame: pl.DataFrame) -> pl.DataFrame:
    """Return one row per eligible search, independent of input row order."""
    y, s = pl.col("target"), pl.col("score")
    if any(frame.schema[k] != pl.String for k in KEY):
        raise TypeError("IDs must be strings for lexicographic ties")
    if frame.select(
        pl.any_horizontal(
            *(pl.col(k).is_null() | (pl.col(k) == "") for k in KEY),
            y.is_null() | ~y.is_in([0, 1, 3]),
            s.is_null() | ~s.is_finite(),
        ).any()
    ).item():
        raise ValueError("Invalid key, label or score")
    if frame.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError("Duplicate search/item pair")

    def dcg(order):
        # Both sort keys are explicit, even when the input groups are interleaved.
        top = y.sort_by([order, "item_id"], descending=[True, False]).head(10)
        discount = pl.int_range(2, pl.len().clip(upper_bound=10) + 2).log(2)
        return (top / discount).sum()

    return (
        frame.group_by("search_id")
        .agg(dcg(s).alias("dcg"), dcg(y).alias("ideal"), (y == 3).any().alias("contact"))
        .filter(pl.col("ideal") > 0)
        .select("search_id", "contact", (pl.col("dcg") / pl.col("ideal")).alias("ndcg"))
        .sort("search_id")
    )


def summarize(groups: pl.DataFrame):
    if groups.is_empty():
        raise ValueError("NDCG undefined: no searches with an action")
    n, contact = pl.col("ndcg"), pl.col("contact")
    return groups.select(
        n.mean(),
        n.filter(contact).mean().alias("contact_ndcg"),
        n.filter(~contact).mean().alias("no_contact_ndcg"),
    ).row(0, named=True)


def paired_interval(a: pl.DataFrame, b: pl.DataFrame, seed=42, draws=2000):
    """Percentile CI on paired query deltas. Only small blocks are resampled at once."""
    if not a["search_id"].equals(b["search_id"]) or a.is_empty():
        raise ValueError("Expected identical ordered non-empty search sets")
    delta = (a["ndcg"] - b["ndcg"]).to_numpy()
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [
            rng.choice(delta, (min(64, draws - i), len(delta))).mean(axis=1)
            for i in range(0, draws, 64)
        ]
    )
    low, high = np.quantile(means, [0.025, 0.975])
    return {"delta": float(delta.mean()), "low": float(low), "high": float(high)}
