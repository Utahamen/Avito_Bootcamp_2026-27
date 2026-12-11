"""Tabular baseline and a small, untrained within-search feature block."""

import polars as pl

from .data import SCHEMA

BASE = [c for c in SCHEMA if c not in {"day", "search_id", "item_id", "query", "title"}]


def relative_features(frame: pl.LazyFrame) -> pl.LazyFrame:
    """Keep row order and ties. No fit or cross-search statistics."""
    p = pl.col("pctr")
    price = pl.when(pl.col("price") > 0).then(pl.col("price").log())
    n = pl.len().over("search_id")
    return frame.with_columns(
        n.alias("search_size"),
        (p - p.max().over("search_id")).alias("pctr_minus_best"),
        (
            (p.rank(method="average", descending=True).over("search_id") - 1)
            / (n - 1).clip(lower_bound=1)
        ).alias("pctr_relative_rank"),
        (price - price.median().over("search_id")).alias("log_price_minus_median"),
    )
