"""Only day numbers are observable. Never use targets from the previous day."""

import polars as pl


def label_cutoff(day: int) -> int:
    return day - 2


def temporal_split(frame: pl.LazyFrame, train_days: list[int], validation_day: int):
    if not train_days or min(train_days) < 0 or max(train_days) > label_cutoff(validation_day):
        raise ValueError("Allow one full day for the 24-hour label window")
    train = frame.filter(pl.col("day").is_in(train_days))
    valid = frame.filter(pl.col("day") == validation_day)
    days = set(train.select("day").unique().collect()["day"])
    if days != set(train_days) or valid.limit(1).collect().is_empty():
        raise ValueError("Missing fold day")
    overlap = (
        train.select("search_id")
        .unique()
        .join(valid.select("search_id").unique(), on="search_id", how="semi")
    )
    if not overlap.limit(1).collect().is_empty():
        raise ValueError("A search crosses the fold boundary")
    return train, valid
