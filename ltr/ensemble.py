"""Query-wise score fusion, independent of targets."""

import numpy as np
import polars as pl

KEY = ["search_id", "item_id"]


def canonical(frame, label, *, target):
    required = [*KEY, "score"] + (["target"] if target else [])
    if set(required) - set(frame.columns) or any(frame.schema[k] != pl.String for k in KEY):
        raise ValueError(f"{label}: expected string search_id/item_id and {required[2:]}")
    if (
        not frame.height
        or frame.select(
            pl.any_horizontal(
                *(pl.col(k).is_null() | (pl.col(k) == "") for k in KEY),
                ~pl.col("score").is_finite().fill_null(False),
                *([~pl.col("target").is_in([0, 1, 3]).fill_null(False)] if target else []),
            ).any()
        ).item()
    ):
        raise ValueError(f"{label}: missing key, invalid target or non-finite score")
    out = frame.select(required).sort(KEY)
    if out.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError(f"{label}: duplicate candidate keys")
    return out.with_columns(pl.col("target").cast(pl.Int8)) if target else out


def align(frames, *, target=True):
    reference = None
    values = {}
    check = KEY + (["target"] if target else [])
    for label, frame in frames.items():
        ordered = canonical(frame, label, target=target)
        candidate = ordered.select(check)
        if reference is None:
            reference = candidate
        elif not reference.equals(candidate):
            raise ValueError(f"{label}: search_id/item_id or target differs from the reference")
        values[label] = ordered["score"].cast(pl.Float64)
    if reference is None:
        raise ValueError("At least one component is required")
    return reference.with_columns(s.alias(k) for k, s in values.items())


def ranks(frame, names):
    return frame.select(
        pl.col(k).rank(method="average", descending=True).over("search_id") for k in names
    )


def layout_slots(layout, count):
    size, slots = layout.get("size"), layout.get("slots")
    if (
        type(size) is not int
        or not count <= size <= 256
        or not isinstance(slots, list)
        or len(slots) != count
        or any(type(i) is not int or not 0 <= i < size for i in slots)
        or slots != sorted(set(slots))
    ):
        raise ValueError("Invalid ensemble numerical layout")
    return size, slots


def blend(frame, spec):
    """Preserve the historical Float64 multiplication order and zero slots."""
    names = spec["order"]
    if spec["method"] != {"name": "rrf", "parameter": 10} or spec["weights"] != [0.5, 0.5]:
        raise ValueError("Both E5-base requires equal-weight RRF k=10")
    ranked = ranks(frame, names)
    values = ranked.select((1 / (10 + pl.col(k))).alias(k) for k in names).to_numpy().T.copy()
    size, slots = layout_slots(spec["numerical_layout"], len(names))
    full = np.zeros((size, values.shape[1]), dtype=values.dtype)
    full[slots] = values
    weights = np.zeros(size)
    weights[slots] = spec["weights"]
    return weights @ full
