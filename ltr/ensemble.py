"""Query-wise score fusion, independent of targets."""

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

KEY = ["search_id", "item_id"]


@dataclass(frozen=True)
class Method:
    name: str
    parameter: float | None = None

    def __post_init__(self):
        if self.name not in {"raw", "minmax", "zscore", "rank", "rrf", "discounted", "median_rank"}:
            raise ValueError(f"Unknown ensemble method: {self.name}")
        if self.name in {"raw", "minmax", "rank", "median_rank"} and self.parameter is not None:
            raise ValueError(f"{self.name} has no parameter")
        if self.parameter is not None and (
            isinstance(self.parameter, bool)
            or not np.isfinite(self.parameter)
            or self.parameter <= 0
        ):
            raise ValueError("Method parameter must be finite and positive")
        if self.name == "rrf" and self.parameter is None:
            raise ValueError("rrf requires k")
        if (
            self.name == "discounted"
            and self.parameter is not None
            and self.parameter != int(self.parameter)
        ):
            raise ValueError("cutoff must be an integer")

    def serial(self):
        return asdict(self)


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


def transform(frame, names, method, rank_frame=None):
    if method.name == "raw":
        return frame.select(names).to_numpy().T.copy()
    group = "search_id"
    size = pl.len().over(group)
    if method.name in {"rank", "rrf", "discounted", "median_rank"}:
        ranked = ranks(frame, names) if rank_frame is None else rank_frame
        base = frame.select(group).hstack(ranked)

        def formula(k):
            r = pl.col(k)
            if method.name in {"rank", "median_rank"}:
                return pl.when(size > 1).then((size - r) / (size - 1)).otherwise(0)
            if method.name == "rrf":
                return 1 / (method.parameter + r)
            discount = 1 / (r + 1).log(2)
            return (
                discount
                if method.parameter is None
                else pl.when(r <= method.parameter).then(discount).otherwise(0)
            )
    else:
        base = frame

        def formula(k):
            x = pl.col(k)
            if method.name == "minmax":
                low = x.min().over(group)
                spread = x.max().over(group) - low
                return pl.when(spread > 0).then((x - low) / spread).otherwise(0)
            spread = x.std(ddof=0).over(group)
            z = pl.when(spread > 0).then((x - x.mean().over(group)) / spread).otherwise(0)
            return z if method.parameter is None else z.clip(-method.parameter, method.parameter)

    return base.select(formula(k).alias(k) for k in names).to_numpy().T.copy()


def weights_array(weights, n):
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or abs(w.sum() - 1) > 1e-10:
        raise ValueError("Weights must be finite, nonnegative and sum to one")
    return w


def component_score(frame, spec):
    """Construct the component score from model outputs, with or without labels."""
    mode = spec.get("score", "saved")
    if mode == "saved":
        return frame
    if mode == "pctr":
        return frame.with_columns(pl.col("pctr").cast(pl.Float64).alias("score"))
    if mode != "contact" or {"p1", "p3"} - set(frame.columns):
        raise ValueError("Contact scoring requires p1 and p3")
    if frame.select(
        pl.any_horizontal(
            *(
                ~(pl.col(k).is_finite() & pl.col(k).is_between(0, 1)).fill_null(False)
                for k in ("p1", "p3")
            )
        ).any()
    ).item():
        raise ValueError("Invalid component probability")
    return frame.with_columns((pl.col("p1") + spec["contact_gain"] * pl.col("p3")).alias("score"))


def compact_spec(spec):
    """Keep the original order and positive weights without renormalizing them."""
    names = spec["order"]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate ensemble component IDs")
    weights = weights_array(spec["weights"], len(names))
    active = [i for i, w in enumerate(weights) if w > 0]
    pairs = [(names[i], float(weights[i])) for i in active]
    result = spec | {"order": [k for k, _ in pairs], "weights": [w for _, w in pairs]}
    if "numerical_layout" in spec:
        layout_slots(spec["numerical_layout"], len(names))
        if len(active) != len(names):
            raise ValueError("An already compact numerical layout requires positive weights")
    elif len(active) != len(names):
        # Retain only the original positions, not the definitions of inactive models.
        result["numerical_layout"] = {"size": len(names), "slots": active}
    if "families" in spec:
        if "numerical_layout" in spec or len(active) != len(names):
            raise ValueError("Family fusion requires positive leaf weights and no numerical layout")
        family_members(result)
    if "components" in spec:
        result["components"] = {k: spec["components"][k] for k, _ in pairs}
    return result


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


def family_members(spec):
    """Validate disjoint, named leaf groups. Other leaves act as singleton families."""
    names = set(spec["order"])
    families = spec["families"]
    if not isinstance(families, dict) or not families:
        raise ValueError("Expected named ensemble families")
    seen = set()
    for alias, family in families.items():
        if alias in names | set(KEY) | {"target", "score"} or not isinstance(alias, str):
            raise ValueError("Invalid ensemble family name")
        if not isinstance(family, dict) or set(family) != {"order", "method"}:
            raise ValueError("Expected family order and method")
        leaves = family["order"]
        if not isinstance(leaves, list) or len(leaves) < 2 or len(set(leaves)) != len(leaves):
            raise ValueError("Family requires at least two distinct leaves")
        if not set(leaves) <= names - seen:
            raise ValueError("Families must have disjoint known leaves")
        Method(**family["method"])
        seen.update(leaves)
    return seen


def blend_families(frame, spec):
    seen = family_members(spec)
    weights = dict(
        zip(spec["order"], weights_array(spec["weights"], len(spec["order"])), strict=True)
    )
    values = frame
    for alias, family in spec["families"].items():
        mass = sum(weights[k] for k in family["order"])
        if mass <= 0:
            raise ValueError("Each family must have positive mass")
        inner = family | {"weights": [weights[k] / mass for k in family["order"]]}
        values = values.with_columns(pl.Series(alias, blend(frame, inner)))
        weights[alias] = mass
    outer = [k for k in weights if k not in seen]
    return blend(
        values, {"order": outer, "weights": [weights[k] for k in outer], "method": spec["method"]}
    )


def blend(frame, spec, *, transforms=None):
    if "families" in spec:
        return blend_families(frame, spec)
    names = spec["order"]
    weights = weights_array(spec["weights"], len(names))
    method = Method(**spec["method"])
    median = method.name == "median_rank"
    input_method = Method("rank") if median else method
    values = (
        transforms(names, input_method) if transforms else transform(frame, names, input_method)
    )
    layout = spec.get("numerical_layout")
    if median:
        if len(names) < 3 or layout is not None or not np.all(weights == weights[0]):
            raise ValueError("Median rank requires at least three equally weighted components")
        return np.median(values, axis=0)
    if layout is None:
        return weights @ values
    size, slots = layout_slots(layout, len(names))
    # Preserve reduction order and floating-point tie handling of the full ensemble.
    # The zero slots are generated here without reading any inactive predictions.
    full = np.zeros((size, values.shape[1]), dtype=values.dtype)
    full[slots] = values
    full_weights = np.zeros(size)
    full_weights[slots] = weights
    return full_weights @ full


def apply_spec(spec, frames):
    """Apply a fixed ensemble with string keys and no target."""
    original = set(spec["order"])
    spec = compact_spec(spec)
    names = spec["order"]
    if not set(names) <= set(frames) <= original:
        raise ValueError("Component IDs do not match specification")
    frames = {k: frames[k] for k in names}
    if "components" in spec:
        frames = {
            k: component_score(frames[k], spec["components"][k]["runs"]["A"]["score_definition"])
            for k in names
        }
    frame = align({k: frames[k] for k in names}, target=False)
    scores = blend(frame, spec)
    if not np.isfinite(scores).all():
        raise ValueError("Fusion yielded non-finite scores")
    return frame.select(KEY).with_columns(pl.Series("score", scores))
