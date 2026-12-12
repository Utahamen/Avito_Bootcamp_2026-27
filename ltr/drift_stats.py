"""Distribution diagnostics with separate impression and search views."""

from itertools import combinations

import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from .data import KEY
from .experiment_config import NLP
from .feature_pipeline import FeaturePipeline
from .features import BASE

CATEGORICAL = ("category", "location_id")
PERSONAL = {
    "user_known",
    "user_history_present",
    *(c for c in BASE if c.startswith(("user_", "price_vs_user"))),
}
FEATURE_SETS = ["F0", "F1", "F5", "F7", "F3"]


def sample_searches(frame, cap, seed):
    if cap is None:
        return frame
    ids = (
        frame.select("search_id")
        .unique()
        .with_columns(pl.col("search_id").hash(seed).alias("_hash"))
        .sort("_hash", "search_id")
        .head(cap)
    )
    return frame.join(ids.select("search_id"), on="search_id", how="semi", maintain_order="left")


def feature_views(reference, others, cfg, identity, cache_scope):
    pipe = FeaturePipeline(
        {
            "features": FEATURE_SETS,
            "nlp": NLP | cfg.get("nlp", {}),
            "seed": cfg["seed"],
            "cache": {"directory": cfg["cache"], "features": True},
        },
        identity,
        {"fold": cache_scope, "fraction": 1},
    )
    frames = pipe.transform_parts(reference, **others)
    return {
        key: frame.select(*KEY, *pipe.columns).rename({"f1_search_size": "search_size"})
        for key, frame in frames.items()
    }


def family(name):
    if name in PERSONAL or name.startswith("f3_"):
        return "personal"
    if name.startswith(("f1_", "f7_")) or name == "search_size":
        return "within_search"
    if name.startswith("f5_"):
        return "text"
    if name in CATEGORICAL:
        return "categorical"
    return "listing"


def numerical(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return {
            "psi": None,
            "ks": None,
            "wasserstein": None,
            "median_reference": None,
            "median_other": None,
        }
    edges = np.unique(np.quantile(a, np.linspace(0, 1, 11))[1:-1])
    if a.min() == a.max():
        edges = np.array([a[0], np.nextafter(a[0], np.inf)])
    bins = np.r_[-np.inf, edges, np.inf]
    p, q = (np.histogram(x, bins)[0].astype(float) for x in (a, b))
    p, q = (np.maximum(x / x.sum(), 1e-6) for x in (p, q))
    p, q = p / p.sum(), q / q.sum()
    return {
        "psi": float(np.sum((q - p) * np.log(q / p))),
        "ks": float(ks_2samp(a, b, method="asymp").statistic)
        if min(len(a), len(b)) > 1
        else float(a[0] != b[0])
        if len(a) == len(b) == 1
        else float(ks_2samp(a, b, method="exact").statistic),
        "wasserstein": float(wasserstein_distance(a, b)),
        "median_reference": float(np.median(a)),
        "median_other": float(np.median(b)),
    }


def category_counts(frame, name, query_weighted):
    weight = (1 / pl.len().over("search_id")) if query_weighted else pl.lit(1.0)
    return dict(
        frame.select(name, weight.alias("_weight"))
        .group_by(name)
        .agg(pl.col("_weight").sum())
        .iter_rows()
    )


def categorical(a, b):
    keys = sorted(set(a) | set(b), key=lambda x: (x is None, str(x)))
    pa = np.array([a.get(k, 0) for k in keys])
    pb = np.array([b.get(k, 0) for k in keys])
    pa, pb = pa / pa.sum(), pb / pb.sum()
    known_b = sum(v for k, v in b.items() if k is not None)
    unknown = sum(v for k, v in b.items() if k is not None and k not in a)
    return (
        float(jensenshannon(pa, pb, base=2) ** 2),
        (float(unknown / known_b) if known_b else None),
        [
            {
                "code": k,
                "reference_frequency": float(p),
                "other_frequency": float(q),
                "delta": float(q - p),
            }
            for k, p, q in zip(keys, pa, pb, strict=True)
        ],
    )


def distributions(days, max_frequency_rows):
    metrics, frequencies, profiles = [], [], []
    numeric = [c for c in next(iter(days.values())).columns if c not in {*KEY, *CATEGORICAL}]
    has_value = pl.col(numeric).is_finite().fill_null(False)
    query = {
        d: f.group_by("search_id").agg(
            pl.col(numeric).filter(has_value).mean(),
            (~has_value).mean().name.suffix("_missing_share"),
        )
        for d, f in days.items()
    }
    for d, frame in days.items():
        profiles.append(
            {
                "day": d,
                "rows": len(frame),
                "searches": len(query[d]),
                **{
                    f"min_{c}": frame[c].min()
                    for c in ["user_item_hours_since_view", "user_logcat_hours_since_view"]
                },
                **{
                    f"median_{c}": frame[c].median()
                    for c in ["user_views_7d", "user_logcat_hours_since_view"]
                },
                "median_search_size": query[d]["search_size"].median(),
                "history_share_rows": frame["user_history_present"].mean(),
                "history_share_searches": query[d]["user_history_present"].mean(),
            }
        )
    for left, right in combinations(days, 2):
        for unit, source in (("row", days), ("search", query)):
            a, b = source[left], source[right]
            for name in numeric:
                if name == "search_size" and unit == "row":
                    continue
                am, bm = (
                    1 - a[name].is_finite().fill_null(False).mean(),
                    1 - b[name].is_finite().fill_null(False).mean(),
                )
                missing = {}
                if unit == "search":
                    missing_col = f"{name}_missing_share"
                    ma, mb = a[missing_col].mean(), b[missing_col].mean()
                    missing = {
                        "mean_missing_share_reference": ma,
                        "mean_missing_share_other": mb,
                        "mean_missing_share_delta": mb - ma,
                    }
                metrics.append(
                    {
                        "reference": left,
                        "other": right,
                        "unit": unit,
                        "feature": name,
                        "family": family(name),
                        "missing_reference": am,
                        "missing_other": bm,
                        "missing_delta": bm - am,
                        **missing,
                        **numerical(a[name].to_numpy(), b[name].to_numpy()),
                    }
                )
            for name in CATEGORICAL:
                ac = category_counts(days[left], name, unit == "search")
                bc = category_counts(days[right], name, unit == "search")
                js, unknown, details = categorical(ac, bc)
                am, bm = ac.get(None, 0) / sum(ac.values()), bc.get(None, 0) / sum(bc.values())
                meta = {
                    "reference": left,
                    "other": right,
                    "unit": unit,
                    "feature": name,
                    "family": "categorical",
                }
                metrics.append(
                    meta
                    | {
                        "js": js,
                        "unknown_other": unknown,
                        "missing_reference": am,
                        "missing_other": bm,
                        "missing_delta": bm - am,
                    }
                )
                for item in sorted(details, key=lambda r: -abs(r["delta"]))[:max_frequency_rows]:
                    frequencies.append(meta | item)
    return metrics, frequencies, profiles
