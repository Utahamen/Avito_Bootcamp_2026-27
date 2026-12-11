"""Nonlinear and personalized features from the supplied seven-day history."""

import polars as pl

from .relative import derived, statistics

U, I, C = "user_views_7d", "user_item_views_7d", "user_logcat_views_7d"
TI, TC = "user_item_hours_since_view", "user_logcat_hours_since_view"
MED = "user_logcat_median_view_price_7d"
LOG = ("price", "item_age_days", U, I, C, MED, TI, TC)
INPUTS = [*LOG, "pctr", "user_known", "user_history_present"]
HALVES = (6, 24, 72)
RELATIVE = (
    "item_interest_24",
    "category_interest_24",
    "price_affinity",
    "abs_log_price_diff",
    "item_share_user",
)
REL_STATS = ("rank", "percentile_rank", "diff_best", "diff_mean", "zscore")
BLOCKS = {
    "F2_LOG": [f"log_{x}" for x in LOG],
    "F2_LOGIT": ["logit_pctr"],
    "F2_INTER": [
        "pctr_log_price",
        "pctr_log_item_age",
        "log_price_log_item_age",
        "pctr_user_known",
        "pctr_history",
    ],
    "F2_MISSING": [
        "price_missing",
        "price_zero",
        "age_missing",
        "user_unknown",
        "history_missing",
        "item_view_missing",
        "category_view_missing",
        "personal_median_missing",
    ],
    "F3_RATIO": [
        "item_share_user",
        "item_share_category",
        "other_user_views",
        "other_category_views",
        "log_other_user_views",
        "log_other_category_views",
    ],
    "F3_SMOOTH": [
        f"item_share_{den}_{suffix}"
        for den in ("user", "category")
        for suffix in ("smooth_5", "smooth_20", "unavailable")
    ],
    "F3_RECENCY": [f"{scope}_decay_{h}" for scope in ("item", "category") for h in HALVES],
    "F3_INTENSITY": [f"{scope}_interest_{h}" for scope in ("item", "category") for h in HALVES]
    + ["pctr_item_interest_24", "pctr_category_interest_24"],
    "F3_PRICE": [
        "price_diff",
        "abs_price_diff",
        "log_price_diff",
        "abs_log_price_diff",
        "price_affinity",
        "price_above_personal_median",
        "price_below_personal_median",
        "pctr_price_affinity",
    ],
    "F3_RELATIVE": [f"{x}_{s}" for x in RELATIVE for s in REL_STATS],
}
ALIASES = {f: tuple(k for k in BLOCKS if k.startswith(f + "_")) for f in ("F2", "F3")}


def clean(name):
    x = pl.col(name).cast(pl.Float64)
    return pl.when(x.is_finite() & (x >= 0)).then(x)


def observed_pairs():
    seen = pl.col("user_history_present") == 1
    k = clean(I)
    return {
        name: (
            pl.when(seen & (k <= clean(col))).then(k),
            pl.when(seen & (k <= clean(col))).then(clean(col)),
        )
        for name, col in (("user", U), ("category", C))
    }


def fit_priors(train):
    priors = {}
    for name, (k, n) in observed_pairs().items():
        tuples = (
            train.select("search_id", k.alias("k"), n.alias("n")).filter(pl.col("n") > 0).unique()
        )
        average = (
            tuples.group_by("search_id")
            .agg((pl.col("k") / pl.col("n")).mean().alias("r"))
            .select(pl.col("r").mean())
            .item()
        )
        priors[name] = average if average is not None else 0.0
    return priors


def transform(frame, groups, priors=None):
    if not groups:
        return frame
    expr = {}
    p = pl.col("pctr").cast(pl.Float64)
    pc = p.clip(1e-6, 1 - 1e-6)
    logs = {c: clean(c).log1p() for c in LOG}
    seen = (pl.col("user_history_present") == 1).fill_null(False)
    expr.update({f"log_{c}": x for c, x in logs.items()})
    expr.update(
        logit_pctr=(pc / (1 - pc)).log(),
        pctr_log_price=p * logs["price"],
        pctr_log_item_age=p * logs["item_age_days"],
        log_price_log_item_age=logs["price"] * logs["item_age_days"],
        pctr_user_known=p * pl.col("user_known"),
        pctr_history=p * pl.col("user_history_present"),
        price_missing=clean("price").is_null(),
        price_zero=(clean("price") == 0).fill_null(False),
        age_missing=clean("item_age_days").is_null(),
        user_unknown=(pl.col("user_known") != 1).fill_null(True),
        history_missing=~seen,
        item_view_missing=~seen | clean(TI).is_null(),
        category_view_missing=~seen | clean(TC).is_null(),
        personal_median_missing=~seen | clean(MED).is_null() | (clean(MED) <= 0).fill_null(False),
    )
    for name, (k, n) in observed_pairs().items():
        expr[f"item_share_{name}"] = pl.when(n > 0).then(k / n)
        diff = n - k
        expr[f"other_{name}_views"] = diff
        expr[f"log_other_{name}_views"] = diff.log1p()
        if priors is not None:
            mu = priors[name]
            expr[f"item_share_{name}_unavailable"] = n.is_null()
            for alpha in (5, 20):
                expr[f"item_share_{name}_smooth_{alpha}"] = (
                    (k + alpha * mu) / (n + alpha)
                ).fill_null(mu)

    for scope, count, t in (("item", I, TI), ("category", C, TC)):
        for h in HALVES:
            decay = pl.when(seen).then((-math_log2() * clean(t) / h).exp()).fill_null(0)
            interest = pl.when(decay == 0).then(0).otherwise(logs[count] * decay)
            expr[f"{scope}_decay_{h}"] = decay
            expr[f"{scope}_interest_{h}"] = interest
            if h == 24:
                expr[f"pctr_{scope}_interest_24"] = p * interest
    median = pl.when(seen & (clean(MED) > 0)).then(clean(MED))
    diff = clean("price") - median
    logdiff = logs["price"] - median.log1p()
    affinity = (-logdiff.abs()).exp()
    expr.update(
        price_diff=diff,
        abs_price_diff=diff.abs(),
        log_price_diff=logdiff,
        abs_log_price_diff=logdiff.abs(),
        price_affinity=affinity,
        price_above_personal_median=diff > 0,
        price_below_personal_median=diff < 0,
        pctr_price_affinity=p * affinity,
    )
    if "F3_RELATIVE" in groups:
        for name in RELATIVE:
            x = expr[name]
            descending = name != "abs_log_price_diff"
            stats = statistics(x, descending)
            stats.update(
                diff_best=stats["diff_max" if descending else "diff_min"],
                diff_mean=x - stats["mean"],
            )
            expr.update({f"{name}_{s}": stats[s] for s in REL_STATS})
    return derived(
        frame, [expr[name].alias(f"{g.lower()}_{name}") for g in groups for name in BLOCKS[g]]
    )


def math_log2():
    return 0.6931471805599453
