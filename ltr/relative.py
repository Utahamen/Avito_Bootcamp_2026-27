"""Query-local features computed without labels."""

import polars as pl

GROUP = "search_id"
F1_INPUTS = ("price", "pctr", "item_age_days")
F1_STATS = (
    "mean",
    "median",
    "std",
    "min",
    "max",
    "rank",
    "percentile_rank",
    "relative_mean",
    "relative_median",
    "diff_min",
    "diff_max",
    "zscore",
)
F1 = [f"f1_{x}_{stat}" for x in F1_INPUTS for stat in F1_STATS] + [
    "f1_search_size",
    "f1_category_count",
    "f1_location_count",
    "f1_category_share",
    "f1_location_share",
]
F7_INPUTS = (
    "bm25",
    "word_tfidf",
    "char_tfidf",
    "query_coverage",
    "jaccard",
    "ratio",
    "partial_ratio",
    "token_sort_ratio",
    "token_set_ratio",
)
F7_STATS = ("rank", "percentile_rank", "mean", "max", "std", "diff_max", "zscore")
F7 = [f"f7_{x}_{stat}" for x in F7_INPUTS for stat in F7_STATS] + [
    f"f7_{x}_times_pctr" for x in F7_INPUTS[:4]
]


def statistics(x, descending):
    n = pl.len().over(GROUP)
    avg, med = x.mean().over(GROUP), x.median().over(GROUP)
    sd = x.std(ddof=0).over(GROUP)
    low, high = x.min().over(GROUP), x.max().over(GROUP)
    rank = x.rank(method="average", descending=descending).over(GROUP)
    return {
        "mean": avg,
        "median": med,
        "std": sd,
        "min": low,
        "max": high,
        "rank": rank,
        "percentile_rank": pl.when(n == 1).then(0).otherwise((rank - 1) / (n - 1)),
        "relative_mean": pl.when(avg != 0).then(x / avg),
        "relative_median": pl.when(med != 0).then(x / med),
        "diff_min": x - low,
        "diff_max": high - x,
        "zscore": pl.when(n == 1)
        .then(0)
        .when(x.is_null())
        .then(None)
        .when(sd == 0)
        .then(0)
        .otherwise((x - avg) / sd),
    }


def f1(frame):
    exprs = []
    for col in F1_INPUTS:
        x = pl.col(col)
        stats = statistics(pl.when(x.is_finite()).then(x), descending=col == "pctr")
        exprs.extend(stats[key].alias(f"f1_{col}_{key}") for key in F1_STATS)
    n = pl.len().over(GROUP)
    exprs.append(n.alias("f1_search_size"))
    for col, label in (("category", "category"), ("location_id", "location")):
        x = pl.col(col)
        exprs.append(x.drop_nulls().n_unique().over(GROUP).alias(f"f1_{label}_count"))
        exprs.append(
            pl.when(x.is_not_null()).then(pl.len().over(GROUP, col) / n).alias(f"f1_{label}_share")
        )
    return derived(frame, exprs)


def f7(frame):
    exprs = []
    for col in F7_INPUTS:
        stats = statistics(pl.col(f"f5_{col}"), descending=True)
        exprs.extend(stats[key].alias(f"f7_{col}_{key}") for key in F7_STATS)
    exprs.extend(
        (pl.col(f"f5_{x}") * pl.col("pctr")).alias(f"f7_{x}_times_pctr") for x in F7_INPUTS[:4]
    )
    return derived(frame, exprs)


def derived(frame, exprs):
    out = frame.with_columns(e.cast(pl.Float32).alias(e.meta.output_name()) for e in exprs)
    return out.with_columns(
        pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name)
        for name in (e.meta.output_name() for e in exprs)
    )
