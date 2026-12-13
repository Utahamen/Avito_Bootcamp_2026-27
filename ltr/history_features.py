"""Exposure statistics fitted only on selected searches, without access to labels."""

from bisect import bisect_left

import polars as pl

KEYS = {
    "item": ["item_id"],
    "query": ["query_norm"],
    "category": ["category"],
    "query_category": ["query_norm", "category"],
    "query_item": ["query_norm", "item_id"],
    "location": ["location_id"],
    "category_location": ["category", "location_id"],
}
# Query occurrence is counted once per search, including within query/category.
SEARCH_COUNTS = {"query", "query_category"}
FREQ = [f"f4_{key}_{stat}" for key in KEYS for stat in ("count", "log1p", "share")]
COVERAGE = [f"f4_{key}_unknown" for key in KEYS] + [
    "f4_history_days",
    "f4_history_rows",
    "f4_history_searches",
]


def inputs(frame):
    q = pl.col("query").str.normalize("NFKC").str.to_lowercase().str.replace_all("ё", "е")
    q = q.str.replace_all(r"\s+", " ").str.strip_chars()
    return frame.select(
        "day",
        "search_id",
        "item_id",
        "category",
        "location_id",
        pl.when(q != "").then(q).alias("query_norm"),
    )


class ExposureHistory:
    def __init__(self, train):
        source = inputs(train)
        self.days = sorted(source["day"].unique().to_list())
        self.snapshots = []
        for day in self.days:
            past = source.filter(pl.col("day") <= day)
            totals = (past["day"].n_unique(), past.height, past["search_id"].n_unique())
            tables = {}
            for key, columns in KEYS.items():
                expr = pl.col("search_id").n_unique() if key in SEARCH_COUNTS else pl.len()
                tables[key] = past.drop_nulls(columns).group_by(columns).agg(expr.alias("n"))
            self.snapshots.append((totals, tables))

    def transform(self, frame, groups):
        source = inputs(frame).with_row_index("_order")
        parts = []
        names = [
            s
            for g, cols in (("F4_FREQ", FREQ), ("F4_COVERAGE", COVERAGE))
            if g in groups
            for s in cols
        ]
        for (day,), part in source.partition_by("day", as_dict=True).items():
            end = bisect_left(self.days, day)
            totals, tables = self.snapshots[end - 1] if end else ((0, 0, 0), {})
            for key, columns in KEYS.items():
                if tables:
                    part = part.join(tables[key], on=columns, how="left", validate="m:1")
                else:
                    part = part.with_columns(pl.lit(0).alias("n"))
                n = pl.col("n").fill_null(0).cast(pl.Float32)
                denominator = totals[2 if key in SEARCH_COUNTS else 1]
                part = part.with_columns(
                    n.alias(f"f4_{key}_count"),
                    n.log1p().alias(f"f4_{key}_log1p"),
                    (n / max(denominator, 1)).alias(f"f4_{key}_share"),
                    (n == 0).cast(pl.Float32).alias(f"f4_{key}_unknown"),
                ).drop("n")
            part = part.with_columns(
                pl.lit(x, dtype=pl.Float32).alias(c)
                for x, c in zip(totals, COVERAGE[-3:], strict=True)
            )
            parts.append(part.select("_order", *names))
        return frame.hstack(pl.concat(parts).sort("_order").drop("_order"))


def diagnostic(frame):
    cols = [c for c in frame.columns if c.startswith("f4_")]
    return {
        c: {
            "unique": frame[c].n_unique(),
            "zero_fraction": (frame[c] == 0).mean(),
            "mean": frame[c].mean(),
            "median": frame[c].median(),
            "p95": frame[c].quantile(0.95),
        }
        for c in cols
    }
