"""Profile the entire dataset and validate the benchmark split without fitting models."""

import json
from pathlib import Path

import pandas as pd
import polars as pl

from .data import KEY, checked_scan
from .features import BASE
from .metrics import per_search, summarize
from .splits import temporal_split

c = pl.col


def profile(df, labeled):
    invalid = (
        df.select(
            pl.any_horizontal(
                *(c(k).is_null() | (c(k) == "") for k in KEY),
                c("day").is_null(),
                c("pctr").is_null(),
                ~pl.selectors.float().is_finite().fill_null(True),
            )
            .sum()
            .alias("bad_rows")
        )
        .collect()
        .item()
    )
    if invalid:
        raise ValueError(f"{invalid} invalid IDs, days or numerical values")
    group = (
        df.group_by("search_id")
        .agg(
            pl.len().alias("size"),
            c("item_id").n_unique().alias("unique_items"),
            c("day").first(),
            c("day").n_unique().alias("days"),
            c("query", "category", "user_views_7d", "user_known").n_unique(),
            *([c("target").max().alias("max_y")] if labeled else []),
        )
        .collect()
    )
    errors = group.filter((c("days") != 1) | (c("size") != c("unique_items")))
    if len(errors):
        raise ValueError(f"{len(errors)} cross-day or duplicate-item groups")
    if labeled:
        targets = df.select("target").unique().collect()["target"].to_list()
        if set(targets) != {0, 1, 3}:
            raise ValueError(f"Unexpected targets: {targets}")
    groups_by_day = group.group_by("day").agg(
        pl.len().alias("searches"),
        *(
            [
                (c("max_y") > 0).sum().alias("positive_searches"),
                (c("max_y") == 3).sum().alias("contact_searches"),
            ]
            if labeled
            else []
        ),
    )
    by_day = (
        df.group_by("day")
        .agg(
            pl.len().alias("rows"),
            c("user_history_present").mean(),
            c("user_views_7d").mean(),
            c("user_logcat_hours_since_view", "user_item_hours_since_view").min(),
            c("pctr").mean(),
            *(
                [
                    (c("target") == 1).sum().alias("opens_only"),
                    (c("target") == 3).sum().alias("contacts"),
                ]
                if labeled
                else []
            ),
        )
        .collect()
        .join(groups_by_day, on="day")
        .sort("day")
    )
    return {
        "rows": group["size"].sum(),
        "searches": len(group),
        "size_min_median_max": [group["size"].min(), group["size"].median(), group["size"].max()],
        "varying_within_search": group.select(
            (c("query", "category", "user_known", "user_views_7d") > 1).sum()
        ).to_dicts()[0],
        "nulls": df.null_count().collect().to_dicts()[0],
        "days": by_day.to_dicts(),
    }


def coverage(train, future):
    result = {}
    for key in ["search_id", "item_id", "query", "category", "location_id"]:
        seen = train.select(key).drop_nulls().unique()
        all_values = future.select(key).drop_nulls()
        unseen = all_values.join(seen, on=key, how="anti").collect()
        result[key] = {
            "unseen_values": unseen[key].n_unique(),
            "unseen_rows": unseen.height,
            "non_null_rows": all_values.select(pl.len()).collect().item(),
        }
        if key == "search_id" and result[key]["non_null_rows"] != unseen.height:
            raise ValueError("Overlapping search IDs")
    return result


def benchmark_audit(df, cfg):
    ref = json.loads(Path(cfg["reference"]).read_text(encoding="utf-8"))
    train, valid = temporal_split(df, cfg["train_days"], cfg["validation_day"])
    ids = train.select("search_id").unique().collect()["search_id"]
    h = pd.util.hash_pandas_object(pd.Series(ids.to_list(), dtype="string"), index=False)
    include = ids.filter(pl.Series(h.to_numpy() % 10000 < int(10000 * cfg["fraction"])))
    sample = train.join(include.to_frame().lazy(), on="search_id", how="semi")
    if set(ref["features"]) != set(BASE):
        raise ValueError("Feature mismatch")
    stats = {}
    for name, part in [("train", sample), ("val", valid)]:
        keys = part.select("search_id", "item_id", "target", "pctr").collect()
        counts = {str(k): v for k, v in keys["target"].value_counts().rows()}
        stats[name] = {"rows": len(keys), "groups": keys["search_id"].n_unique(), "counts": counts}
        if name == "val":
            for model, score in (("pctr", c("pctr")), ("constant", pl.lit(0.0))):
                groups = per_search(keys.with_columns(score.alias("score")))
                stats[model] = summarize(groups)
                old = next(r for r in ref["results"] if r["model"] == model)
                if any(abs(old[k] - v) > 1e-12 for k, v in stats[model].items()):
                    raise ValueError(f"Baseline mismatch: {model}")
                stats[name].update(
                    positive_groups=len(groups), contact_groups=groups["contact"].sum()
                )
        if stats[name] != ref[name]:
            raise ValueError(f"Split mismatch: {stats[name]}")
    stats["coverage"] = coverage(sample, valid)
    return stats


def audit(cfg):
    raw = Path(cfg["raw"])
    train, test = checked_scan(cfg, "train"), checked_scan(cfg, "test")
    result = {"train": profile(train, True), "test": profile(test, False)}
    first = result["test"]["days"][0]["day"]
    if result["train"]["days"][-1]["day"] > first - 2:
        raise ValueError("Insufficient label gap")
    for d in result["test"]["days"]:
        for col in ("user_item_hours_since_view", "user_logcat_hours_since_view"):
            if d[col] is not None and d[col] < 24 * (d["day"] - first):
                raise ValueError("History later than test cutoff")
    sample = pl.scan_csv(
        raw / "sample_submission.csv", schema_overrides=dict.fromkeys(KEY, pl.String)
    )
    if not sample.select(KEY).collect().sort(KEY).equals(test.select(KEY).collect().sort(KEY)):
        raise ValueError("Sample and test keys differ")
    result["train_to_test"] = coverage(train, test)
    result["benchmark"] = benchmark_audit(train, cfg["reproduction"])
    result["sources"] = json.loads((Path(cfg["cache"]) / "manifest.json").read_text())
    out = Path(cfg["output"]) / "audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(out, result["benchmark"])
