"""Convert the raw, quoted CSVs without changing ID types or row order."""

import csv
import gzip
import json
from pathlib import Path

import polars as pl

from .runtime import digest

KEY = ["search_id", "item_id"]
SCHEMA = {
    "search_id": pl.String,
    "item_id": pl.String,
    "day": pl.Int16,
    "pctr": pl.Float64,
    "price": pl.Float64,
    "item_age_days": pl.Float64,
    "category": pl.Int32,
    "location_id": pl.Int32,
    "query": pl.String,
    "title": pl.String,
    "user_known": pl.Int8,
    "user_history_present": pl.Int8,
    "user_views_7d": pl.Int32,
    "user_item_views_7d": pl.Int32,
    "user_logcat_views_7d": pl.Int32,
    "user_item_hours_since_view": pl.Float64,
    "user_logcat_view_share_7d": pl.Float64,
    "user_logcat_hours_since_view": pl.Float64,
    "user_logcat_median_view_price_7d": pl.Float64,
    "price_vs_user_logcat_median_7d": pl.Float64,
}


def prepare(cfg, splits=("train", "test")):
    raw, cache = Path(cfg["raw"]), Path(cfg["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "manifest.json"
    metadata = json.loads(manifest.read_text()) if manifest.exists() else {}
    for split in splits:
        source, dest = raw / f"{split}.csv.gz", cache / f"{split}.parquet"
        schema = SCHEMA | ({"target": pl.Int8} if split == "train" else {})
        with gzip.open(source, "rt", encoding="utf-8") as file:
            if next(csv.reader(file)) != list(schema):
                raise ValueError(f"{split} header does not match expected schema")
        tmp = dest.with_suffix(".tmp")
        pl.scan_csv(source, schema=schema, low_memory=True).sink_parquet(
            tmp, compression="zstd", row_group_size=65_536, maintain_order=True
        )
        tmp.replace(dest)
        metadata[split] = {"raw_sha256": digest(source), "parquet_sha256": digest(dest)}
        print(
            split,
            pl.scan_parquet(dest).group_by("day").len().sort("day").collect().rows(),
            flush=True,
        )
    from .runtime import write_json

    write_json(manifest, metadata)
