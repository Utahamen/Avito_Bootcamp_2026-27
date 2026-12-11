"""Evaluate different contact gains on saved component probabilities."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from .metrics import per_search


def scores_for(frame, gains):
    required = {"search_id", "item_id", "target", "p1", "p3"}
    if not required.issubset(frame.columns):
        raise ValueError("Saved p1 and p3 are required; a final score cannot recover them")
    prob = frame.select("p1", "p3").to_numpy()
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("Invalid saved probabilities")
    pairs = frame.select("search_id", "item_id", "target")
    result = []
    for gain in gains:
        values = per_search(pairs.with_columns(pl.Series("score", prob[:, 0] + gain * prob[:, 1])))
        result.append((values["ndcg"].sum(), len(values)))
    return result


def contact_search(run_ids, gains, root=Path("artifacts/experiments")):
    gains = sorted(set(gains))
    if not gains or any(not np.isfinite(x) or not 0 <= x <= 100 for x in gains):
        raise ValueError("Expected finite contact gains in [0,100]")
    found = {}
    for path in root.glob("*/*/result.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("run_id") in run_ids and row["status"] == "FINISHED":
            if row["fold"] not in {"A", "B"} or row["fold"] in found:
                raise ValueError("Expected one completed run per fold A/B")
            found[row["fold"]] = (row, path.with_name("predictions.parquet"))
    if len(found) != len(run_ids) or not found:
        raise ValueError("Missing or repeated runs")
    signature = lambda row: (
        row["experiment"],
        row["model"],
        row["fraction"],
        row["variant"],
        row["identity"]["data_sha256"],
        row["identity"]["config_sha256"],
        row["identity"]["code_sha256"],
    )
    if len({signature(r) for r, _ in found.values()}) != 1:
        raise ValueError("Runs must belong to the same experiment combination across folds")
    missing = [
        r["run_id"]
        for r, p in found.values()
        if not p.exists() or not {"p1", "p3"}.issubset(pl.read_parquet_schema(p).names())
    ]
    if missing:
        raise ValueError("Component probabilities absent for: " + ", ".join(missing))
    summary = {
        fold: scores_for(
            pl.read_parquet(path, columns=["search_id", "item_id", "target", "p1", "p3"]), gains
        )
        for fold, (_, path) in found.items()
    }
    out = []
    for i, gain in enumerate(gains):
        points = {fold: fold_scores[i] for fold, fold_scores in summary.items()}
        out.append(
            {
                "contact_gain": gain,
                "folds": {k: s / n for k, (s, n) in points.items()},
                "ndcg": sum(s for s, _ in points.values()) / sum(n for _, n in points.values()),
            }
        )
    return sorted(out, key=lambda r: (-r["ndcg"], r["contact_gain"]))
