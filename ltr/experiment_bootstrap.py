"""Compare finished runs using the saved official query-level NDCG."""

import json
from pathlib import Path


def paired_runs(first_ids, second_ids, root=Path("artifacts")):
    import polars as pl

    from .screen_report import paired

    paths = [*root.glob("experiments/*/*/result.json"), *root.glob("screen-f0/*/*/*/*/result.json")]
    wanted = set(first_ids + second_ids)
    found = {}
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("run_id") in wanted and run.get("status", "FINISHED") == "FINISHED":
            if run["fold"] not in ("A", "B"):
                raise ValueError("Bootstrap supports only folds A and B")
            found[run["run_id"]] = (run["fold"], path.with_name("groups.parquet"))

    def collect(ids):
        out = {}
        for rid in ids:
            if rid not in found:
                raise ValueError(f"No finished run with saved groups: {rid}")
            fold, path = found[rid]
            if fold in out:
                raise ValueError(f"Only one run per fold is allowed: {fold}")
            group = pl.read_parquet(path).sort("search_id")
            if (
                group.is_empty()
                or group["search_id"].null_count()
                or group["search_id"].n_unique() != len(group)
            ):
                raise ValueError(f"Invalid per-search rows: {path}")
            out[fold] = group
        return out

    first, second = collect(first_ids), collect(second_ids)
    if first.keys() != second.keys():
        raise ValueError("Both sides must include the same folds")
    folds = sorted(first)
    for fold in folds:
        if (
            not first[fold]
            .select("search_id", "contact")
            .equals(second[fold].select("search_id", "contact"))
        ):
            raise ValueError(f"Evaluated searches differ on fold {fold}")
    report = {
        f: {"searches": len(first[f]), **paired([first[f]], [second[f]], 42, 3000)} for f in folds
    }
    report["combined"] = paired([first[f] for f in folds], [second[f] for f in folds], 42, 3000)
    return report
