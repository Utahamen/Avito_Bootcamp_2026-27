"""Reproduce the original 30% screen. Evaluate the same scores with two metrics."""

import json
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import mlflow
import polars as pl

from benchmark import benchmark

from .data import KEY
from .metrics import paired_interval, per_search, summarize
from .runtime import digest
from .tracking import log_environment, screen_params, setup

XGB = "XGBoost rank:ndcg"
STRICT = XGB + " (train-only)"
YETI = "CatBoost YetiRank"


def reproduce(cfg, config_path, peak):
    params = cfg["reproduction"]
    reference_path = Path(params["reference"])
    ref = json.loads(reference_path.read_text(encoding="utf-8"))
    old = {r["model"]: r for r in ref["results"]}
    src = Path(cfg["raw"]) / "train.csv.gz"
    audit_path = Path(cfg["output"]) / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if digest(src) != audit["sources"]["train"]["raw_sha256"]:
        raise ValueError("Re-run prepare and audit after data changes")
    if (
        params["train_days"] != [0, 1, 2]
        or params["validation_day"] != 4
        or params["seed"] != 42
        or params["fraction"] != ref["settings"]["fraction"]
        or params["iterations"] != ref["settings"]["iterations"]
        or cfg["threads"] != ref["settings"]["threads"]
    ):
        raise ValueError("Reproduction must match the initial benchmark")
    setup(cfg)
    with mlflow.start_run(run_name="initial-screen-reproduction") as run:
        started = time.perf_counter()
        out = Path(cfg["output"]) / "runs" / run.info.run_id
        out.mkdir(parents=True)
        print(out, flush=True)
        common = {
            **params,
            "threads": cfg["threads"],
            "features": "raw15",
            "train_sha256": audit["sources"]["train"]["raw_sha256"],
        }
        log_environment(config_path, [Path(benchmark.__file__), *Path("ltr").glob("*.py")])
        mlflow.log_params(common)
        mlflow.log_artifact(str(audit_path))
        mlflow.log_dict(ref, "reference.json")
        groups, failures, rows = {}, [], []
        keys = None

        def observe(res, valid, predictions):
            nonlocal keys
            name = res["model"]
            print(name, res.get("ndcg", res.get("error")), file=sys.__stdout__, flush=True)
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({**common, "model": name, **screen_params(name)})
                mlflow.set_tag("protocol", "legacy-union" if name == XGB else "train-only")
                if "error" in res:
                    failures.append(name)
                    mlflow.set_tag("error", res["error"][:3000])
                    mlflow.end_run(status="FAILED")
                    return
                if keys is None:
                    keys = pl.from_pandas(valid[KEY + ["target"]])
                g = per_search(keys.with_columns(pl.Series("score", predictions)))
                checked = summarize(g)
                err = max(abs(res[k] - v) for k, v in checked.items())
                if err > 1e-12:
                    raise ValueError(f"Metric disagreement for {name}: {err}")
                groups[name] = g
                stats = {k: v for k, v in res.items() if k != "model"}
                stats["metric_max_error"] = err
                if name in old:
                    stats["delta_reference"] = res["ndcg"] - old[name]["ndcg"]
                if name != "pctr":
                    stats.update(
                        {f"vs_pctr_{k}": v for k, v in paired_interval(g, groups["pctr"]).items()}
                    )
                mlflow.log_metrics(stats)
                rows.append({"model": name, **stats})

        argv = [
            "--train",
            str(src),
            "--out",
            str(out / "results.json"),
            "--fraction",
            str(params["fraction"]),
            "--threads",
            str(cfg["threads"]),
            "--iterations",
            str(params["iterations"]),
        ]
        try:
            with (
                (out / "run.log").open("w", encoding="utf-8") as log,
                redirect_stdout(log),
                redirect_stderr(log),
            ):
                benchmark.main(argv, observe=observe, replay_legacy_xgb=True)
            actual = json.loads((out / "results.json").read_text())
            if failures or set(groups) != {*old, STRICT}:
                raise RuntimeError(f"Incomplete screen, see run.log. Failed: {failures}")
            if any(actual[k] != ref[k] for k in ("train", "val", "features")):
                raise ValueError("Benchmark inputs changed")
            pairs = [(YETI, "CatBoost multiclass"), (STRICT, XGB)]
            report = {
                "run_id": run.info.run_id,
                "results": rows,
                "comparisons": [
                    {"first": a, "second": b, **paired_interval(groups[a], groups[b])}
                    for a, b in pairs
                ],
                "seconds": time.perf_counter() - started,
                "peak_bytes": peak(),
            }
            (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            mlflow.log_metrics({"seconds": report["seconds"], "peak_bytes": report["peak_bytes"]})
            print("Report", out / "comparison.json")
        finally:
            mlflow.log_artifacts(str(out))
