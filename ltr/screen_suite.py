"""Orchestrate the predefined F0 screening stages serially."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .runtime import configure, digest


def job(directory, phase, fold, model, fraction=1.0, iterations=None):
    return {
        "directory": directory / phase / fold / f"{fraction:.2f}" / model,
        "phase": phase,
        "fold": fold,
        "model": model,
        "fraction": fraction,
        "iterations": iterations,
    }


def run_jobs(jobs, config, parent):
    missing = []
    for spec in jobs:
        dest = spec["directory"]
        if (dest / "result.json").exists() and (dest / "groups.parquet").exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, "-m", "ltr.screen", "--config", str(config), "--parent", parent]
        for k, v in spec.items():
            if v is not None:
                argv.extend([f"--{k}", str(v)])
        print("START", dest, flush=True)
        with (dest / "fit.log").open("a", encoding="utf-8") as log:
            process = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            print("FAILED", dest / "fit.log", flush=True)
            missing.append(dest)
        else:
            data = json.loads((dest / "result.json").read_text())
            print(
                f"OK {data['ndcg']:.6f}  {data['fit_seconds']:.1f}s  {data['peak_bytes'] / 1e9:.2f}GB",
                flush=True,
            )
    if missing:
        raise RuntimeError(f"{len(missing)} runs failed. See the fit logs and rerun this stage.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["volume", "duration", "control"])
    parser.add_argument("--config", type=Path, default=Path("configs/screen.yaml"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/screen-f0"))
    args = parser.parse_args()
    cfg, peak = configure(args.config)

    import mlflow

    from .data import checked_scan
    from .screen_models import MODELS
    from .tracking import log_environment, setup

    checked_scan(cfg, "train")
    setup(cfg)
    out, stage = args.directory, args.stage
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "config_sha256": digest(args.config),
        "manifest_sha256": digest(Path(cfg["cache"]) / "manifest.json"),
    }
    path = out / "identity.json"
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError("Use a new output directory for changed data or configuration")
    path.write_text(json.dumps(identity), encoding="utf-8")
    models = list(MODELS)
    fractions = cfg["screen"]["fractions"]
    if stage == "volume":
        jobs = [
            job(out, stage, fold, model, fraction)
            for fold in ("A", "B")
            for fraction in fractions
            for model in models
        ]
        jobs += [job(out, stage, fold, "pctr") for fold in ("A", "B")]
    elif stage == "duration":
        if len(list((out / "volume").rglob("result.json"))) != len(models) * len(fractions) * 2 + 2:
            raise ValueError("Complete the data-volume stage first")
        jobs = [job(out, stage, fold, model) for model in models for fold in ("A", "B")]
    else:
        freeze = json.loads((out / "selection.json").read_text())
        jobs = [
            job(out, stage, "control", m["model_id"], iterations=m["iterations_for_control"])
            for m in freeze["ranking"]
        ]
        jobs.append(job(out, stage, "control", "pctr"))
    with mlflow.start_run(run_name=stage) as run:
        log_environment(
            args.config, list(Path("ltr").glob("*.py")) + [Path("benchmark/benchmark.py")]
        )
        mlflow.log_params(identity | {"stage": stage, "features": "F0", "planned_fits": len(jobs)})
        if stage == "control":
            mlflow.log_artifact(str(out / "selection.json"))
        start = time.perf_counter()
        run_jobs(jobs, args.config, run.info.run_id)
        mlflow.log_metrics({"seconds": time.perf_counter() - start, "peak_job_bytes": peak()})
    print(f"Completed {stage}: {len(jobs)} runs", flush=True)


if __name__ == "__main__":
    main()
