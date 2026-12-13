"""Release CLI. Fixed candidates only; no selection on control labels."""

import json
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .release_config import CANDIDATE, WINDOWS, check_sha
from .release_worker import content_key, read_json, verified_artifact, write_binary
from .runtime import digest, write_json


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepared(cfg, split):
    file = Path(cfg["parquet"]) / f"{split}.parquet"
    source = Path(cfg["raw"]) / f"{split}.csv.gz"
    metadata = read_json(Path(cfg["parquet"]) / "manifest.json")[split]
    for path, key in ((source, "raw_sha256"), (file, "parquet_sha256")):
        if digest(path) != check_sha(metadata[key]):
            raise ValueError(
                f"{split} source or prepared Parquet changed. Re-run data preparation."
            )
    return file.resolve(), {k: metadata[k] for k in ("raw_sha256", "parquet_sha256")}


def git_identity():
    from .experiment import code_identity

    identity = code_identity()
    status = (
        subprocess.run(
            ["git", "-c", "core.quotePath=false", "status", "--short", "--branch"],
            capture_output=True,
            check=False,
        )
        if identity["git_commit"]
        else None
    )
    return identity | {"git_status": status.stdout.decode("utf-8", "replace") if status else None}


def make_plan(cfg, path, root, mode, write):
    from .experiment import code_identity

    plan_path = root / "plan.json"
    code = code_identity()["code_sha256"]
    libs = {
        lib: version(lib)
        for lib in (
            "catboost",
            "scikit-learn",
            "joblib",
            "polars",
            "numpy",
            "pyarrow",
            "pandas",
            "rapidfuzz",
            "scipy",
            "onnxruntime-directml",
            "tokenizers",
        )
    }
    config_sha = digest(path)
    if plan_path.exists():
        plan = read_json(plan_path)
        if (
            plan["config_sha256"] != config_sha
            or plan["code_sha256"] != code
            or plan["libraries"] != libs
        ):
            raise ValueError(
                "Configuration, code or library version differs from the saved plan. Use another --out."
            )
        if plan["mode"] != mode:
            raise ValueError("Release mode differs from saved plan")
        if write:
            _, train_hash = prepared(cfg, "train")
            if plan["train_hashes"] != train_hash:
                raise ValueError("Training files differ from the saved plan. Use another --out.")
        return plan
    if not write:
        raise ValueError("No matching release plan. Run control or fit first.")
    _, train_hash = prepared(cfg, "train")
    plan = {
        "mode": mode,
        "windows": list(WINDOWS[mode][:2]),
        "config_sha256": config_sha,
        "code_sha256": code,
        "libraries": libs,
        "train_hashes": train_hash,
        "git": git_identity(),
        "python": sys.version.split()[0],
        "created_at": datetime.now(UTC).isoformat(),
        "config": cfg,
    }
    root.mkdir(parents=True, exist_ok=True)
    write_json(plan_path, plan)
    return plan


def component_job(cfg, plan, mode, name, root, data=None):
    component = cfg["components"][name].copy()
    component["parameters"] = cfg["final_fit"]["parameters"][name].copy()
    if mode == "A" and component["model"] == "cat_multi":
        component["parameters"]["iterations"] = 300
    train_days, predict_days, _ = WINDOWS[mode]
    # Score definitions can differ while fitted models are identical.
    fit_definition = {k: v for k, v in component.items() if k not in {"score", "source"}}
    fit_identity = {
        "train_days": train_days,
        "train_sha256": plan["train_hashes"]["parquet_sha256"],
        "raw_train_sha256": plan["train_hashes"]["raw_sha256"],
        "threads": cfg["threads"],
        "model": fit_definition,
        "code_sha256": plan["code_sha256"],
        "libraries": plan["libraries"],
    }
    directory = root / "components" / content_key(fit_identity)
    job = {
        "fit_identity": fit_identity,
        "mode": mode,
        "component": component,
        "threads": cfg["threads"],
        "memory_bytes": int(cfg["memory_limit_gb"] * 1e9),
        "batch_rows": cfg["batch_rows"],
        "feature_cache": cfg["feature_cache"],
        "train": str((Path(cfg["parquet"]) / "train.parquet").resolve()),
        "shared": str(root / "feature_store"),
        "tracking": str(root.parent / "tracking"),
        "predict_days": predict_days,
    }
    if data is not None:
        file, hashes = data
        pid = {
            "days": predict_days,
            "data_sha256": hashes["parquet_sha256"],
            "raw_sha256": hashes["raw_sha256"],
            "score": component["score"],
        }
        job.update(
            predict=str(file),
            prediction_identity=pid,
            prediction_name="predict-" + content_key(pid)[:24],
        )
    return directory, job


def worker(directory, job, action, *, recompute=False):
    directory.mkdir(parents=True, exist_ok=True)
    if action == "fit":
        record = verified_artifact(directory, "fit.json", "model.joblib", job["fit_identity"])
    else:
        fitted = verified_artifact(directory, "fit.json", "model.joblib", job["fit_identity"])
        if fitted is None:
            raise ValueError("Missing fitted component. Run fit first.")
        name = job["prediction_name"]
        expected = job["prediction_identity"] | {"model_sha256": fitted["sha256"]}
        record = verified_artifact(directory, name + ".json", name + ".parquet", expected)
    if record is not None and not recompute:
        return record
    job_path = directory / (content_key(job)[:24] + ".job.json")
    write_json(job_path, job)
    with (directory / f"{action}.log").open("a", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, "-m", "ltr.release_worker", str(directory), action, str(job_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if proc.returncode:
        raise ValueError(
            f"{action} failed for {job['component']['model']}; see {directory / (action + '.log')}"
        )
    return read_json(
        directory / ("fit.json" if action == "fit" else job["prediction_name"] + ".json")
    )


def run_models(cfg, plan, root, mode, names, *, fit=False, data=None, recompute=False):
    runs = {}
    for name in names:
        directory, job = component_job(cfg, plan, mode, name, root, data)
        fit_record = worker(directory, job, "fit") if fit else None
        pred_record = worker(directory, job, "predict", recompute=recompute) if data else None
        runs[name] = {
            "directory": directory,
            "job": job,
            "fit": fit_record,
            "prediction": pred_record,
        }
    return runs


def merged(cfg, name, runs, *, target):
    import polars as pl

    from .ensemble import KEY, align, blend

    spec = cfg["candidates"][name]
    frames = {
        k: pl.read_parquet(runs[k]["directory"] / (runs[k]["job"]["prediction_name"] + ".parquet"))
        for k in spec["order"]
    }
    aligned = align(frames, target=target)
    scores = blend(aligned, spec)
    cols = [*KEY, *(["target"] if target else [])]
    return aligned.select(cols).with_columns(pl.Series("score", scores))


def write_results(cfg, plan, root, mode, candidates, runs, peak):
    from .metrics import per_search, summarize

    folder = root / "candidates"
    folder.mkdir(exist_ok=True)
    for name in candidates:
        started = time.perf_counter()
        selected = cfg["candidates"][name]
        result = {
            "candidate": name,
            "mode": mode,
            "specification": selected,
            "config_sha256": plan["config_sha256"],
            "train_hashes": plan["train_hashes"],
            "windows": plan["windows"],
            "git": plan["git"],
            "libraries": plan["libraries"],
            "components": {
                k: {
                    "definition": runs[k]["job"]["component"],
                    "fit_identity": runs[k]["job"]["fit_identity"],
                    "fit": runs[k]["fit"] or read_json(runs[k]["directory"] / "fit.json"),
                    "prediction": runs[k]["prediction"],
                    "provenance": runs[k].get("provenance"),
                }
                for k in selected["order"]
            },
        }
        scores = merged(cfg, name, runs, target=mode != "final")
        if not scores["score"].is_finite().all():
            raise ValueError("Non-finite ensemble predictions")
        if mode != "final":
            groups = per_search(scores)
            result.update(
                status="FINISHED", metrics=summarize(groups), positive_searches=len(groups)
            )
            sha = write_binary(folder, name + "-groups.parquet", groups.write_parquet)
        else:
            sha = write_binary(folder, name + "-scores.parquet", scores.write_parquet)
        result.update(
            sha256=sha, rows=len(scores), seconds=time.perf_counter() - started, peak_bytes=peak()
        )
        write_json(folder / (name + ".json"), result)
        if mode != "final":
            print(name, json.dumps(result["metrics"]))
        else:
            print(folder / (name + "-scores.parquet"))


def verify_or_package(cfg, plan, root, name, action, *, packer=None):
    import polars as pl

    from .data import KEY
    from .release_submission import (
        make_submission,
        pack_submission,
        read_keys,
        read_submission,
        valid_keys,
        validate_submission,
    )

    file, test_hash = prepared(cfg, "test")
    sample_file = Path(cfg["raw"]) / "sample_submission.csv"
    sample = read_keys(sample_file)
    test = valid_keys(pl.read_parquet(file, columns=KEY), "test")
    result_path = root / "candidates" / f"{name}.json"
    if not result_path.exists():
        raise ValueError("No final predictions for candidate. Run infer first.")
    result = read_json(result_path)
    if result["config_sha256"] != plan["config_sha256"] or any(
        c["prediction"]["identity"]["data_sha256"] != test_hash["parquet_sha256"]
        for c in result["components"].values()
    ):
        raise ValueError("Final score provenance does not match the test data")
    output = root / "submissions" / name
    output.mkdir(parents=True, exist_ok=True)
    csv = output / "submission.csv"
    checkpoint = output / "manifest.json"
    lineage = {
        "candidate": name,
        "config_sha256": plan["config_sha256"],
        "test_hashes": test_hash,
        "sample_sha256": digest(sample_file),
        "ensemble_score_sha256": result["sha256"],
    }
    old = read_json(checkpoint) if checkpoint.is_file() else {}
    if action == "submission":
        scores = root / "candidates" / f"{name}-scores.parquet"
        if digest(scores) != result["sha256"]:
            raise ValueError("Final scores failed checksum validation")
        if (
            old.get("lineage") == lineage
            and csv.is_file()
            and old.get("submission_csv_sha256") == digest(csv)
        ):
            print(csv)
            return
        if checkpoint.exists() or csv.exists():
            raise ValueError(
                "Submission already exists with different provenance. Use another release directory."
            )
        sha = make_submission(pl.read_parquet(scores), sample, test, csv)
        write_json(
            checkpoint, {"lineage": lineage, "submission_csv_sha256": sha, "rows": len(sample)}
        )
        print(csv)
        return
    if (
        old.get("lineage") != lineage
        or not csv.is_file()
        or old.get("submission_csv_sha256") != digest(csv)
    ):
        raise ValueError("Submission is missing or has a different hash. Run submission first.")
    validate_submission(read_submission(csv), sample, test, ordered=True)
    if action == "verify":
        print(csv, old["submission_csv_sha256"])
    else:
        packed = output / "submission-top10.txt"
        script = packer or Path(cfg["raw"]) / "pack_submission.py"
        script_sha = digest(script)
        if packed.exists():
            if (
                old.get("submission_top10_sha256") != digest(packed)
                or old.get("pack_script_sha256") != script_sha
            ):
                raise ValueError("Packed submission exists with an unexpected hash")
        else:
            sha = pack_submission(
                script,
                csv,
                Path(cfg["raw"]) / "test.csv.gz",
                packed,
            )
            write_json(
                checkpoint, old | {"submission_top10_sha256": sha, "pack_script_sha256": script_sha}
            )
        print(packed, digest(packed))


def validate(cfg, config, out, folds, peak):
    """Fit once per temporal fold and score only the held-out day."""
    import mlflow
    import polars as pl

    from .metrics import summarize
    from .splits import temporal_split
    from .tracking import setup

    groups = []
    windows = {}
    for fold in folds:
        root = out / fold
        plan = make_plan(cfg, config, root, fold, write=True)
        data = (Path(cfg["parquet"]).resolve() / "train.parquet", plan["train_hashes"])
        days, validation, _ = WINDOWS[fold]
        temporal_split(pl.scan_parquet(data[0]), days, validation[0])
        names = cfg["candidates"][CANDIDATE]["order"]
        runs = run_models(cfg, plan, root, fold, names, fit=True, data=data)
        write_results(cfg, plan, root, fold, [CANDIDATE], runs, peak)
        row = read_json(root / "candidates" / f"{CANDIDATE}.json")
        windows[fold] = row["metrics"]
        groups.append(pl.read_parquet(root / "candidates" / f"{CANDIDATE}-groups.parquet"))
    pooled = pl.concat(groups)
    if pooled["search_id"].n_unique() != len(pooled):
        raise ValueError("Validation folds contain overlapping searches")
    metrics = windows | {"+".join(folds): summarize(pooled)}
    write_json(out / "validation.json", {"metrics": metrics, "searches": len(pooled)})
    setup({"output": out / "tracking", "experiment": "both-e5-base"})
    with mlflow.start_run(run_name="validation-" + "-".join(folds)):
        mlflow.log_params({"folds": ",".join(folds), "config_sha256": digest(config)})
        for fold, values in metrics.items():
            prefix = fold.replace("+", "_")
            mlflow.log_metrics({f"{prefix}_{k}": v for k, v in values.items() if v is not None})
        mlflow.log_artifact(str(out / "validation.json"))
    print(json.dumps(metrics))
