"""Release CLI. Fixed candidates only; no selection on control labels."""

import json
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .experiment_worker import write_json
from .release_config import WINDOWS, check_sha, load_release
from .release_worker import content_key, read_json, verified_artifact, write_binary
from .runtime import configure_values, digest


def register(commands):
    cli = commands.add_parser("release", help="Control evaluation and final submission pipeline")
    modes = cli.add_subparsers(dest="release_command", required=True)
    for name in ("control", "compare", "fit", "infer", "submission", "verify", "pack"):
        p = modes.add_parser(name)
        p.add_argument("--config", default=Path("configs/release/release-01.yaml"), type=Path)
        p.add_argument(
            "--out",
            required=True,
            type=Path,
            help="Local directory for models, scores and manifests",
        )
        if name == "control":
            p.add_argument(
                "--candidate", action="append", help="Select a candidate; repeat for a subset"
            )
            p.add_argument(
                "--continue-on-error",
                action="store_true",
                help="Write complete candidates and record missing components",
            )
            p.add_argument(
                "--reuse-from",
                type=Path,
                help="Verify and read completed historical CatBoost predictions from this release",
            )
            p.add_argument(
                "--reuse-only",
                action="store_true",
                help="Recover available predictions without fitting or predicting",
            )
        elif name != "compare":
            p.add_argument("--candidate", required=True)
        if name == "infer":
            p.add_argument(
                "--recompute", action="store_true", help="Recompute scores using saved models"
            )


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
    if cfg.get("fingerprint_scope") == "recursive":
        from .ltr02.protocol import source_hash

        configs = [path]
        if any(c.get("ltr03", "residual") != "residual" for c in cfg["components"].values()):
            from .ltr03.protocol import TORCH_LOCK

            configs += [TORCH_LOCK, TORCH_LOCK.with_name("pyproject.toml")]
        code = source_hash(configs)
    libs = {
        lib: version(lib)
        for lib in (
            "catboost",
            "lightgbm",
            "scikit-learn",
            "joblib",
            "polars",
            "numpy",
            "pyarrow",
            "pandas",
            "rapidfuzz",
            "scipy",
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
    component["parameters"] = cfg["final_fit"]["parameters"][name]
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
        scores = merged(cfg, name, runs, target=mode == "control")
        if not scores["score"].is_finite().all():
            raise ValueError("Non-finite ensemble predictions")
        if mode == "control":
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
        if mode == "control":
            print(name, json.dumps(result["metrics"]))
        else:
            print(folder / (name + "-scores.parquet"))


def existing_predictions(directory, job):
    fit_record = verified_artifact(directory, "fit.json", "model.joblib", job["fit_identity"])
    if fit_record is None:
        return None
    expected = job["prediction_identity"] | {"model_sha256": fit_record["sha256"]}
    name = job["prediction_name"]
    prediction = verified_artifact(directory, name + ".json", name + ".parquet", expected)
    if prediction is None:
        return None
    return {"directory": directory, "job": job, "fit": fit_record, "prediction": prediction}


def write_control_candidates(cfg, plan, root, candidates, runs, errors, peak, *, keep_going):
    from polars.exceptions import PolarsError

    folder = root / "candidates"
    folder.mkdir(exist_ok=True)
    for candidate in candidates:
        required = cfg["candidates"][candidate]["order"]
        missing = [name for name in required if name not in runs]
        if missing:
            row = {
                "candidate": candidate,
                "mode": "control",
                "config_sha256": plan["config_sha256"],
                "status": "PARTIAL" if len(missing) < len(required) else "FAILED",
                "metrics": None,
                "missing_components": missing,
                "component_errors": {k: errors.get(k, "Not available") for k in missing},
            }
        else:
            try:
                write_results(cfg, plan, root, "control", [candidate], runs, peak)
                continue
            except (OSError, ValueError, PolarsError) as error:
                if not keep_going:
                    raise
                row = {
                    "candidate": candidate,
                    "mode": "control",
                    "config_sha256": plan["config_sha256"],
                    "status": "FAILED",
                    "metrics": None,
                    "missing_components": [],
                    "error": str(error),
                }
        write_json(folder / (candidate + ".json"), row)
        print(candidate, row["status"], row["missing_components"])
    states = {}
    for name in cfg["candidates"]:
        path = folder / (name + ".json")
        status = "NOT_RUN"
        if path.is_file():
            saved = read_json(path)
            if saved["config_sha256"] == plan["config_sha256"]:
                status = saved.get("status", "FINISHED" if saved.get("metrics") else "FAILED")
                if status == "FINISHED":
                    artifact = folder / (name + "-groups.parquet")
                    if not artifact.is_file() or digest(artifact) != saved["sha256"]:
                        raise ValueError(
                            f"Control metrics file failed SHA-256 verification for {name}"
                        )
        states[name] = status
    finished = sum(s == "FINISHED" for s in states.values())
    status = (
        "FINISHED"
        if finished == len(states)
        else "PARTIAL"
        if finished or "PARTIAL" in states.values()
        else "FAILED"
    )
    write_json(
        root / "status.json",
        {"status": status, "selected_candidates": candidates, "candidates": states},
    )
    print("control", status)
    return states


def run_control(args, cfg, plan, root, peak):
    from polars.exceptions import PolarsError

    from .release_recovery import CAT_MODELS, HistoricalControl

    candidates = list(dict.fromkeys(args.candidate or cfg["candidates"]))
    if set(candidates) - set(cfg["candidates"]):
        raise ValueError(f"Unknown control candidates: {set(candidates) - set(cfg['candidates'])}")
    data = (Path(cfg["parquet"]).resolve() / "train.parquet", plan["train_hashes"])
    if args.reuse_from is not None and (args.reuse_from.resolve() / "control") == root:
        raise ValueError("Historical control must be read from a different directory")
    bridge = HistoricalControl(args.reuse_from, plan, data) if args.reuse_from is not None else None
    required = list(dict.fromkeys(k for n in candidates for k in cfg["candidates"][n]["order"]))
    runs, errors = {}, {}
    keep_going = args.continue_on_error or args.reuse_only
    for name in required:
        try:
            directory, job = component_job(cfg, plan, "control", name, root, data)
            record = existing_predictions(directory, job)
            if record is None and bridge is not None and job["component"]["model"] in CAT_MODELS:
                record = bridge.use(cfg, plan, root, name)
            if record is None:
                if args.reuse_only:
                    raise ValueError(
                        "No compatible saved prediction; training disabled by --reuse-only"
                    )
                record = {
                    "directory": directory,
                    "job": job,
                    "fit": worker(directory, job, "fit"),
                    "prediction": worker(directory, job, "predict"),
                }
            runs[name] = record
        except (OSError, ValueError, PolarsError) as error:
            errors[name] = str(error)
            print(f"{name}: {error}", file=sys.stderr)
            if not keep_going:
                raise
    states = write_control_candidates(
        cfg, plan, root, candidates, runs, errors, peak, keep_going=keep_going
    )
    return int(any(states[k] != "FINISHED" for k in candidates))


def verify_or_package(cfg, plan, root, name, action):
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
        script = Path(cfg["raw"]) / "pack_submission.py"
        script_sha = digest(script)
        if packed.exists():
            if (
                old.get("submission_top10_sha256") != digest(packed)
                or old.get("pack_script_sha256") != script_sha
            ):
                raise ValueError("Packed submission exists with an unexpected hash")
        else:
            sha = pack_submission(
                Path(cfg["raw"]) / "pack_submission.py",
                csv,
                Path(cfg["raw"]) / "test.csv.gz",
                packed,
            )
            write_json(
                checkpoint, old | {"submission_top10_sha256": sha, "pack_script_sha256": script_sha}
            )
        print(packed, digest(packed))


def run(args):
    # Configure the parent before importing Polars or model packages via validation.
    import yaml

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw = raw if isinstance(raw, dict) else {}
    limit = raw.get("memory_limit_gb", 24)
    threads = raw.get("threads", 4)
    if type(limit) not in (int, float) or not 1 <= limit <= 24 or type(threads) is not int:
        raise ValueError("Invalid resource limits")
    _, peak = configure_values({"threads": threads, "memory_bytes": int(limit * 1e9)})
    cfg = load_release(args.config)
    action = args.release_command
    mode = "control" if action in {"control", "compare"} else "final"
    out = args.out.resolve()
    root = out / mode
    with locked(out / "release.lock"):
        if action == "compare":
            plan_path = root / "plan.json"
            if not plan_path.exists() or read_json(plan_path)["config_sha256"] != digest(
                args.config
            ):
                raise ValueError("No matching control plan")
            paths = sorted((root / "candidates").glob("*.json"))
            if not paths:
                raise ValueError("No control results. Run control first.")
            if (root / "status.json").exists():
                print("control", read_json(root / "status.json")["status"])
            for path in paths:
                row = read_json(path)
                print(
                    row["candidate"],
                    row.get("status", "FINISHED"),
                    json.dumps(
                        row["metrics"]
                        if row["metrics"] is not None
                        else row.get("missing_components", [])
                    ),
                )
            return
        plan = make_plan(cfg, args.config, root, mode, action in {"control", "fit"})
        if action == "control":
            return run_control(args, cfg, plan, root, peak)
        candidate = args.candidate
        if candidate is not None and candidate not in cfg["candidates"]:
            raise ValueError(f"Unknown candidate: {candidate}")
        if action in {"submission", "verify", "pack"}:
            verify_or_package(cfg, plan, root, candidate, action)
            return
        candidates = list(cfg["candidates"]) if candidate is None else [candidate]
        names = list(dict.fromkeys(k for n in candidates for k in cfg["candidates"][n]["order"]))
        data = prepared(cfg, "test") if action == "infer" else None
        runs = run_models(
            cfg,
            plan,
            root,
            mode,
            names,
            fit=action == "fit",
            data=data,
            recompute=getattr(args, "recompute", False),
        )
        if action == "fit":
            write_json(
                root / f"fit-{candidate}.json",
                {
                    "candidate": candidate,
                    "components": {k: r["fit"] for k, r in runs.items()},
                    "peak_bytes": peak(),
                },
            )
            print(root / f"fit-{candidate}.json")
        else:
            write_results(cfg, plan, root, mode, candidates, runs, peak)
