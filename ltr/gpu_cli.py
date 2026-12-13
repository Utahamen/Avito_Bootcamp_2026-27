"""Fixed CPU/GPU comparison using the ordinary Experiment Runner."""

import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic

from .catboost_device import matching_parameters

CASES = {
    "classifier-baseline": ("cat_multi", 0, None),
    "classifier-trial-1": (
        "cat_multi",
        1,
        {
            "depth": 4,
            "learning_rate": 0.0887119042480637,
            "l2_leaf_reg": 1.574108370689596,
            "random_strength": 0.7217688598960463,
            "iterations_B": 300,
        },
    ),
    "classifier-trial-4": (
        "cat_multi",
        4,
        {
            "depth": 8,
            "learning_rate": 0.028016556328567206,
            "l2_leaf_reg": 1.0046613587963609,
            "random_strength": 2.6093938116309188,
            "iterations_B": 600,
        },
    ),
    "yeti-baseline": ("cat_yeti", 0, None),
    "yeti-trial-3": (
        "cat_yeti",
        3,
        {
            "depth": 4,
            "learning_rate": 0.1535932887411882,
            "l2_leaf_reg": 1.2525295793795463,
            "random_strength": 0.10702644744595968,
            "iterations": 40,
        },
    ),
}


def register(commands):
    cli = commands.add_parser("gpu", help="Run the fixed EXP-GPU-01 comparison or memory check")
    cli.add_argument("--config", type=Path, default=Path("configs/gpu/exp-gpu-01.yaml"))
    cli.add_argument("--phase", choices=("smoke", "benchmark", "memory"), required=True)
    cli.add_argument("--case", choices=CASES, action="append")
    cli.add_argument("--cpu-root", type=Path, help="Read-only root of the original CPU checkout")
    cli.add_argument("--out", type=Path, required=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cpu_reference(root, model, number, params, identity, spec):
    from .experiment import fingerprint

    path = root / "artifacts/opt-01/exp-opt-01/screening" / model / "results.json"
    report = read(path)
    protocol = report["protocol"]
    for k in ("data_sha256", "raw_sha256", "release_config_sha256"):
        if protocol[k] != identity[k]:
            raise ValueError(f"CPU study differs in {k}")
    if (
        protocol["definition"] != fingerprint(spec)
        or protocol["seed"] != 42
        or protocol["phase"] != "screening"
        or protocol["fraction"] != 0.30
        or protocol.get("device", {"task_type": "CPU"})["task_type"] != "CPU"
    ):
        raise ValueError("Incompatible CPU screening protocol")
    rows = [r for r in report["trials"] if r["trial"] == number and r["status"] == "COMPLETE"]
    if len(rows) != 1 or rows[0]["effective_parameters"] != params:
        raise ValueError(f"CPU trial {model}/{number} parameters differ")
    return rows[0]


def verify_cpu_fold(cpu_root, gpu, cpu, spec):
    from .experiment_config import FOLDS

    directory = cpu_root / "artifacts/experiments" / cpu["runner_experiment"] / cpu["runner_key"]
    result, job = read(directory / "result.json"), read(directory / "job.json")
    fold = job["combination"]["fold"]
    actual = result["effective_model_parameters"] | {"task_type": "CPU"}
    compatible = (
        result["status"] == "FINISHED"
        and result["run_id"] == cpu["run_id"]
        and result["feature_columns"] == spec["columns"]
        and job["config"]["nlp"] == spec["nlp"]
        and job["config"].get("objective") is None
        and job["runtime"]["screen"]["folds"] == FOLDS
        and "smoke" not in job["runtime"]
        and job["combination"]["fraction"] == 0.30
        and job["config"]["threads"] == 4
        and job["config"]["seed"] == 42
        and all(
            gpu[k] == cpu[k]
            for k in (
                "parameters",
                "cohort_sha256",
                "train_sha256",
                "train_searches",
                "validation_searches",
            )
        )
        and matching_parameters(actual, cpu["parameters"])
    )
    if not compatible:
        raise ValueError(f"CPU and GPU share no comparable cohort on {fold}")
    return directory


def pair_reports(gpu_folds, other_folds, path_for_other):
    import polars as pl

    from .experiment import ROOT
    from .screen_report import paired

    a, b = [], []
    for fold, row in gpu_folds.items():
        local = ROOT / row["runner_experiment"] / row["runner_key"]
        comparator = path_for_other(fold, other_folds[fold])
        first, second = [
            pl.read_parquet(d / "groups.parquet").sort("search_id") for d in (local, comparator)
        ]
        if not first.select("search_id", "contact").equals(second.select("search_id", "contact")):
            raise ValueError(f"Paired bootstrap requires identical positive queries: {fold}")
        a.append(first)
        b.append(second)
    return paired(a, b, 42, 3000)


def compare(folds, cpu, cpu_root, spec):
    from .optuna_protocol import aggregate

    gpu_metrics = aggregate(folds)
    cpu_metrics = aggregate(cpu["folds"])
    bootstrap = pair_reports(
        folds, cpu["folds"], lambda f, row: verify_cpu_fold(cpu_root, folds[f], row, spec)
    )
    gpu_wall = sum(r["worker_wall_seconds"] for r in folds.values())
    return {
        "cpu_trial": cpu["trial"],
        "cpu": cpu_metrics,
        "gpu": gpu_metrics,
        "cpu_trial_seconds": cpu["duration_seconds"],
        "gpu_worker_seconds": gpu_wall,
        "speedup_fit": cpu_metrics["fit_seconds"] / gpu_metrics["fit_seconds"],
        "speedup_pipeline": cpu["duration_seconds"] / gpu_wall,
        "bootstrap_gpu_minus_cpu": bootstrap,
        "folds": {
            f: {
                k: row[k]
                for k in (
                    "ndcg",
                    "contact_ndcg",
                    "no_contact_ndcg",
                    "fit_seconds",
                    "peak_bytes",
                    "run_id",
                )
            }
            for f, row in cpu["folds"].items()
        },
    }


def run(args):
    from .optuna_protocol import config, model_specs

    cfg = config(args.config)
    if cfg["device"]["task_type"] != "GPU":
        raise ValueError("The fixed GPU comparison requires task_type GPU")
    if args.phase == "benchmark" and args.cpu_root is None:
        raise ValueError("Specify --cpu-root for the saved CPU comparison")
    defaults = {
        "smoke": ("classifier-baseline", "yeti-baseline"),
        "benchmark": tuple(CASES),
        "memory": ("classifier-trial-4", "yeti-baseline"),
    }
    selected = list(dict.fromkeys(args.case or defaults[args.phase]))
    repeat = "yeti-baseline" if args.phase == "smoke" else "yeti-trial-3"
    jobs = [(name, False) for name in selected]
    if repeat in selected and args.phase in {"smoke", "benchmark"}:
        jobs.append((repeat, True))

    from .runtime import configure_values, digest

    configure_values({"threads": cfg["threads"], "memory_bytes": cfg["memory_limit_gb"] * 10**9})
    import mlflow

    from .experiment import ROOT, code_identity, csv_file, fingerprint
    from .experiment_worker import write_json
    from .optuna_protocol import FoldFailed, aggregate, baseline, fit_folds
    from .release import locked, prepared
    from .release_config import load_release
    from .tracking import setup

    path = Path(cfg["release_config"])
    release = load_release(path)
    specs = model_specs(path)
    file, hashes = prepared(release, "train")
    identity = code_identity() | {
        "data_sha256": hashes["parquet_sha256"],
        "raw_sha256": hashes["raw_sha256"],
        "parquet": file.relative_to(Path.cwd()).as_posix(),
        "release_config_sha256": digest(path),
    }
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "phase": args.phase,
        "identity": identity["code_sha256"],
        "train_sha256": identity["data_sha256"],
        "config_sha256": digest(args.config),
        "cases": selected,
    }
    report = {}
    deadline = (
        monotonic() + cfg["timeouts_seconds"]["smoke" if args.phase == "smoke" else "screening"]
    )
    setup({"output": "artifacts", "experiment": "search-ltr-gpu-benchmark"})
    with locked(out / "benchmark.lock"):
        marker = out / "protocol.json"
        if marker.is_file() and read(marker) != protocol:
            raise ValueError("GPU benchmark settings changed. Choose a new --out.")
        write_json(marker, protocol)
        for name, repeated in jobs:
            key = name + ("-repeat" if repeated else "")
            target = out / f"{key}.json"
            if target.is_file() and read(target)["status"] == "FINISHED":
                report[key] = read(target)
                continue
            model, trial, parameters = CASES[name]
            params = parameters or baseline(model)
            row = {
                "case": name,
                "model": model,
                "repeat": repeated,
                "folds": {},
                "device": cfg["device"],
                "parameters": params,
                "status": "FAILED",
            }
            prior = (
                cpu_reference(args.cpu_root.resolve(), model, trial, params, identity, specs[model])
                if args.phase == "benchmark"
                else None
            )
            phase = "smoke" if args.phase == "smoke" else "screening"
            t = monotonic()
            with mlflow.start_run(run_name=f"EXP-GPU-01/{args.phase}/{key}") as run:
                row["mlflow_run"] = run.info.run_id
                mlflow.log_params(
                    cfg["device"]
                    | params
                    | {
                        "phase": args.phase,
                        "case": key,
                        "seed": 42,
                        "data_sha256": identity["data_sha256"],
                    }
                )
                try:
                    gpu = fit_folds(
                        cfg,
                        specs[model],
                        identity,
                        model,
                        params,
                        phase,
                        out,
                        deadline,
                        lambda f, v, row=row: row["folds"].update({f: v}),
                        variant=fingerprint([args.phase, key])[:12],
                        subset={"B"} if args.phase == "memory" else None,
                        fraction=1 if args.phase == "memory" else None,
                    )
                    if args.phase != "memory":
                        row["metrics"] = aggregate(gpu)
                    if prior:
                        row["comparison"] = compare(
                            gpu, prior, args.cpu_root.resolve(), specs[model]
                        )
                    if repeated and report[name]["status"] == "FINISHED":
                        peers = report[name]["folds"]
                        row["repeat_bootstrap"] = pair_reports(
                            gpu,
                            peers,
                            lambda _, f: ROOT / f["runner_experiment"] / f["runner_key"],
                        )
                    row["status"] = "FINISHED"
                except (FoldFailed, TimeoutExpired) as error:
                    row["error"] = str(error)
                    mlflow.set_tag("failure", row["error"])
                finally:
                    row["elapsed_seconds_this_invocation"] = monotonic() - t
                    write_json(target, row)
                    mlflow.log_dict(row, "result.json")
                    if row["status"] != "FINISHED":
                        mlflow.end_run(status="FAILED")
            report[key] = row
        write_json(out / "results.json", {"protocol": protocol, "runs": report})
        csv_file(
            out / "folds.csv",
            [
                {
                    "case": key,
                    "fold": fold,
                    **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
                }
                for key, row in report.items()
                for fold, metrics in row["folds"].items()
            ],
        )
    print(f"GPU results saved in {out}")
    return int(any(row["status"] != "FINISHED" for row in report.values()))
