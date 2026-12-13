"""Command entry point for EXP-OPT-01."""

import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic

from .runtime import configure_values, digest


def register(commands):
    cli = commands.add_parser("optuna", help="Tune CatBoost via the Experiment Runner")
    cli.add_argument("--config", type=Path, default=Path("configs/optuna/exp-opt-01.yaml"))
    cli.add_argument("--out", type=Path, default=Path("artifacts/opt-01"))
    cli.add_argument(
        "--phase",
        choices=("smoke", "screening", "promotion", "confirm", "control"),
        default="screening",
    )
    cli.add_argument("--model", choices=("cat_multi", "cat_yeti"), action="append")
    cli.add_argument("--trials", type=int, help="Total logical screening slots, including baseline")
    cli.add_argument("--timeout", type=int, help="Seconds per model in this invocation")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--dry-run", action="store_true")


def track(study, trial, status, error, values, folds):
    import mlflow

    from .tracking import setup

    setup({"output": "artifacts", "experiment": "search-ltr-optuna"})
    attrs = trial.user_attrs
    with mlflow.start_run(run_name=f"{study.study_name}/{trial.number}") as run:
        trial.set_user_attr("mlflow_run", run.info.run_id)
        mlflow.log_params(
            {
                "study": study.study_name,
                "trial": trial.number,
                "slot": attrs["slot"],
                "kind": attrs["kind"],
                "seed": 42,
                **attrs.get("effective_parameters", {}),
            }
        )
        mlflow.log_dict(study.user_attrs["protocol"], "protocol.json")
        mlflow.log_dict(
            {"status": status, "metrics": values, "folds": folds, "error": error}, "result.json"
        )
        numeric = {k: v for k, v in (values or {}).items() if v is not None}
        numeric.update(
            {
                f"{f}_{k}": r[k]
                for f, r in folds.items()
                if r["status"] == "FINISHED"
                for k in (
                    "ndcg",
                    "contact_ndcg",
                    "no_contact_ndcg",
                    "positive_searches",
                    "fit_seconds",
                    "peak_bytes",
                )
                if r[k] is not None
            }
        )
        if numeric:
            mlflow.log_metrics(numeric)
        if status != "FINISHED":
            mlflow.end_run(status=status)


def control(study, cfg, spec, identity, model, folder, deadline, resume):
    import mlflow

    from .experiment_worker import write_json
    from .optuna_protocol import FoldFailed, fit_folds
    from .optuna_study import completed
    from .tracking import setup

    trials = completed(study)
    plan = study.user_attrs.get("plan", [])
    if not plan or len(trials) != len(plan):
        raise ValueError(f"Complete the frozen A/B confirmation in {study.study_name} first")
    source = {
        "study": study.study_name,
        "finalists": [
            {
                "trial": t.number,
                "kind": t.user_attrs["kind"],
                "ab_ndcg": t.value,
                "parameters": t.user_attrs["effective_parameters"],
            }
            for t in trials
        ],
    }
    marker = folder / "control-plan.json"
    if marker.is_file():
        if json.loads(marker.read_text(encoding="utf-8")) != source:
            raise ValueError("Frozen A/B finalists differ from the control plan")
        if not resume:
            raise ValueError("Use --resume for the existing control plan")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(marker, source)
    setup({"output": "artifacts", "experiment": "search-ltr-optuna-control"})
    before = len(trials)
    for entry in source["finalists"]:
        target = folder / f"trial-{entry['trial']}.json"
        if (
            target.is_file()
            and json.loads(target.read_text(encoding="utf-8"))["status"] == "FINISHED"
        ):
            before -= 1
            continue
        if monotonic() >= deadline:
            break
        row = dict(entry, folds={})
        with mlflow.start_run(run_name=f"{study.study_name}/control/{entry['trial']}") as run:
            row["mlflow_run"] = run.info.run_id
            mlflow.log_params(
                entry["parameters"] | {"ab_study": study.study_name, "ab_trial": entry["trial"]}
            )
            try:
                fit_folds(
                    cfg,
                    spec,
                    identity,
                    model,
                    entry["parameters"],
                    "control",
                    folder,
                    deadline,
                    lambda f, result, row=row: row["folds"].update({f: result}),
                )
                row["status"] = "FINISHED"
                metrics = row["folds"]["control"]
                mlflow.log_metrics({k: v for k, v in metrics.items() if type(v) in {int, float}})
                before -= 1
            except (FoldFailed, TimeoutExpired, KeyboardInterrupt) as error:
                row["status"] = "FAILED" if isinstance(error, FoldFailed) else "KILLED"
                row["failure"] = str(error)
                mlflow.end_run(status=row["status"])
                if isinstance(error, KeyboardInterrupt):
                    raise
            finally:
                write_json(target, row)
    return int(bool(before))


def run(args):
    from .optuna_protocol import FRACTIONS, MODELS, baseline, config, fold_parameters, model_specs

    cfg = config(args.config)
    phase = args.phase
    models = list(dict.fromkeys(args.model or MODELS))
    gpu = cfg["device"]["task_type"] == "GPU"
    cap = min((50 if model == "cat_yeti" else 100) if gpu else 20 for model in models)
    if args.trials is not None and (
        phase not in {"screening", "smoke"} or not 1 <= args.trials <= cap
    ):
        raise ValueError(f"--trials applies only to screening/smoke, between 1 and {cap}")
    if args.timeout is not None and args.timeout < 1:
        raise ValueError("--timeout must be positive")
    count = (
        args.trials
        if args.trials is not None
        else (2 if phase == "smoke" else cfg["screening_trials"])
    )
    if phase == "smoke" and count > 3:
        raise ValueError("Smoke supports at most three trials per model")
    if count > cap:
        raise ValueError(f"Trial budget exceeds the selected model cap of {cap}")
    specs = model_specs(cfg["release_config"])
    if args.dry_run:
        from .experiment_config import FOLDS
        from .release_config import WINDOWS

        print(
            json.dumps(
                {
                    "phase": phase,
                    "device": cfg["device"],
                    "fraction": FRACTIONS[phase],
                    "folds": FOLDS if phase != "control" else WINDOWS["control"][:2],
                    "trial_cap": count
                    if phase in {"screening", "smoke"}
                    else cfg.get(f"{phase}_candidates"),
                    "timeout_seconds_per_model": args.timeout or cfg["timeouts_seconds"][phase],
                    "models": {
                        m: {
                            "reference_features": len(specs[m]["columns"]),
                            "baseline_by_fold": fold_parameters(m, baseline(m)),
                        }
                        for m in models
                    },
                },
                indent=2,
            )
        )
        return 0
    configure_values({"threads": cfg["threads"], "memory_bytes": cfg["memory_limit_gb"] * 10**9})
    import optuna

    from .experiment import code_identity
    from .optuna_report import export, write_rrf
    from .optuna_study import (
        PARENT,
        completed,
        descriptor,
        fixed_plan,
        latest_trials,
        open_study,
        run_trials,
        study_name,
    )
    from .release import locked, prepared
    from .release_config import load_release

    release_path = Path(cfg["release_config"])
    release_cfg = load_release(release_path)
    _, hashes = prepared(release_cfg, "train")
    info = code_identity()
    identity = {
        "raw_sha256": hashes["raw_sha256"],
        "data_sha256": hashes["parquet_sha256"],
        "code_sha256": info["code_sha256"],
        "git_commit": info["git_commit"],
        "release_config_sha256": digest(release_path),
        "parquet": (Path(release_cfg["parquet"]) / "train.parquet").as_posix(),
    }
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    failures = 0

    def open_phase(model, stage, *, create=False):
        return open_study(
            storage,
            study_name(cfg, model, stage),
            descriptor(identity, cfg, model, stage, specs[model]),
            create=create,
        )

    with locked(out / "optuna.lock"):
        storage = optuna.storages.RDBStorage(
            url=f"sqlite:///{(out / 'studies.sqlite3').as_posix()}"
        )
        for model in models:
            deadline = monotonic() + (args.timeout or cfg["timeouts_seconds"][phase])
            folder = out / cfg["name"] / phase / model
            if phase == "control":
                failures += control(
                    open_phase(model, "confirm"),
                    cfg,
                    specs[model],
                    identity,
                    model,
                    folder,
                    deadline,
                    args.resume,
                )
                continue
            parent = open_phase(model, PARENT[phase]) if phase in PARENT else None
            study = open_phase(model, phase, create=True)
            plan = fixed_plan(study, parent, model, phase, cfg)
            limit = count if parent is None else len(plan)
            try:
                run_trials(
                    study,
                    plan,
                    limit,
                    cfg,
                    specs[model],
                    identity,
                    phase,
                    model,
                    folder,
                    deadline,
                    args.resume,
                    lambda t, *data, study=study: track(study, t, *data),
                )
            finally:
                export(study, cfg, specs[model], identity, model, phase, folder)
            failures += len(completed(study)) != limit or len(latest_trials(study)) != limit
        if phase == "confirm":
            try:
                studies = {m: open_phase(m, phase) for m in MODELS}
            except KeyError:
                studies = {}
            if studies:
                write_rrf(out / cfg["name"] / phase, identity["parquet"], studies)
    print(f"Optuna {phase} reports saved in {out / cfg['name'] / phase}")
    return int(bool(failures))
