"""Run a single experiment combination under the existing memory guard."""

import json
import sys
import time
import warnings
from argparse import Namespace
from pathlib import Path

from .runtime import configure_values


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def execute(directory):
    wall_start = time.perf_counter()
    spec = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    cfg, peak = configure_values(spec["runtime"])
    if "ltr03" in spec["config"]:
        from .ltr03.worker import execute as execute_ltr03

        return execute_ltr03(directory, spec, cfg, peak, wall_start)

    import joblib
    import mlflow
    import numpy as np
    import polars as pl

    from .catboost_device import fitted_parameters
    from .experiment_config import needs_text
    from .feature_pipeline import FeaturePipeline, keys_digest
    from .gpu_telemetry import NvidiaMonitor
    from .screen import SearchMetric, load_fold, ordered_ids, select_ids, train_run
    from .tracking import setup

    setup(cfg)
    row = spec["combination"]
    options = dict(row["parameters"])
    iterations = options.pop("max_iter" if row["model"] == "logistic" else "iterations")
    if "smoke" in cfg:
        iterations = min(iterations, cfg["smoke"]["iterations"])
    early = spec["config"]["early_stopping"]["enabled"]
    device = spec["config"].get("device", {"task_type": "CPU"})
    if "device" in spec["config"]:
        options.update(device)
    phase = "duration" if early else "volume"
    cfg["screen"]["max_iterations"] = iterations
    args = Namespace(**row, iterations=None if early else iterations, phase=phase)
    with mlflow.start_run(
        run_name=f"{spec['config']['id']}/{row['model']}/{row['fold']}/{row['fraction']}/{row['variant']}"
    ) as run:
        result = {
            **row,
            "experiment": spec["config"]["id"],
            "identity": spec["identity"],
            "run_id": run.info.run_id,
            "status": "RUNNING",
        }
        run_path = directory / "result.json"
        write_json(run_path, result)
        monitor = None
        try:
            if device["task_type"] == "GPU":
                monitor = NvidiaMonitor(device["devices"])
                monitor.start()
            if "-features01-" in spec["config"]["id"]:
                from .experiment import fingerprint
                from .runtime import digest

                files = sorted(
                    [
                        *Path("ltr").rglob("*.py"),
                        Path("uv.lock"),
                        *Path("configs/features-01").glob("*.yaml"),
                    ]
                )
                actual_sources = {p.as_posix(): digest(p) for p in files}
                result["worker_sources_sha256"] = fingerprint(actual_sources)
                mlflow.log_param("worker_sources_sha256", result["worker_sources_sha256"])
                mlflow.log_dict(actual_sources, "worker-sources.json")
            mlflow.log_dict(spec["config"], "experiment.json")
            mlflow.log_dict(spec["identity"], "identity.json")
            mlflow.log_params(
                {
                    "experiment_id": result["experiment"],
                    "features": row.get("features", "F0"),
                    "memory_limit_bytes": cfg["memory_bytes"],
                    "data_sha256": spec["identity"]["data_sha256"],
                    "git_commit": spec["identity"]["git_commit"],
                    "code_sha256": spec["identity"]["code_sha256"],
                    "config_sha256": spec["identity"]["config_sha256"],
                    **device,
                    **{f"model_{k}": v for k, v in row["parameters"].items()},
                }
            )
            started = time.perf_counter()
            feature_config = spec["config"]
            identity = spec["identity"].copy()
            legacy = set()
            for path in Path("artifacts/experiments").glob("*/*/job.json"):
                previous = json.loads(path.read_text(encoding="utf-8"))
                source = previous["identity"]
                if (
                    "resources" not in previous["config"]
                    and source["data_sha256"] == identity["data_sha256"]
                    and set(previous["config"]["features"]).issubset({"F0", "F1", "F5", "F7"})
                ):
                    legacy.add(source["code_sha256"])
            identity["legacy_feature_code"] = sorted(legacy)
            pipeline = (
                FeaturePipeline(feature_config, identity, row)
                if feature_config["features"] != ["F0"]
                else None
            )
            train, valid = load_fold(cfg, row["fold"], text=needs_text(feature_config["features"]))
            if "smoke" in cfg:
                train = select_ids(
                    train,
                    ordered_ids(train, cfg["screen"]["seed"], "optuna-smoke")[
                        : cfg["smoke"]["train_searches"]
                    ],
                )
                valid = select_ids(
                    valid,
                    ordered_ids(valid, cfg["screen"]["seed"], "optuna-smoke")[
                        : cfg["smoke"]["validation_searches"]
                    ],
                )
            load_seconds = time.perf_counter() - started
            reference = SearchMetric(valid).groups(valid["pctr"].to_numpy().astype(np.float32))
            save_settings = spec["config"]["save"]
            effective = {}

            def save(model, frame, scores, components):
                if cfg.get("optuna_protocol"):
                    effective.update(fitted_parameters(model))
                if cfg.get("ltr04"):
                    if row["model"] == "lgb_xendcg":
                        effective.update(
                            model.get_params(), device_type=model.booster_.params["device_type"]
                        )
                    else:
                        effective.update(
                            fitted_parameters(model), random_seed=int(model.random_seed_)
                        )
                    mlflow.log_dict(effective, "effective.json")
                if "model_seed" in row:
                    actual = int(model.random_seed_)
                    if actual != row["model_seed"]:
                        raise ValueError("CatBoost fitted model seed differs from the request")
                    effective["random_seed"] = actual
                    mlflow.log_param("effective_model_seed", actual)
                    mlflow.log_param("effective_loss_function", effective["loss_function"])
                if save_settings["predictions"]:
                    frame.select("search_id", "item_id", "target").with_columns(
                        pl.Series("score", scores),
                        *(pl.Series(name, value) for name, value in components.items()),
                    ).write_parquet(directory / "predictions.parquet")
                if save_settings["weights"]:
                    joblib.dump(model, directory / "model.joblib", compress=3)

            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                params, stats, groups, curve, native = train_run(
                    args,
                    cfg,
                    train,
                    valid,
                    peak,
                    mlflow,
                    hyperparameters=options,
                    save=save,
                    pipeline=pipeline,
                    objective=feature_config.get("objective"),
                    ranking_loss=feature_config.get("ranking_loss"),
                    raw_rank_labels=feature_config.get("raw_rank_labels", False),
                )
            groups.write_parquet(directory / "groups.parquet")
            if pipeline is not None:
                stats["feature_seconds"] = pipeline.build_seconds
            pctr = reference["ndcg"].mean()
            baseline = spec["baseline"]
            stats.update(
                pctr_ndcg=pctr,
                delta_pctr=stats["ndcg"] - pctr,
                baseline_ndcg=pctr if baseline is None else baseline["ndcg"],
                positive_searches=len(groups),
                contact_searches=int(groups["contact"].sum()),
                prepare_seconds=stats["prepare_seconds"] + load_seconds,
                peak_bytes=peak(),
            )
            stats["delta_baseline"] = stats["ndcg"] - stats["baseline_ndcg"]
            stats["worker_wall_seconds"] = time.perf_counter() - wall_start
            if monitor is not None:
                result["gpu_telemetry"] = monitor.stop()
                monitor = None
                stats.update(
                    {
                        f"gpu_{k}": v
                        for k, v in result["gpu_telemetry"].items()
                        if type(v) in (float, int)
                    }
                )
            result.update(
                params=params,
                metrics=stats,
                baseline=baseline,
                curve=curve,
                native_curve=native,
                warnings=sorted({str(w.message) for w in captured}),
                status="FINISHED",
                feature_columns=pipeline.columns if pipeline else train.columns[4:],
                feature_cache=pipeline.events if pipeline else [],
                objective=feature_config.get("objective"),
            )
            if cfg.get("optuna_protocol") or cfg.get("ltr04"):
                ids = ordered_ids(train, cfg["screen"]["seed"], "volume")
                if args.fraction != 1:
                    ids = ids[: int(len(ids) * args.fraction)]
                result.update(
                    cohort_sha256=keys_digest(groups, ["search_id", "contact"]),
                    train_searches_sha256=keys_digest(
                        pl.DataFrame({"search_id": ids}), ["search_id"]
                    ),
                    effective_model_parameters=effective,
                )
            if "model_seed" in row or cfg.get("ltr04"):
                from .runtime import digest

                result["prediction_sha256"] = digest(directory / "predictions.parquet")
                result["groups_sha256"] = digest(directory / "groups.parquet")
                if save_settings["weights"]:
                    result["model_sha256"] = digest(directory / "model.joblib")
            mlflow.log_param("feature_count", len(result["feature_columns"]))
            mlflow.log_metrics(
                {k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}
            )
            mlflow.log_dict(result, "result.json")
            write_json(run_path, result)
        except (Exception, KeyboardInterrupt) as error:
            status = "KILLED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            result.update(
                status=status, error=f"{type(error).__name__}: {error}", peak_bytes=peak()
            )
            if monitor is not None:
                result["gpu_telemetry"] = monitor.stop()
            message = str(error).casefold()
            if device["task_type"] == "GPU" and any(
                s in message
                for s in (
                    "out of memory",
                    "cudaerrormemoryallocation",
                    "cuda error 2:",
                    "cuda error 2 ",
                )
            ):
                result["failure_kind"] = "CUDA_OOM"
                mlflow.set_tag("failure_kind", "CUDA_OOM")
            mlflow.set_tag("error", result["error"][:1000])
            mlflow.end_run(status=status)
            write_json(run_path, result)
            raise


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
