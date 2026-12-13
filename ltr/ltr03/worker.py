"""Run one guarded EXP-LTR-03 fold in the shared experiment runner."""

from time import perf_counter


def execute(directory, spec, cfg, peak, wall_start):
    import joblib
    import mlflow
    import polars as pl

    from ltr.data import KEY
    from ltr.experiment_worker import write_json
    from ltr.feature_pipeline import FeaturePipeline, keys_digest
    from ltr.gpu_telemetry import NvidiaMonitor
    from ltr.metrics import per_search, summarize
    from ltr.release_worker import write_binary
    from ltr.screen import load_fold, ordered_ids, select_ids
    from ltr.tracking import setup

    from .models import fit_model, score

    setup(cfg)
    row = spec["combination"]
    config = spec["config"]
    candidate = config["ltr03"]
    with mlflow.start_run(run_name=f"{config['id']}/{row['fold']}") as run:
        result = {
            **row,
            "experiment": config["id"],
            "identity": spec["identity"],
            "run_id": run.info.run_id,
            "status": "RUNNING",
        }
        path = directory / "result.json"
        write_json(path, result)
        monitor = NvidiaMonitor("0")
        monitor.start()
        try:
            mlflow.log_dict(spec, "job.json")
            mlflow.log_params(
                {
                    "candidate": candidate,
                    "fold": row["fold"],
                    "fraction": row["fraction"],
                    "seed": config["seed"],
                    "memory_bytes": cfg["memory_bytes"],
                    **row["parameters"],
                    **spec["identity"],
                }
            )
            started = perf_counter()
            train, valid = load_fold(cfg, row["fold"], text=True)
            ids = ordered_ids(train, config["seed"], "volume")
            ids = ids[: int(len(ids) * row["fraction"])]
            if not ids:
                raise ValueError("Selected no training searches")
            if row["fraction"] != 1:
                train = select_ids(train, ids)
            pipeline = FeaturePipeline(config, spec["identity"], row)
            parts = pipeline.transform_parts(train, valid=valid)
            if pipeline.columns != config["columns"]:
                raise ValueError("Feature order differs from frozen E5-base classifier")
            model, params = fit_model(
                candidate,
                parts.pop("train"),
                pipeline.columns,
                row["parameters"],
                cfg["threads"],
                config["seed"],
            )
            inference_start = perf_counter()
            scores = score(candidate, model, parts.pop("valid"), pipeline.columns)
            inference = perf_counter() - inference_start
            pred = valid.select(*KEY, "target").with_columns(pl.Series("score", scores))
            groups = per_search(pred)
            result.update(
                train_searches_sha256=keys_digest(pl.DataFrame({"search_id": ids}), ["search_id"]),
                cohort_sha256=keys_digest(groups, ["search_id", "contact"]),
                columns=pipeline.columns,
                effective=params,
                prediction_sha256=write_binary(
                    directory, "predictions.parquet", pred.write_parquet
                ),
                groups_sha256=write_binary(directory, "groups.parquet", groups.write_parquet),
                model_sha256=write_binary(
                    directory, "model.joblib", lambda f: joblib.dump(model, f, compress=3)
                ),
            )
            metrics = summarize(groups) | {
                "positive_searches": len(groups),
                "train_searches": len(ids),
                "train_rows": len(train),
                "validation_rows": len(valid),
                "fit_seconds": params["fit_seconds"],
                "inference_seconds": inference,
                "feature_seconds": pipeline.build_seconds,
                "load_feature_fit_seconds": inference_start - started,
                "peak_bytes": peak(),
                "wall_seconds": perf_counter() - wall_start,
            }
            result.update(status="FINISHED", metrics=metrics, gpu_telemetry=monitor.stop())
            monitor = None
            mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
            mlflow.log_dict(params, "effective.json")
            mlflow.log_dict(result, "result.json")
            write_json(path, result)
        except (Exception, KeyboardInterrupt) as exc:
            result.update(
                status="KILLED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                error=f"{type(exc).__name__}: {exc}",
                peak_bytes=peak(),
            )
            if monitor is not None:
                result["gpu_telemetry"] = monitor.stop()
            mlflow.end_run(status=result["status"])
            write_json(path, result)
            raise
