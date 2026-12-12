"""Controlled CatBoost feature ablations on labeled temporal folds."""

from pathlib import Path
from time import perf_counter

import yaml

from .experiment_config import FOLDS, UniqueLoader, keys
from .runtime import configure_values

MODELS = ("cat-classifier", "yeti")
WINDOWS = FOLDS | {
    "control": {"train_days": [0, 1, 2], "validation_day": 4},
    "stress": {"train_days": [0], "validation_day": 4},
}


def register(commands):
    cli = commands.add_parser("robust", help="Run the CatBoost pCTR and personalization ablations")
    cli.add_argument("--config", type=Path, default=Path("configs/robust/exp-robust-01.yaml"))
    cli.add_argument(
        "--phase", choices=("screening", "confirm", "control", "stress"), default="screening"
    )
    cli.add_argument("--select", nargs="+", metavar="MODEL/VARIANT")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--smoke", action="store_true")


def load_config(path):
    names = (
        "id",
        "raw",
        "parquet",
        "release_config",
        "ensemble_config",
        "control_root",
        "historical_release_root",
        "cache",
        "seed",
        "threads",
        "memory_bytes",
        "screening_fraction",
        "bootstrap_draws",
        "models",
        "variants",
    )
    cfg = keys(yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader), names, "robust")
    if set(cfg) != set(names):
        raise ValueError(f"Missing robustness config keys: {set(names) - set(cfg)}")
    if (cfg["id"], cfg["threads"], cfg["seed"], cfg["screening_fraction"]) != (
        "EXP-ROBUST-01",
        4,
        42,
        0.30,
    ) or not 0 < cfg["memory_bytes"] <= 24_000_000_000:
        raise ValueError("Use the registered experiment, 4 threads, seed 42, 30% and at most 24 GB")
    if type(cfg["bootstrap_draws"]) is not int or cfg["bootstrap_draws"] < 100:
        raise ValueError("Use at least 100 bootstrap draws")
    if cfg["models"] != {
        "cat-classifier": {"iterations": {"A": 200, "B": 400}},
        "yeti": {"iterations": {"A": 80, "B": 80}},
    }:
        raise ValueError("Keep the original A/B iteration budgets")
    if cfg["variants"] != ["baseline", "relative-pctr", "no-pctr", "no-personal"]:
        raise ValueError("Use the preregistered ablations")
    return cfg


def selected_jobs(plans, phase, selectors):
    if phase == "screening":
        if selectors:
            raise ValueError("Screening evaluates the complete registered matrix")
        return list(plans)
    if not selectors:
        raise ValueError("Select ablations using --select MODEL/VARIANT based on A/B")
    chosen = set()
    for selector in selectors:
        model, _, variant = selector.partition("/")
        if variant == "baseline" or (model, variant) not in plans:
            raise ValueError(f"Select a distinct, registered ablation: {selector}")
        chosen.update({(model, "baseline"), (model, variant)})
    return [key for key in plans if key in chosen]


def fit_variant(model, params, columns, train, valid, threads, seed):
    from .screen_models import ModelData, fit, iteration_counts, predict

    t = perf_counter()
    data = ModelData(model, train, columns=columns, valid=valid)
    prepare_seconds = perf_counter() - t
    t = perf_counter()
    estimator = fit(
        data,
        params["iterations"],
        threads,
        seed,
        hyperparameters={k: v for k, v in params.items() if k != "iterations"},
    )
    fit_seconds = perf_counter() - t
    actual, _, _ = iteration_counts(model, estimator)
    t = perf_counter()
    scores = predict(estimator, data, "valid")
    return scores, {
        "design_seconds": prepare_seconds,
        "fit_seconds": fit_seconds,
        "inference_seconds": perf_counter() - t,
        "iterations": actual,
    }


def fold_means(rows):
    from statistics import mean

    by_variant = {}
    for row in rows:
        by_variant.setdefault((row["model"], row["variant"]), {})[row["fold"]] = row
    result = []
    for (model, variant), folds in by_variant.items():
        if set(folds) != set(FOLDS):
            continue
        scores = {
            metric: mean(values) if all(value is not None for value in values) else None
            for metric in ("ndcg", "contact_ndcg", "no_contact_ndcg")
            for values in [[row[metric] for row in folds.values()]]
        }
        baseline = by_variant[model, "baseline"]
        result.append(
            {
                "model": model,
                "variant": variant,
                **scores,
                "delta_vs_baseline": mean(
                    row["ndcg"] - baseline[f]["ndcg"] for f, row in folds.items()
                ),
            }
        )
    return sorted(result, key=lambda row: (row["model"], -row["ndcg"]))


def baseline_cache(cfg, phase, model, fold, reference, data, release, spec, params, registry):
    from .drift_ranking import saved_ab, saved_control
    from .ensemble import align

    if phase == "control":
        frames, missing, provenance = saved_control(
            release,
            Path(cfg["control_root"]),
            reference,
            {model},
            data,
            config_path=Path(cfg["release_config"]),
            historical_root=Path(cfg["historical_release_root"]),
        )
        lineage = provenance[0] if provenance else {}
    else:
        ab = yaml.safe_load(Path(cfg["ensemble_config"]).read_text(encoding="utf-8"))
        rid = ab["components"][model]["runs"][fold]
        meta, _ = registry.metadata(rid, fold)
        row, _ = registry.index[rid]
        if (
            spec["source"][fold] != rid
            or row["fraction"] != 1
            or row["identity"]["raw_sha256"] != data[1]["raw_sha256"]
            or meta["model"] != spec["model"]
            or meta["feature_columns"] != spec["columns"]
            or meta["parameters"] != params
            or meta["objective"] is not None
            or meta["config"]["seed"] != cfg["seed"]
            or meta["config"]["threads"] != cfg["threads"]
            or meta["config"]["features"] != spec["features"]
            or meta["config"]["nlp"] != spec["nlp"]
            or ab["components"][model].get("score", "saved") != "saved"
        ):
            raise ValueError(f"Incompatible cached baseline for {model}/{fold}")
        frames, missing = saved_ab(
            ab, registry, fold, reference, {model}, data[1]["parquet_sha256"]
        )
        lineage = {
            "mode": "verified-saved-fold",
            "run_id": rid,
            "prediction_sha256": meta["artifact_sha256"],
        }
    if model in missing:
        raise ValueError(f"Cached baseline for {model}/{fold} unavailable: {missing[model]}")
    return align({"reference": reference, model: frames[model]})[model].to_numpy(), lineage


def run(args):
    cfg, peak = configure_values(load_config(args.config))
    import mlflow
    import polars as pl

    from .data import KEY
    from .drift_ranking import segment_metadata, segment_scores
    from .drift_stats import sample_searches
    from .ensemble_io import Registry
    from .experiment import csv_file
    from .experiment_worker import write_json
    from .feature_pipeline import FeaturePipeline
    from .metrics import paired_interval, per_search, summarize
    from .release import prepared
    from .release_config import load_release
    from .robust_features import manifests
    from .screen import load_fold, ordered_ids, select_ids
    from .tracking import log_environment, setup

    phase = args.phase
    if args.smoke and phase != "screening":
        raise ValueError("Use --smoke with screening")
    release = load_release(cfg["release_config"])
    components = {name: release["components"][name] for name in MODELS}
    plans = manifests(components, cfg["variants"])
    jobs = selected_jobs(plans, phase, args.select)
    data = prepared(cfg, "train")
    scan = pl.scan_parquet(data[0])
    registry = Registry() if phase == "confirm" else None
    setup({"output": "artifacts", "experiment": "search-ltr-robust"})
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "columns.json", {f"{m}/{v}": plan for (m, v), plan in plans.items()})
    folds = tuple(FOLDS) if phase in {"screening", "confirm"} else (phase,)
    fraction = 1 if phase in {"confirm", "control"} else cfg["screening_fraction"]
    summary, segments, comparisons = [], [], []
    started = perf_counter()
    with mlflow.start_run(
        run_name=f"{cfg['id']}/{phase}" + ("/smoke" if args.smoke else "")
    ) as run:
        log_environment(
            args.config,
            [
                *sorted(Path("ltr").glob("robust*.py")),
                Path(cfg["release_config"]),
                Path(cfg["ensemble_config"]),
            ],
        )
        mlflow.log_params(
            data[1]
            | {
                "phase": phase,
                "smoke": args.smoke,
                "fraction": fraction,
                "seed": cfg["seed"],
                "threads": cfg["threads"],
                "memory_bytes": cfg["memory_bytes"],
                "bootstrap_draws": 100 if args.smoke else cfg["bootstrap_draws"],
            }
        )
        for fold in folds:
            window = WINDOWS[fold]
            day = window["validation_day"]
            train, valid = load_fold(
                {"cache": cfg["parquet"], "screen": {"folds": WINDOWS}}, fold, text=True
            )
            if args.smoke:
                train = sample_searches(train, 240, cfg["seed"])
                valid = sample_searches(valid, 500, cfg["seed"])
            elif fraction != 1:
                ids = ordered_ids(train, cfg["seed"], "volume")
                train = select_ids(train, ids[: int(len(ids) * fraction)])
            earlier = (
                scan.filter(pl.col("day") < day)
                .select("item_id")
                .unique()
                .collect(engine="streaming")
            )
            metadata = segment_metadata(valid, earlier)
            del earlier
            reference = valid.select(*KEY, "target", pl.col("pctr").alias("score"))
            for name, spec in components.items():
                variants = [v for m, v in jobs if m == name]
                if not variants:
                    continue
                budget = cfg["models"][name]["iterations"]
                params = (
                    release["final_fit"]["parameters"][name]
                    if fold == "control"
                    else {"iterations": budget["A" if fold == "stress" else fold]}
                )
                if spec["objective"] is not None or spec["seed"] != cfg["seed"]:
                    raise ValueError("The fixed baseline model definition changed")
                if args.smoke:
                    params = {"iterations": 8}
                pipe = FeaturePipeline(
                    spec | {"cache": {"directory": cfg["cache"], "features": True}},
                    {"data_sha256": data[1]["parquet_sha256"]},
                    {"fold": f"robust-{fold}", "fraction": fraction},
                )
                if pipe.columns != spec["columns"]:
                    raise ValueError(f"Current feature order differs from frozen order: {name}")
                t = perf_counter()
                views = pipe.transform_parts(train, valid=valid)
                feature_seconds = perf_counter() - t
                grouped = {}
                for variant in variants:
                    plan = plans[name, variant]
                    t = perf_counter()
                    with mlflow.start_run(
                        run_name=f"{fold}/{name}/{variant}", nested=True
                    ) as child:
                        source = {"mode": "new-diagnostic-fit"}
                        if variant == "baseline" and phase in {"confirm", "control"}:
                            values, source = baseline_cache(
                                cfg,
                                phase,
                                name,
                                fold,
                                reference,
                                data,
                                release,
                                spec,
                                params,
                                registry,
                            )
                            timings = {
                                "design_seconds": None,
                                "fit_seconds": None,
                                "inference_seconds": None,
                                "iterations": params["iterations"],
                            }
                        else:
                            values, timings = fit_variant(
                                spec["model"],
                                params,
                                plan["kept"],
                                views["train"],
                                views["valid"],
                                cfg["threads"],
                                cfg["seed"],
                            )
                        groups = per_search(reference.with_columns(pl.Series("score", values)))
                        grouped[variant] = groups
                        row = {
                            "model": name,
                            "variant": variant,
                            "fold": fold,
                            "day": day,
                            "fraction": fraction if not args.smoke else None,
                            "smoke": args.smoke,
                            "train_searches": train["search_id"].n_unique(),
                            "train_rows": len(train),
                            "valid_searches": valid["search_id"].n_unique(),
                            "valid_rows": len(valid),
                            "eligible_searches": len(groups),
                            "feature_count": len(plan["kept"]),
                            "source": source,
                            "mlflow_run": child.info.run_id,
                            "shared_feature_seconds": feature_seconds,
                            "elapsed_seconds": perf_counter() - t,
                            "peak_process_bytes": peak(),
                            **summarize(groups),
                            **timings,
                        }
                        mlflow.log_params(
                            {
                                "model": name,
                                "variant": variant,
                                "fold": fold,
                                "seed": cfg["seed"],
                                "train_days": window["train_days"],
                                "feature_count": len(plan["kept"]),
                                "smoke": args.smoke,
                                "prediction_source": source["mode"],
                                **params,
                            }
                        )
                        mlflow.log_metrics(
                            {k: v for k, v in row.items() if type(v) in {int, float}}
                        )
                        mlflow.log_dict(plan, "columns.json")
                        mlflow.log_dict(row, "result.json")
                        write_json(out / f"{fold}-{name}-{variant}.json", row)
                        summary.append(row)
                del views
                _, slices = segment_scores(grouped, metadata, fold, day, baseline="baseline")
                segments.extend(item | {"variant": item["model"], "model": name} for item in slices)
                for variant in variants[1:]:
                    result = paired_interval(
                        grouped[variant],
                        grouped["baseline"],
                        seed=cfg["seed"],
                        draws=100 if args.smoke else cfg["bootstrap_draws"],
                    )
                    comparisons.append(
                        {
                            "model": name,
                            "fold": fold,
                            "variant": variant,
                            "searches": len(grouped[variant]),
                            "draws": 100 if args.smoke else cfg["bootstrap_draws"],
                            **result,
                        }
                    )
        report = {
            "experiment": cfg["id"],
            "phase": phase,
            "smoke": args.smoke,
            "mlflow_run": run.info.run_id,
            "elapsed_seconds": perf_counter() - started,
            "peak_process_bytes": peak(),
            "ranking": summary,
            "fold_means": fold_means(summary),
            "segments": segments,
            "bootstrap": comparisons,
        }
        write_json(out / "results.json", report)
        for key in ("ranking", "fold_means", "segments", "bootstrap"):
            csv_file(out / f"{key}.csv", report[key])
        mlflow.log_metrics({k: report[k] for k in ("elapsed_seconds", "peak_process_bytes")})
        mlflow.log_artifacts(str(out), artifact_path="diagnostics")
    print(f"Diagnostics saved in {out} (MLflow {report['mlflow_run']})")
    return 0
