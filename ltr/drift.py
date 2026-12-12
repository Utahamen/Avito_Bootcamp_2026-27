"""Command for an isolated, train-only distribution shift study."""

from pathlib import Path
from time import perf_counter

import yaml

from .runtime import configure_values


def register(commands):
    cli = commands.add_parser("drift", help="Run train-only distribution shift diagnostics")
    cli.add_argument("--config", type=Path, default=Path("configs/drift/exp-drift-01.yaml"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--ranking-only", action="store_true", help="Evaluate saved scores only")


def load_config(path, smoke):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    days = cfg["days"]
    if days != sorted(set(days)) or not days or not set(days) <= set(range(5)) or len(days) < 2:
        raise ValueError("Select ordered, unique labeled days from 0 through 4")
    if not cfg["pairs"] or any(a >= b or a not in days or b not in days for a, b in cfg["pairs"]):
        raise ValueError("Adversarial pairs must be increasing and use configured labeled days")
    if cfg["threads"] != 4 or cfg["seed"] != 42 or not 0 < cfg["memory_bytes"] <= 24_000_000_000:
        raise ValueError("Use 4 threads, seed 42 and at most 24 GB")
    if not 0 < cfg["holdout"] < 1:
        raise ValueError("Holdout fraction must be in (0, 1)")
    for name in (
        "frequency_rows",
        "iterations",
        "logistic_max_iter",
        "permutations",
        "adversarial_searches_per_day",
        "distribution_searches_per_day",
    ):
        if name == "distribution_searches_per_day" and cfg[name] is None:
            continue
        if type(cfg[name]) is not int or cfg[name] < 2:
            raise ValueError(f"{name} must be an integer >= 2")
    if smoke:
        cfg.update(
            distribution_searches_per_day=70,
            adversarial_searches_per_day=70,
            pairs=cfg["pairs"][-1:],
            iterations=12,
            permutations=1,
        )
    return cfg


def read_days(scan, dates, cap, seed):
    import polars as pl

    from .data import SCHEMA
    from .drift_stats import sample_searches

    days = {}
    for day in dates:
        rows = scan.filter(pl.col("day") == day).select(c for c in SCHEMA if c != "day")
        days[day] = sample_searches(rows, cap, seed).collect()
        if days[day].is_empty():
            raise ValueError(f"No data for requested day {day}")
    return days


def plots(out, days, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    fields = (
        "pctr",
        "price",
        "item_age_days",
        "search_size",
        "user_views_7d",
        "user_logcat_hours_since_view",
        "price_vs_user_logcat_median_7d",
        "f5_bm25",
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
    prob = np.linspace(0, 1, 201)
    for name, ax in zip(fields, axes.flat, strict=True):
        for day, frame in days.items():
            col = (
                frame.group_by("search_id").agg(pl.col(name).first())[name]
                if name == "search_size"
                else frame[name]
            )
            values = col.drop_nulls().to_numpy()
            values = values[np.isfinite(values)]
            if len(values):
                ax.plot(np.quantile(values, prob), prob, label=f"Day {day}")
        ax.set_title(name)
        ax.set_ylabel("Cumulative share (quantile grid)")
        if name in {"price", "item_age_days", "user_views_7d"}:
            ax.set_xscale("symlog")
    axes.flat[0].legend()
    fig.savefig(out / "distributions.png", dpi=130)
    plt.close(fig)
    pairs = sorted({(m["reference"], m["other"]) for m in metrics})
    families = sorted({m["family"] for m in metrics})
    values = np.full((len(families), len(pairs)), np.nan)
    for i, family in enumerate(families):
        for j, (left, right) in enumerate(pairs):
            shifts = [
                (m.get("js") if family == "categorical" else m.get("ks"))
                for m in metrics
                if m["unit"] == "search"
                and m["family"] == family
                and (m["reference"], m["other"]) == (left, right)
            ]
            finite = [v for v in shifts if v is not None]
            if finite:
                values[i, j] = max(finite)
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    image = ax.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="magma")
    ax.set_xticks(range(len(pairs)), [f"{a} → {b}" for a, b in pairs])
    ax.set_yticks(range(len(families)), families)
    ax.set_title("Largest equal-search shift in each feature family")
    fig.colorbar(image, label="KS for numeric; Jensen–Shannon divergence for categorical")
    fig.savefig(out / "heatmap.png", dpi=130)
    plt.close(fig)


def run(args):
    cfg, peak = configure_values(load_config(args.config, args.smoke))
    import mlflow
    import polars as pl

    from .drift_adversarial import adversarial
    from .drift_ranking import ranking
    from .drift_stats import distributions, feature_views
    from .ensemble_io import Registry
    from .experiment import csv_file
    from .experiment_worker import write_json
    from .release import prepared
    from .tracking import log_environment, setup

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = prepared(cfg, "train")
    scan = pl.scan_parquet(data[0])
    identity = {"data_sha256": data[1]["parquet_sha256"]}
    registry = Registry()
    setup({"output": "artifacts", "experiment": "search-ltr-drift"})
    start = perf_counter()
    with mlflow.start_run(run_name="EXP-DRIFT-01-smoke" if args.smoke else "EXP-DRIFT-01") as run:
        log_environment(args.config, sorted(Path("ltr").glob("drift*.py")))
        mlflow.log_params(
            {
                k: cfg[k]
                for k in (
                    "seed",
                    "threads",
                    "memory_bytes",
                    "days",
                    "pairs",
                    "holdout",
                    "distribution_searches_per_day",
                    "adversarial_searches_per_day",
                    "iterations",
                    "logistic_max_iter",
                    "permutations",
                )
            }
            | data[1]
            | {"smoke": args.smoke, "ranking_only": args.ranking_only}
        )
        report = {}
        if not args.ranking_only:
            dates = cfg["days"]
            raw = read_days(scan, dates, cfg["distribution_searches_per_day"], cfg["seed"])
            reference = dates[0]
            views = feature_views(
                raw.pop(reference),
                {f"day{d}": f for d, f in raw.items()},
                cfg,
                identity,
                f"descriptive-{reference}",
            )
            del raw
            days = {d: views["train" if d == reference else f"day{d}"] for d in dates}
            del views
            metrics, frequencies, profiles = distributions(days, cfg["frequency_rows"])
            plots(out, days, metrics)
            del days
            report = {
                "distribution": metrics,
                "category_frequencies": frequencies,
                "daily_profiles": profiles,
            }
            dates = sorted({d for p in cfg["pairs"] for d in p})
            raw = read_days(scan, dates, cfg["adversarial_searches_per_day"], cfg["seed"])
            report["adversarial"], report["permutation"] = adversarial(raw, cfg, identity)
            del raw
        report.update(ranking(scan, cfg, data, 500 if args.smoke else None, registry))
        for name, entries in report.items():
            csv_file(out / f"{name}.csv", entries)
        summary = {
            "experiment": "EXP-DRIFT-01",
            "smoke": args.smoke,
            "ranking_only": args.ranking_only,
            "mlflow_run": run.info.run_id,
            "elapsed_seconds": perf_counter() - start,
            "peak_memory_bytes": peak(),
            "data": data[1],
            "reports": {name: len(rows) for name, rows in report.items()},
            "daily_profiles": report.get("daily_profiles", []),
            "adversarial": report.get("adversarial", []),
            "ranking": report["ranking"],
            "ranking_unavailable": report["ranking_unavailable"],
        }
        write_json(out / "summary.json", summary)
        write_json(out / "results.json", summary | report)
        mlflow.log_metrics({k: summary[k] for k in ("elapsed_seconds", "peak_memory_bytes")})
        mlflow.log_metrics(
            {
                f"auc_search.{r['reference']}-{r['other']}.{r['group']}.{r['model']}": r[
                    "auc_search"
                ]
                for r in report.get("adversarial", [])
            }
            | {
                f"ndcg_at_10.{r['fold']}.{r['model']}": r["ndcg"]
                for r in report["ranking"]
                if r["ndcg"] is not None
            }
        )
        mlflow.log_artifacts(str(out), artifact_path="diagnostics")
    print(f"Diagnostics saved in {out} (MLflow {summary['mlflow_run']})")
    return 0
