"""Read-only segment evaluation on verified historical scores."""

import json
from itertools import combinations
from pathlib import Path

import polars as pl
import yaml
from mlflow.exceptions import MlflowException

from .data import KEY
from .drift_stats import sample_searches
from .ensemble import align, blend, component_score
from .experiment_config import FOLDS
from .metrics import per_search, summarize
from .release import component_job, existing_predictions
from .release_config import WINDOWS, load_release
from .release_recovery import CAT_MODELS, HistoricalControl
from .runtime import digest

MODELS = ["cat-classifier", "yeti", "pairs-ab", "extended-a", "transfer-b", "pctr"]


def saved_ab(cfg, registry, fold, reference, names, sha):
    frames, missing = {"pctr": reference}, {}
    for name in sorted(names):
        spec = cfg["components"][name]
        try:
            meta, path = registry.metadata(spec["runs"][fold], fold)
            if meta["data_sha256"] != sha:
                raise ValueError("Artifact and data version differ")
            schema = pl.read_parquet_schema(path)
            cols = ["score"] if spec.get("score", "saved") == "saved" else ["p1", "p3"]
            if "fold" in schema and pl.read_parquet(path, columns=["fold"])[
                "fold"
            ].unique().to_list() != [fold]:
                raise ValueError("Artifact contains a different fold")
            candidate = component_score(
                pl.read_parquet(path, columns=[*KEY, "target", *cols]), spec
            )
            align({"pctr": reference, name: candidate})
            frames[name] = candidate
        except (ValueError, KeyError, OSError, MlflowException, pl.exceptions.PolarsError) as error:
            missing[name] = type(error).__name__
    return frames, missing


def saved_control(cfg, root, reference, names, data, *, config_path, historical_root=None):
    frames, missing = {"pctr": reference}, {}
    provenance = []
    plan_file = root / "plan.json"
    if not plan_file.is_file():
        return frames, dict.fromkeys(names, "verified control plan unavailable"), provenance
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    if (
        plan.get("mode") != "control"
        or plan.get("windows") != list(WINDOWS["control"][:2])
        or plan.get("train_hashes") != data[1]
        or plan.get("config") != cfg
        or plan.get("config_sha256") != digest(config_path)
    ):
        raise ValueError("Control plan, configuration or source data differ")
    if historical_root is not None and historical_root.resolve() / "control" == root.resolve():
        raise ValueError("Historical control must be read from a different directory")
    bridge = HistoricalControl(historical_root, plan, data) if historical_root else None
    for name in sorted(names):
        try:
            directory, job = component_job(cfg, plan, "control", name, root, data)
            run = existing_predictions(directory, job)
            if run is None and bridge is not None and job["component"]["model"] in CAT_MODELS:
                run = bridge.use(cfg, plan, root, name)
            if run is None:
                missing[name] = "verified control score unavailable"
                continue
            if run["fit"]["columns"] != run["job"]["component"]["columns"]:
                raise ValueError("Control feature columns differ")
            path = run["directory"] / (run["job"]["prediction_name"] + ".parquet")
            candidate = pl.read_parquet(path, columns=[*KEY, "target", "score"])
            align({"pctr": reference, name: candidate})
            frames[name] = candidate
            provenance.append(
                {
                    "component": name,
                    "prediction_sha256": run["prediction"]["sha256"],
                    "model_sha256": run["fit"]["sha256"],
                    **(run.get("provenance") or {"mode": "verified-current-read-only"}),
                }
            )
        except (ValueError, KeyError, OSError, pl.exceptions.PolarsError) as error:
            missing[name] = type(error).__name__
    return frames, missing, provenance


def bin_label(expr, upper, labels):
    result = pl.lit(labels[-1])
    for edge, label in reversed(list(zip(upper, labels, strict=False))):
        result = pl.when(expr <= edge).then(pl.lit(label)).otherwise(result)
    return result


def segment_metadata(raw, earlier):
    seen = earlier.select("item_id").unique().with_columns(pl.lit(True).alias("_seen"))
    raw = raw.join(seen, on="item_id", how="left")

    def flag(name):
        return (
            pl.when(pl.col(name).count() == 0)
            .then(pl.lit("missing"))
            .when(pl.col(name).n_unique() > 1)
            .then(pl.lit("mixed"))
            .when(pl.col(name).first() == 1)
            .then(pl.lit("yes"))
            .otherwise(pl.lit("no"))
            .alias(name)
        )

    sizes = bin_label(pl.len(), [10, 30, 100], ["1–10", "11–30", "31–100", "101+"])
    recency = pl.col("user_logcat_hours_since_view").min()
    category = (
        pl.when(pl.col("category").count() == 0)
        .then(pl.lit("missing"))
        .when(pl.col("category").n_unique() > 1)
        .then(pl.lit("mixed"))
        .otherwise(pl.col("category").first().cast(pl.String))
    )
    return raw.group_by("search_id").agg(
        flag("user_known"),
        flag("user_history_present"),
        pl.when(pl.col("_seen").is_null().all())
        .then(pl.lit("all_new"))
        .when(pl.col("_seen").is_not_null().all())
        .then(pl.lit("all_seen"))
        .otherwise(pl.lit("mixed"))
        .alias("earlier_items"),
        category.alias("category"),
        sizes.alias("search_size"),
        pl.when(recency.is_null())
        .then(pl.lit("missing"))
        .otherwise(bin_label(recency, [24, 72], ["0–24h", ">24–72h", ">72h"]))
        .alias("recency"),
    )


def segment_scores(scores, metadata, fold, day, *, baseline=None):
    summary, slices = [], []
    if baseline is None:
        baseline = "cat-classifier" if "cat-classifier" in scores else "pctr"
    ref = scores[baseline].select("search_id", pl.col("ndcg").alias("_baseline"))
    for name, result in scores.items():
        summary.append(
            {
                "fold": fold,
                "day": day,
                "model": name,
                "searches": len(result),
                **summarize(result),
            }
        )
        queries = (
            result.join(ref, on="search_id", how="left", validate="1:1")
            .join(metadata, on="search_id", how="left", validate="1:1")
            .with_columns(
                pl.when("contact")
                .then(pl.lit("contact"))
                .otherwise(pl.lit("positive_no_contact"))
                .alias("action")
            )
        )
        for axis in [c for c in metadata.columns if c != "search_id"] + ["action"]:
            segments = (
                queries.group_by(axis)
                .agg(
                    pl.len().alias("searches"),
                    pl.col("ndcg").mean(),
                    (pl.col("ndcg") - pl.col("_baseline")).mean().alias("delta_vs_baseline"),
                )
                .sort(axis)
            )
            for item in segments.rename({axis: "segment"}).to_dicts():
                slices.append(
                    {
                        "fold": fold,
                        "day": day,
                        "model": name,
                        "axis": axis,
                        "baseline": baseline,
                        **item,
                        "share": item["searches"] / len(result),
                        "contribution_vs_baseline": item["delta_vs_baseline"]
                        * item["searches"]
                        / len(result),
                    }
                )
    return summary, slices


def temporal_contributions(slices):
    index = {}
    for row in slices:
        key = (row["model"], row["axis"])
        index.setdefault(key, {}).setdefault(row["day"], {})[row["segment"]] = row
    result = []
    for (model, axis), days in index.items():
        for left, right in combinations(sorted(days), 2):
            for segment in sorted(set(days[left]) | set(days[right])):
                a, b = days[left].get(segment), days[right].get(segment)
                sa, sb = (a["share"] if a else 0), (b["share"] if b else 0)
                qa, qb = (a or b)["ndcg"], (b or a)["ndcg"]
                result.append(
                    {
                        "model": model,
                        "axis": axis,
                        "segment": segment,
                        "reference": left,
                        "other": right,
                        "reference_searches": a["searches"] if a else 0,
                        "other_searches": b["searches"] if b else 0,
                        "mix_contribution": (sb - sa) * (qa + qb) / 2,
                        "within_segment_contribution": (qb - qa) * (sa + sb) / 2,
                    }
                )
    return result


def ranking(scan, cfg, data, cap, registry):
    ab = yaml.safe_load(Path(cfg["ensemble_config"]).read_text(encoding="utf-8"))
    config_path = Path(cfg["release_config"])
    release = load_release(config_path)
    specs = {
        name: release["candidates"][name]
        for name in MODELS
        if name in {"pairs-ab", "extended-a", "transfer-b"}
    }
    required = {"cat-classifier", "yeti"} | {n for spec in specs.values() for n in spec["order"]}
    scores, slices, unavailable, provenance = [], [], [], []
    for fold, day in [(f, FOLDS[f]["validation_day"]) for f in ("A", "B")] + [("control", 4)]:
        day_scan = scan.filter(pl.col("day") == day)
        reference = day_scan.select(*KEY, "target", pl.col("pctr").alias("score")).collect()
        if fold == "control":
            frames, missing, provenance = saved_control(
                release,
                Path(cfg["control_root"]),
                reference,
                required,
                data,
                config_path=config_path,
                historical_root=Path(cfg["historical_release_root"])
                if cfg.get("historical_release_root")
                else None,
            )
        else:
            frames, missing = saved_ab(
                ab, registry, fold, reference, required, data[1]["parquet_sha256"]
            )
        aligned = sample_searches(align(frames), cap, cfg["seed"])
        for name, spec in specs.items():
            absent = set(spec["order"]) - set(frames)
            if absent:
                missing[name] = "missing components " + ", ".join(sorted(absent))
            else:
                aligned = aligned.with_columns(pl.Series(name, blend(aligned, spec)))
        unavailable.extend(
            {"fold": fold, "name": name, "reason": reason}
            for name, reason in sorted(missing.items())
        )
        query_scores = {
            name: per_search(aligned.select(*KEY, "target", pl.col(name).alias("score")))
            for name in MODELS
            if name in aligned
        }
        raw = (
            day_scan.select(
                "search_id",
                "item_id",
                "category",
                "user_known",
                "user_history_present",
                "user_logcat_hours_since_view",
            )
            .join(aligned.select("search_id").unique().lazy(), on="search_id", how="semi")
            .collect()
        )
        earlier = (
            scan.filter(pl.col("day") < day).select("item_id").unique().collect(engine="streaming")
        )
        overall, segments = segment_scores(query_scores, segment_metadata(raw, earlier), fold, day)
        scores.extend(overall)
        slices.extend(segments)
    return {
        "ranking": scores,
        "rank_segments": slices,
        "rank_temporal": temporal_contributions(slices),
        "ranking_unavailable": unavailable,
        "control_provenance": provenance,
    }
