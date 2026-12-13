"""Audit paired cohorts, report ablations and evaluate fixed RRF fusions."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from ltr.runtime import configure_values


def historical(phase, model, fold):
    from ltr.ens03.sources import REQUESTS, by_trial, check_study
    from ltr.optuna_protocol import MODELS

    from .run import OUT

    bank = Path("artifacts/gpu-opt-01").resolve()
    name = MODELS[model][0]
    number, params = REQUESTS[name]
    parent = None
    for stage in ("screening", "promotion", "confirm"):
        report = read(bank / "exp-gpu-01" / stage / model / "results.json")
        if parent:
            candidates = [
                r
                for r in report["trials"]
                if r.get("request", {}).get("source_study") == parent
                and r.get("request", {}).get("source_trial") == number
                and r["status"] == "COMPLETE"
            ]
            if len(candidates) != 1:
                raise ValueError("Ambiguous historical lineage")
            number = candidates[0]["trial"]
        trial = by_trial(report, number)
        check_study(bank / "studies.sqlite3", report["study"], trial)
        if trial["effective_parameters"] != params:
            raise ValueError("Historical optimized parameters differ")
        if stage == phase:
            return trial["folds"][fold]
        parent = report["study"]
    if phase != "control" or not (OUT / "control-plan.json").is_file():
        raise ValueError("Control plan is required")
    ctl = bank / "exp-gpu-01" / "control" / model
    record = read(ctl / f"trial-{number}.json")
    if (
        record["status"] != "FINISHED"
        or record["parameters"] != params
        or read(ctl / "control-plan.json")["study"] != parent
    ):
        raise ValueError("Historical control mismatch")
    return record["folds"][fold]


def read(path):
    return json.loads(path.read_bytes())


def directory(record):
    return Path("artifacts/experiments") / record["runner_experiment"] / record["runner_key"]


def audit(record, base, fold, phase):
    from ltr.catboost_device import matching_parameters
    from ltr.ens03.sources import DEVICE, mlflow_record
    from ltr.experiment import fingerprint
    from ltr.experiment_config import FOLDS
    from ltr.optuna_protocol import FRACTIONS
    from ltr.runtime import digest

    paths = [directory(x) for x in (record, base)]
    run, baseline = [read(p / "result.json") for p in paths]
    window = FOLDS.get(fold, {"train_days": [0, 1, 2], "validation_day": 4})
    for r, rec, path in zip([run, baseline], [record, base], paths, strict=True):
        job = read(path / "job.json")
        actual = r["effective_model_parameters"]
        ok = (
            r["status"] == "FINISHED"
            and r["run_id"] == rec["run_id"]
            and job["runtime"]["screen"]["folds"][fold] == window
            and "smoke" not in job["runtime"]
            and r["fraction"] == FRACTIONS[phase]
            and r["fold"] == fold
            and job["config"]["seed"] == 42
            and r["identity"]["config_sha256"] == fingerprint(job["config"])
            and matching_parameters(actual, baseline["parameters"] | DEVICE)
            and r["identity"]["data_sha256"] == baseline["identity"]["data_sha256"]
            and r["identity"]["raw_sha256"] == baseline["identity"]["raw_sha256"]
            and all(
                digest(path / f"{kind}.parquet") == sha
                for kind, sha in rec.get("artifact_sha256", {}).items()
            )
            and r["train_searches_sha256"] == base["train_sha256"]
            and r["cohort_sha256"] == base["cohort_sha256"]
        )
        if not ok or read(mlflow_record(Path.cwd(), rec["run_id"]) / "result.json") != r:
            raise ValueError("Incompatible run, cohort or MLflow record")
    if run["feature_columns"][: len(baseline["feature_columns"])] != baseline["feature_columns"]:
        raise ValueError("Baseline feature order has changed")
    return run


@lru_cache(maxsize=3)
def cohort(fold, fraction):
    import polars as pl

    from ltr.data import KEY
    from ltr.experiment_config import FOLDS
    from ltr.screen import ordered_ids, select_ids

    window = FOLDS.get(fold, {"train_days": [0, 1, 2], "validation_day": 4})
    q = pl.scan_parquet("data/processed/train.parquet")
    t = q.filter(pl.col("day").is_in(window["train_days"])).select(*KEY).collect()
    ids = ordered_ids(t, 42, "volume")
    t = select_ids(t, ids[: int(len(ids) * fraction)])
    known = t.select("item_id").unique().with_columns(pl.lit(True).alias("known"))
    v = (
        q.filter(pl.col("day") == window["validation_day"])
        .select(*KEY, "target", "query")
        .sort(KEY)
        .collect()
    )
    return v.join(
        known, on="item_id", how="left", validate="m:1", maintain_order="left"
    ).with_columns(pl.col("known").fill_null(False), pl.col("query").fill_null(""))


def segment_metrics(frame, source):
    import polars as pl

    from ltr.screen import SearchMetric

    q = pl.col("query")
    flags = source.group_by("search_id", maintain_order=True).agg(
        q.str.contains(r"\d").any().alias("numeric"),
        q.str.contains(r"(?i)(?:[a-zа-я]+[- .]?\d+|\d+[- .]?[a-zа-я]+)")
        .any()
        .alias("product_model"),
        q.str.count_matches(r"\S+").max().alias("tokens"),
    )
    groups = (
        SearchMetric(frame)
        .groups(frame["score"].to_numpy())
        .join(flags, on="search_id", validate="1:1")
    )
    out = {}
    for name, e in (
        ("digits", pl.col("numeric")),
        ("product_model", pl.col("product_model")),
        ("short_1_2", pl.col("tokens").is_between(1, 2)),
        ("long_3plus", pl.col("tokens") >= 3),
    ):
        part = groups.filter(e)
        out[name] = {"ndcg": part["ndcg"].mean(), "searches": len(part)}
    for flag in (True, False):
        masked = frame.with_columns(
            pl.when(source["known"] == flag).then(pl.col("target")).otherwise(0).alias("target")
        )
        g = SearchMetric(masked).groups(masked["score"].to_numpy())
        out["known_item_gain" if flag else "cold_item_gain"] = {
            "ndcg": g["ndcg"].mean(),
            "searches": len(g),
        }
    return out


def evaluate(phase):
    import numpy as np
    import polars as pl

    from ltr.ensemble import align, blend
    from ltr.ensemble_diversity import diversity
    from ltr.experiment_worker import write_json
    from ltr.metrics import summarize
    from ltr.optuna_protocol import FRACTIONS
    from ltr.runtime import digest
    from ltr.screen import SearchMetric
    from ltr.screen_report import paired

    from .run import OUT, STUDY

    root = OUT / phase
    out = OUT / "reports"
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    rows = []
    resources = []
    segments = []
    diagnostics = []
    correlations = []
    definitions = {}
    all_specs = {}
    ablations = []
    for fold in ["control"] if phase == "control" else ["A", "B"]:
        paths = sorted(root.glob(f"*/*/{fold}.json"))
        if not paths:
            continue
        truth = cohort(fold, FRACTIONS[phase])
        models = ["cat_multi", "cat_yeti"]
        refs = {m: historical(phase, m, fold) for m in models}
        entries = {m: (rec, m) for m, rec in refs.items()}
        for p in paths:
            m = p.parent.name
            record = read(p)
            if record["status"] == "FINISHED":
                entries[p.parent.parent.name + "_" + m] = (record, m)
        frames = {}
        for name, (rec, m) in entries.items():
            run = audit(rec, refs[m], fold, phase)
            path = directory(rec)
            pred = pl.read_parquet(
                path / "predictions.parquet", columns=["search_id", "item_id", "target", "score"]
            ).sort(["search_id", "item_id"])
            if not pred.select("search_id", "item_id", "target").equals(
                truth.select("search_id", "item_id", "target")
            ):
                raise ValueError("Predictions differ from validation candidates or labels")
            groups = SearchMetric(pred).groups(pred["score"].to_numpy())
            saved = pl.read_parquet(path / "groups.parquet")
            if not groups.select("search_id", "contact").equals(
                saved.select("search_id", "contact")
            ) or not np.allclose(groups["ndcg"], saved["ndcg"], atol=1e-14, rtol=0):
                raise ValueError("Per-search results cannot be reproduced")
            frames[name] = pred
            records[fold, name] = groups
            resources.append(
                {
                    "model": name,
                    "fold": fold,
                    "run_id": rec["run_id"],
                    "reused": name in models,
                    "identity": run["identity"],
                    "worker_sources_sha256": run.get("worker_sources_sha256"),
                    "status": run["status"],
                    "parameters": run["parameters"],
                    "columns": run["feature_columns"],
                    "fit_seconds": rec["fit_seconds"],
                    "prepare_seconds": run["metrics"]["prepare_seconds"],
                    "feature_seconds": run["metrics"].get("feature_seconds"),
                    "effective_model_parameters": run["effective_model_parameters"],
                    "train_rows": run["params"]["train_rows"],
                    "train_searches": run["params"]["train_searches"],
                    "validation_rows": run["params"]["valid_rows"],
                    "gpu_samples": rec["gpu_telemetry"]["samples"],
                    "gpu_utilization_mean": rec["gpu_telemetry"]["mean_utilization_percent"],
                    "wall_seconds": rec["worker_wall_seconds"],
                    "peak_bytes": rec["peak_bytes"],
                    "peak_vram_mib": rec["gpu_telemetry"]["peak_vram_mib"],
                    "prediction_sha256": digest(path / "predictions.parquet"),
                    "train_searches_sha256": rec["train_sha256"],
                    "eligible_searches_sha256": rec["cohort_sha256"],
                }
            )
            for ev in run.get("feature_cache", []):
                if "history" in ev:
                    diagnostics.append({"model": name, "fold": fold, **ev})
            segments.append({"name": name, "fold": fold, "segments": segment_metrics(pred, truth)})
            definitions[name] = m
        aligned = align(frames)
        baseline = {
            "order": models,
            "method": {"name": "rrf", "parameter": 10},
            "weights": [0.5, 0.5],
            "numerical_layout": {"slots": [0, 2], "size": 9},
        }
        specs = {"best-best": baseline}
        if phase == "control":
            specs.update(read(OUT / "control-plan.json")["ensembles"])
        else:
            for name, (_, m) in entries.items():
                if name in models:
                    continue
                specs["replace_" + name] = baseline | {
                    "order": [name if x == m else x for x in models]
                }
                for w in STUDY["ensemble_new_weights"]:
                    specs[f"add{w}_{name}"] = {
                        "order": [*models, name],
                        "method": baseline["method"],
                        "weights": [(1 - w) / 2, (1 - w) / 2, w],
                    }
            for block in STUDY["blocks"]:
                pair = [block + "_" + m for m in models]
                if all(n in entries for n in pair):
                    specs["both_" + block] = baseline | {"order": pair}
        all_specs.update(specs)
        for name, spec in specs.items():
            score = blend(aligned, spec)
            records[fold, name] = SearchMetric(aligned).groups(score)
            if phase == "control":
                pred = aligned.select("search_id", "item_id", "target").with_columns(
                    pl.Series("score", score)
                )
                segments.append(
                    {"name": name, "fold": fold, "segments": segment_metrics(pred, truth)}
                )
            if name == "best-best":
                aligned = aligned.with_columns(pl.Series("best-best", score))
            else:
                df = aligned.with_columns(pl.Series(name, score))
                vals, _ = diversity(df, ["best-best", name])
                correlations.append({"scope": fold, **vals[0]})
            definitions[name] = "best-best"
        for name in sorted(set(entries) - set(models)):
            vals, _ = diversity(aligned, [definitions[name], name])
            correlations.append({"scope": fold, **vals[0]})
    if not records:
        raise ValueError(f"No {phase} receipts to analyze")
    for name, ref in definitions.items():
        for scope, folds in (
            ("A", ["A"]),
            ("B", ["B"]),
            ("A+B", ["A", "B"]),
            ("control", ["control"]),
        ):
            if not all((f, name) in records for f in folds):
                continue
            g = [records[f, name] for f in folds]
            all_groups = pl.concat(g)
            rows.append(
                {
                    "name": name,
                    "scope": scope,
                    **summarize(all_groups),
                    "searches": len(all_groups),
                    "reference": ref,
                    **paired(g, [records[f, ref] for f in folds], 42, STUDY["bootstrap_draws"]),
                }
            )
    if phase in ("confirm", "control"):
        scope = "control" if phase == "control" else "A+B"
        reference = read(Path("artifacts/ens-03/results.json"))
        expected = next(
            r["ndcg"]
            for r in reference["ranking"]
            if r["ensemble"] == "gpu-best-best" and r["scope"] == scope
        )
        actual = next(r["ndcg"] for r in rows if r["name"] == "best-best" and r["scope"] == scope)
        if abs(actual - expected) > 1e-12:
            raise ValueError("Historical GPU Best-Best was not reproduced")
    for name in definitions:
        for encoder in ("small", "base"):
            if not name.startswith(encoder + "-lexical_cat_"):
                continue
            model = name.split("_", 1)[1]
            for ref in (encoder + "_" + model, "lexical_" + model):
                for scope, folds in (
                    ("A", ["A"]),
                    ("B", ["B"]),
                    ("A+B", ["A", "B"]),
                    ("control", ["control"]),
                ):
                    if all((f, name) in records and (f, ref) in records for f in folds):
                        ablations.append(
                            {
                                "name": name,
                                "reference": ref,
                                "scope": scope,
                                **paired(
                                    [records[f, name] for f in folds],
                                    [records[f, ref] for f in folds],
                                    42,
                                    STUDY["bootstrap_draws"],
                                ),
                            }
                        )
    write_json(
        out / f"{phase}.json",
        {
            "ranking": rows,
            "ensemble_specs": all_specs,
            "conditional_ablations": ablations,
            "runs": resources,
            "segments": segments,
            "history": diagnostics,
            "diversity": correlations,
        },
    )
    pl.DataFrame(rows).write_csv(out / f"{phase}.csv")
    print(phase, len(resources), "component folds;", len(rows), "metric rows", flush=True)


if __name__ == "__main__":
    configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["screening", "promotion", "confirm", "control"])
    evaluate(parser.parse_args().phase)
