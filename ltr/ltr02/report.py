"""Audit prediction lineage and compare fixed candidate and ensemble specifications."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from ltr.catboost_device import matching_parameters
from ltr.ens03.sources import mlflow_record
from ltr.ensemble import KEY, align, blend
from ltr.ensemble_diversity import diversity
from ltr.experiment import fingerprint
from ltr.experiment_config import FOLDS
from ltr.experiment_worker import write_json
from ltr.feature_pipeline import keys_digest
from ltr.features_study.analysis import audit, directory
from ltr.metrics import per_search, summarize
from ltr.optuna_protocol import FRACTIONS, fold_parameters
from ltr.runtime import digest
from ltr.screen import ordered_ids
from ltr.screen_report import paired

from .objectives import LOSSES
from .protocol import ROOT, WINDOW, control_plan, definition, read, settings

BASE = ("classifier-s42", "yeti-s42")
RRF = {"name": "rrf", "parameter": 10}
RAW = {"name": "raw", "parameter": None}
LOSSES_BY_MODEL = {"cat_multi": "MultiClass", "cat_yeti": "YetiRank"}


def verify_new(path, result, spec, device):
    job = read(path / "job.json")
    row = job["combination"]
    model_seed = row["model_seed"]
    loss = job["config"].get("ranking_loss")
    expected = (
        row["parameters"]
        | device
        | {
            "random_seed": model_seed,
            "loss_function": LOSSES[loss] if loss else LOSSES_BY_MODEL[spec["model"]],
        }
    )
    if not (
        result["status"] == "FINISHED"
        and result["identity"] == job["identity"]
        and result["identity"]["config_sha256"] == fingerprint(job["config"])
        and all(result[k] == v for k, v in row.items())
        and result["feature_columns"] == spec["columns"]
        and result["params"]["seed"] == 42
        and matching_parameters(result["effective_model_parameters"], expected)
        and digest(path / "predictions.parquet") == result["prediction_sha256"]
        and digest(path / "groups.parquet") == result["groups_sha256"]
        and read(mlflow_record(Path.cwd(), result["run_id"]) / "result.json") == result
    ):
        raise ValueError(f"Unverified worker {path}")


@lru_cache(maxsize=8)
def truths(data, fold, fraction):
    window = FOLDS.get(fold, WINDOW)
    source = pl.scan_parquet(data)
    valid = (
        source.filter(pl.col("day") == window["validation_day"])
        .select(*KEY, "target")
        .sort(KEY)
        .collect()
    )
    train = source.filter(pl.col("day").is_in(window["train_days"])).select("search_id").collect()
    ids = ordered_ids(train, 42, "volume")
    ids = ids[: int(len(ids) * fraction)]
    if not ids or not set(ids).isdisjoint(valid["search_id"]):
        raise ValueError("Invalid train/validation cohorts")
    return valid, keys_digest(pl.DataFrame({"search_id": ids}), ["search_id"])


def verified_scores(path, run, truth, train_sha, sums):
    if (run["identity"]["data_sha256"], run["identity"]["raw_sha256"]) != sums or run[
        "train_searches_sha256"
    ] != train_sha:
        raise ValueError("Data or train cohort mismatch")
    frame = pl.read_parquet(path / "predictions.parquet", columns=[*KEY, "target", "score"]).sort(
        KEY
    )
    if not frame.select(*KEY, "target").equals(truth):
        raise ValueError("Validation candidates or original labels changed")
    groups = per_search(frame)
    saved = pl.read_parquet(path / "groups.parquet")
    if (
        not groups.select("search_id", "contact").equals(saved.select("search_id", "contact"))
        or not np.allclose(groups["ndcg"], saved["ndcg"], rtol=0, atol=1e-14)
        or keys_digest(groups, ["search_id", "contact"]) != run["cohort_sha256"]
    ):
        raise ValueError("Per-search official metrics mismatch")
    return frame


def previous(name, fold, stage, cfg, release):
    spec, params, device, seed, _ = definition(name, cfg, release)
    record = read(Path(cfg["baseline_root"]) / stage / "base" / spec["model"] / f"{fold}.json")
    run = audit(record, record, fold, stage)
    path = directory(record)
    job = read(path / "job.json")
    loss = LOSSES_BY_MODEL[spec["model"]]
    report = read(Path(cfg["baseline_root"]) / "reports" / f"{stage}.json")
    anchors = [r for r in report["runs"] if r["run_id"] == record["run_id"] and r["fold"] == fold]
    if len(anchors) != 1 or anchors[0]["prediction_sha256"] != digest(path / "predictions.parquet"):
        raise ValueError("Archived predictions differ from the EXP-F4-F6-NLP report")
    if (
        run["feature_columns"] != spec["columns"]
        or job["config"]["features"] != spec["features"]
        or job["config"]["nlp"] != spec["nlp"]
        or run["params"]["seed"] != seed
        or job["config"].get("objective") is not None
        or not matching_parameters(
            run["effective_model_parameters"],
            fold_parameters(spec["model"], params)["B" if fold == "control" else fold]
            | device
            | {"loss_function": loss},
        )
        or (stage == "confirm" and record["run_id"] != spec["source"][fold])
    ):
        raise ValueError("Archived E5-base component differs from the frozen baseline")
    return path, run


def score_spec(order, weights, method=RRF, **more):
    return {"order": list(order), "weights": list(weights), "method": method, **more}


def candidate_specs(names, cfg):
    specs = {n: score_spec([n], [1], RAW) for n in names}
    specs["both-base"] = score_spec(BASE, [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]})
    families = {}
    for family, method in zip(("classifier", "yeti"), (RAW, RRF), strict=True):
        leaves = [f"{family}-s{s}" for s in [cfg["seed"], *cfg["model_seeds"]]]
        if set(leaves) <= names:
            families[family] = {"order": leaves, "method": method}
            specs[f"{family}-seeds"] = score_spec(leaves, [1 / len(leaves)] * len(leaves), method)
            other = BASE[1 if family == "classifier" else 0]
            specs[f"replace-{family}-seeds"] = score_spec(
                [*leaves, other],
                [0.5 / len(leaves)] * len(leaves) + [0.5],
                families={family: families[family]},
            )
    if len(families) == 2:
        order = [x for f in families.values() for x in f["order"]]
        weights = [0.5 / len(f["order"]) for f in families.values() for _ in f["order"]]
        specs["both-seeds"] = score_spec(order, weights, families=families)
    for name in sorted(names & set(cfg["objective_candidates"])):
        specs[f"replace-yeti-{name}"] = score_spec(
            [BASE[0], name], [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]}
        )
        for weight in cfg["new_family_weights"]:
            specs[f"add-{int(weight * 100)}-{name}"] = score_spec(
                [*BASE, name], [(1 - weight) / 2, (1 - weight) / 2, weight]
            )
    return specs


def run_records(phase, folds):
    stages = ["seed", "confirm"] if phase == "confirm" else [phase]
    source = {}
    for stage in stages:
        for folder in sorted((ROOT / "runs" / stage).glob("*")):
            for fold in folds:
                paths = [
                    p
                    for p in (folder / fold).glob("*/result.json")
                    if read(p)["status"] == "FINISHED"
                ]
                if len(paths) > 1:
                    raise ValueError(f"Multiple completed versions at {folder}/{fold}")
                if paths:
                    source[(folder.name, fold)] = paths[0].parent
    return source


def compare(phase, *, baseline_only=False):
    cfg, release = settings()
    from ltr.release import prepared

    data, sums = prepared(release, "train")
    hashes = (sums["parquet_sha256"], sums["raw_sha256"])
    baseline_stage = "confirm" if phase == "seed" else phase
    folds = ["control"] if phase == "control" else list(FOLDS)
    fraction = FRACTIONS[baseline_stage]
    new = {} if baseline_only else run_records(phase, folds)
    names = sorted({n for n, _ in new if all((n, f) in new for f in folds)})
    if not names and not baseline_only:
        raise ValueError("No complete new components for this stage")
    specs = candidate_specs(set(BASE) | set(names), cfg)
    if phase == "control":
        plan = control_plan()
        if not set(plan["new_components"]) <= set(names):
            raise ValueError("Frozen control plan is incomplete")
        specs = {**{n: specs[n] for n in (*BASE, "both-base")}, **plan["candidates"]}
    records = {}
    resources = []
    pairs = []
    scored = {}
    for fold in folds:
        truth, train_sha = truths(data, fold, fraction)
        frames = {}
        for name in (*BASE, *names):
            if name in BASE:
                path, run = previous(name, fold, baseline_stage, cfg, release)
            else:
                path = new[name, fold]
                run = read(path / "result.json")
                spec, params, device, seed, loss = definition(name, cfg, release)
                verify_new(path, run, spec, device)
                if phase == "control" and run["identity"].get("control_plan_sha256") != digest(
                    ROOT / "control-plan.json"
                ):
                    raise ValueError("Control run predates this shortlist")

                job = read(path / "job.json")
                window = FOLDS.get(fold, WINDOW)
                wanted = fold_parameters(spec["model"], params)["B" if fold == "control" else fold]
                if (
                    job["runtime"]["screen"]["folds"][fold] != window
                    or run["fraction"] != fraction
                    or run["model_seed"] != seed
                    or run["parameters"] != wanted
                    or job["config"].get("ranking_loss") != loss
                    or job["config"]["nlp"] != spec["nlp"]
                    or job["config"]["features"] != spec["features"]
                ):
                    raise ValueError("New component does not match stage protocol")
            frames[name] = verified_scores(path, run, truth, train_sha, hashes)
            resources.append(
                {
                    "model": name,
                    "fold": fold,
                    "run_id": run["run_id"],
                    "reused": name in BASE,
                    "identity": run["identity"],
                    "feature_columns": run["feature_columns"],
                    "metrics": run["metrics"],
                    "effective_model_parameters": run["effective_model_parameters"],
                    "seed": run["params"]["seed"],
                    "model_seed": run.get("model_seed", 42),
                    "train_cohort_sha256": train_sha,
                    "prediction_sha256": digest(path / "predictions.parquet"),
                    "peak_vram_mib": run["gpu_telemetry"]["peak_vram_mib"],
                }
            )
        aligned = align(frames)
        scores = aligned.select(*KEY, "target").with_columns(
            pl.Series(name, blend(aligned, spec)) for name, spec in specs.items()
        )
        scored[fold] = scores
        for n in specs:
            records[fold, n] = per_search(scores.select(*KEY, "target", pl.col(n).alias("score")))
    if baseline_stage == "confirm":
        point = pl.concat([records[f, "both-base"] for f in folds])["ndcg"].mean()
        if abs(point - 0.301395122) > 5e-9:
            raise ValueError(f"Archived confirm anchor differs: {point}")
    if phase == "control":
        point = records["control", "both-base"]["ndcg"].mean()
        if abs(point - 0.3023193215) > 5e-10:
            raise ValueError(f"Archived control anchor differs: {point}")
    scopes = [(f, [f]) for f in folds]
    if len(folds) == 2:
        scopes.append(("A+B", folds))
    rows = []
    for scope, fs in scopes:
        merged = pl.concat([scored[f] for f in fs]).sort(KEY)
        for name in sorted(specs):
            if name.startswith("classifier-") and name != "classifier-s42":
                ref = BASE[0]
            elif (
                name.startswith("yeti-")
                and name != "yeti-s42"
                or name in cfg["objective_candidates"]
            ):
                ref = BASE[1]
            else:
                ref = name if name in BASE else "both-base"
            groups = [records[f, name] for f in fs]
            pooled = pl.concat(groups)
            rows.append(
                {
                    "name": name,
                    "scope": scope,
                    **summarize(pooled),
                    "searches": len(pooled),
                    "reference": ref,
                    **paired(groups, [records[f, ref] for f in fs], 42, cfg["bootstrap_draws"]),
                }
            )
            if name != ref:
                pairs.extend({"scope": scope, **d} for d in diversity(merged, [ref, name])[0])
    if baseline_only:
        phase = "baseline-" + phase
    out = ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    artifact = {
        "phase": phase,
        "fraction": fraction,
        "ranking": rows,
        "runs": resources,
        "specs": specs,
        "diversity": pairs,
    }
    write_json(out / f"{phase}.json", artifact)
    pl.DataFrame(rows).write_csv(out / f"{phase}.csv")
    print(f"{phase}: {len(resources)} verified component folds, {len(rows)} metric rows")
