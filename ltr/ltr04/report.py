"""Prediction-only development comparisons and frozen control evaluation."""

from pathlib import Path

import numpy as np
import polars as pl

from ltr.ensemble import KEY, align, blend
from ltr.ensemble_diversity import diversity
from ltr.experiment_worker import write_json
from ltr.ltr02.report import BASE, truths, verified_scores
from ltr.ltr03 import protocol as archive
from ltr.ltr03.report import historical_sources, new_runs
from ltr.metrics import per_search, summarize
from ltr.optuna_protocol import FRACTIONS
from ltr.release import prepared
from ltr.runtime import digest
from ltr.screen_report import paired

from .fusion import ARCHIVED, CANDIDATES, TransformCache, grid
from .protocol import ROOT, control_plan, job_specs, read, settings, verify


def archived_runs(stage, fold):
    if stage not in ("confirm", "control"):
        return
    cfg, release = archive.settings()
    paths = new_runs(stage, [fold])
    report = read(Path("artifacts/ltr-03/reports") / f"{stage}.json")
    for name in ARCHIVED:
        path = paths.get((name, fold))
        if not path:
            continue
        result = read(path / "result.json")
        job = archive.verify(path, result, result["identity"])
        expected = next(
            (c, r, w)
            for c, r, w in archive.job_specs(
                stage, [] if stage == "control" else [name], cfg, release
            )
            if w["fold"] == fold and w["model"] == name
        )
        anchor = [s for s in report["runs"] if s["fold"] == fold and s["model"] == name]
        if (
            (job["config"], job["runtime"], job["combination"]) != expected
            or len(anchor) != 1
            or anchor[0]["run_id"] != result["run_id"]
            or anchor[0]["prediction_sha256"] != result["prediction_sha256"]
            or stage == "control"
            and result["identity"]["control_plan_sha256"]
            != digest(archive.ROOT / "control-plan.json")
        ):
            raise ValueError(f"{name}/{fold}: EXP-LTR-03 provenance mismatch")
        yield name, path, result


def new_records(phase, fold, cfg, release):
    chosen = sorted((ROOT / "runs" / phase).glob("*"))
    for folder in chosen:
        finished = [
            p for p in (folder / fold).glob("*/result.json") if read(p)["status"] == "FINISHED"
        ]
        if len(finished) > 1:
            raise ValueError(f"Multiple finished runs for {folder.name}/{fold}")
        if not finished:
            continue
        path = finished[0].parent
        result = read(finished[0])
        job = verify(path, result, result["identity"])
        names = [] if phase == "control" else [folder.name]
        expected = next(
            (c, r, w)
            for c, r, w in job_specs(phase, names, cfg, release)
            if w["fold"] == fold and w["candidate"] == folder.name
        )
        if (
            (job["config"], job["runtime"], job["combination"]) != expected
            or phase == "control"
            and result["identity"].get("control_plan_sha256") != digest(ROOT / "control-plan.json")
        ):
            raise ValueError("New result differs from the frozen protocol")
        yield folder.name, path, result


def compare(phase):
    plan = control_plan() if phase == "control" else None
    cfg, release = settings()
    data, sums = prepared(release, "train")
    hashes = (sums["parquet_sha256"], sums["raw_sha256"])
    stage = "confirm" if phase in ("prior", "ensemble") else phase
    folds = ["control"] if stage == "control" else ["A", "B"]
    fraction = FRACTIONS[stage]
    resources = []
    frames = {}
    sets = []
    for fold in folds:
        truth, train_sha = truths(data, fold, fraction)
        picks = [*historical_sources(fold, stage), *archived_runs(stage, fold)]
        if phase != "prior":
            picks.extend(new_records(stage, fold, cfg, release))
        columns = {}
        for name, path, result in picks:
            columns[name] = verified_scores(path, result, truth, train_sha, hashes)
            telemetry = result.get("gpu_telemetry", {})
            resources.append(
                {
                    "model": name,
                    "fold": fold,
                    "run_id": result["run_id"],
                    "metrics": result["metrics"],
                    "effective": result.get("effective", result.get("effective_model_parameters")),
                    "identity": result["identity"],
                    "prediction_sha256": digest(path / "predictions.parquet"),
                    "peak_vram_mib": telemetry.get("peak_vram_mib"),
                }
            )
        frames[fold] = align(columns)
        sets.append(set(columns))
    available = set.intersection(*sets)
    if (
        len(folds) == 2
        and not frames["A"]
        .select("search_id")
        .join(frames["B"].select("search_id"), on="search_id", how="semi")
        .is_empty()
    ):
        raise ValueError("Development queries overlap")
    if phase == "control":
        specs = {"both-base": grid(set(BASE), cfg)["both-base"], **plan["specs"]}
        if not {n for s in specs.values() for n in s["order"]} <= available:
            raise ValueError("Control is incomplete")
    else:
        specs = grid(available, cfg, with_new=phase != "prior")
        if phase not in ("prior", "ensemble") and not available.intersection(CANDIDATES):
            raise ValueError("No complete new candidates")
    grouped = {}
    scores = {}
    for fold, frame in frames.items():
        cache = TransformCache(frame)
        scored = frame.select(*KEY, "target").with_columns(
            pl.Series(name, blend(frame, spec, transforms=cache)) for name, spec in specs.items()
        )
        scores[fold] = scored
        for n in specs:
            grouped[fold, n] = per_search(scored.select(*KEY, "target", pl.col(n).alias("score")))
    if stage in ("confirm", "control"):
        expected = 0.30231932151709917 if stage == "control" else 0.30139512161961685
        observed = pl.concat([grouped[f, "both-base"] for f in folds])["ndcg"].mean()
        if not np.isclose(observed, expected, rtol=0, atol=1e-12):
            raise ValueError("Archived Both E5-base NDCG differs")
    scopes = [(f, [f]) for f in folds] + ([("A+B", folds)] if len(folds) == 2 else [])
    rows = []
    correlations = []
    for scope, fs in scopes:
        merged = pl.concat([scores[f] for f in fs]).sort(KEY)
        for name in specs:
            values = [grouped[f, name] for f in fs]
            pooled = pl.concat(values)
            row = {
                "name": name,
                "scope": scope,
                **summarize(pooled),
                "searches": len(pooled),
                **paired(values, [grouped[f, "both-base"] for f in fs], 42, cfg["bootstrap_draws"]),
            }
            if name != "both-base":
                d = diversity(merged, ["both-base", name])[0][0]
                correlations.append({"scope": scope, **d})
                row.update(jaccard_at_10=d["top10_jaccard"], spearman=d["spearman"])
            else:
                row.update(jaccard_at_10=1.0, spearman=1.0)
            rows.append(row)
    out = ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    artifact = {
        "phase": phase,
        "fraction": fraction,
        "specs": specs,
        "ranking": rows,
        "runs": resources,
        "diversity": correlations,
    }
    write_json(out / f"{phase}.json", artifact)
    pl.DataFrame(rows).write_csv(out / f"{phase}.csv")
    print(f"{phase}: {len(resources)} verified component/fold records and {len(specs)} ensembles")
