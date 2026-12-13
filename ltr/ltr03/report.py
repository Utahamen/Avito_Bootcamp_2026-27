"""Audit compatible forecasts and evaluate fixed RRF candidates."""

from pathlib import Path

import numpy as np
import polars as pl

from ltr.ensemble import KEY, align, blend
from ltr.ensemble_diversity import diversity
from ltr.experiment_worker import write_json
from ltr.features_study.analysis import audit, directory, historical
from ltr.ltr02 import protocol as old_protocol
from ltr.ltr02.report import (
    BASE,
    RAW,
    previous,
    run_records,
    score_spec,
    truths,
    verified_scores,
)
from ltr.metrics import per_search, summarize
from ltr.optuna_protocol import FRACTIONS
from ltr.release import prepared
from ltr.runtime import digest
from ltr.screen_report import paired

from .models import CANDIDATES
from .protocol import ROOT, frozen, job_specs, read, settings, verify

GPU = ("gpu-classifier", "gpu-yeti")
SEEDS = ("classifier-s123", "classifier-s2026")


def baseline_spec():
    return score_spec(BASE, [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]})


def specs_for(names, cfg):
    specs = {"both-base": baseline_spec()}
    for name in sorted(names & set(CANDIDATES)):
        specs[name] = score_spec([name], [1], RAW)
        for w in cfg["new_weights"]:
            specs[f"add-{int(w * 100)}-{name}"] = score_spec(
                [*BASE, name], [(1 - w) / 2, (1 - w) / 2, w]
            )
        for i, k in enumerate(BASE):
            leaves = list(BASE)
            leaves[i] = name
            family = k.split("-")[0]
            specs[f"replace-{family}-{name}"] = score_spec(
                leaves, [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]}
            )
    if set(GPU) <= names:
        specs["gpu-best-best"] = score_spec(
            GPU, [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]}
        )
        for i, k in enumerate(GPU):
            leaves = list(BASE)
            leaves[i] = k
            specs[f"swap-{k}"] = score_spec(
                leaves, [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]}
            )
    if set(SEEDS) <= names:
        classifier = [BASE[0], *SEEDS]
        specs["seed-classifier"] = score_spec(classifier, [1 / 3] * 3, RAW)
        specs["seed-classifier-plus-yeti"] = score_spec(
            [*classifier, BASE[1]],
            [1 / 6] * 3 + [0.5],
            families={"classifier": {"order": classifier, "method": RAW}},
        )
        if GPU[1] in names:
            specs["seed-classifier-plus-gpu-yeti"] = score_spec(
                [*classifier, GPU[1]],
                [1 / 6] * 3 + [0.5],
                families={"classifier": {"order": classifier, "method": RAW}},
            )
    return specs


def historical_sources(fold, stage):
    old, release = old_protocol.settings()
    for name in BASE:
        path, result = previous(name, fold, stage, old, release)
        yield name, path, result
    if stage not in ("confirm", "control"):
        return
    anchors = read(Path("artifacts/ens-03/results.json"))["sources"]["folds"][fold]
    for name, model in zip(GPU, ("cat_multi", "cat_yeti"), strict=True):
        record = historical(stage, model, fold)
        path = directory(record)
        result = audit(record, record, fold, stage)
        anchor = anchors[name]
        if (
            result["run_id"] != anchor["run_id"]
            or digest(path / "predictions.parquet") != anchor["prediction_sha256"]
            or digest(path / "result.json") != anchor["runner_result_sha256"]
        ):
            raise ValueError(f"{name}: incompatible EXP-ENS-03 baseline")
        yield name, path, result
    stage_name = "control" if fold == "control" else "seed"
    runs = run_records(stage_name, [fold])
    report_path = Path("artifacts/ltr-02/reports") / f"{stage_name}.json"
    if all((name, fold) in runs for name in SEEDS) and report_path.is_file():
        from ltr.ltr02.report import verify_new

        rows = read(report_path)["runs"]
        for name in SEEDS:
            path = runs[name, fold]
            result = read(path / "result.json")
            spec, _, device, seed, _ = old_protocol.definition(name, old, release)
            verify_new(path, result, spec, device)
            match = [r for r in rows if r["fold"] == fold and r["model"] == name]
            if (
                len(match) != 1
                or match[0]["run_id"] != result["run_id"]
                or result["model_seed"] != seed
                or match[0]["prediction_sha256"] != result["prediction_sha256"]
            ):
                raise ValueError("Unverified seed-ensemble component")
            yield name, path, result


def new_runs(stage, folds):
    paths = {}
    for name in CANDIDATES:
        for fold in folds:
            eligible = [
                p.parent
                for p in (ROOT / "runs" / stage / name / fold).glob("*/result.json")
                if read(p)["status"] == "FINISHED"
            ]
            if len(eligible) > 1:
                raise ValueError(f"Multiple finished versions of {name}/{fold}")
            if eligible:
                paths[name, fold] = eligible[0]
    return paths


def compare(phase):
    cfg, release = settings()
    data, sums = prepared(release, "train")
    hashes = (sums["parquet_sha256"], sums["raw_sha256"])
    stage = "confirm" if phase == "prior" else phase
    folds = ["control"] if stage == "control" else ["A", "B"]
    fraction = FRACTIONS[stage]
    paths = {} if phase == "prior" else new_runs(stage, folds)
    names = {n for n in CANDIDATES if all((n, f) in paths for f in folds)}
    if phase != "prior" and not names:
        raise ValueError("No complete new candidates for this stage")
    windows = {}
    resources = []
    for fold in folds:
        truth, train_sha = truths(data, fold, fraction)
        frames = {}
        sources = list(historical_sources(fold, stage))
        for name in sorted(names):
            path = paths[name, fold]
            result = read(path / "result.json")
            job = verify(path, result, result["identity"])
            variants = [] if stage in ("control", "screening") else [name]
            expected = next(
                (c, r, w)
                for c, r, w in job_specs(stage, variants, cfg, release)
                if w["fold"] == fold and w["model"] == name
            )
            if (
                (job["config"], job["runtime"], job["combination"]) != expected
                or stage == "control"
                and result["identity"]["control_plan_sha256"] != digest(ROOT / "control-plan.json")
            ):
                raise ValueError("New result differs from the requested protocol")
            sources.append((name, path, result))
        for name, path, result in sources:
            frames[name] = verified_scores(path, result, truth, train_sha, hashes)
            resources.append(
                {
                    "model": name,
                    "fold": fold,
                    "reused": name not in names,
                    "run_id": result["run_id"],
                    "metrics": result["metrics"],
                    "effective": result.get("effective", result.get("effective_model_parameters")),
                    "identity": result["identity"],
                    "prediction_sha256": digest(path / "predictions.parquet"),
                    "peak_vram_mib": result["gpu_telemetry"].get("peak_vram_mib"),
                }
            )
        windows[fold] = align(frames)
    if (
        len(folds) == 2
        and not windows["A"]
        .select("search_id")
        .join(windows["B"].select("search_id"), on="search_id", how="semi")
        .is_empty()
    ):
        raise ValueError("A and B contain overlapping queries")
    available = set.intersection(*(set(df.columns) for df in windows.values()))
    specs = specs_for(available, cfg)
    if phase == "control":
        plan = frozen()
        if not {n for s in plan["specs"].values() for n in s["order"]} <= available:
            raise ValueError("Control shortlist is incomplete")
        specs = {
            **{k: v for k, v in specs.items() if not set(v["order"]) & set(CANDIDATES)},
            **plan["specs"],
        }
    groups = {}
    scored = {}
    for fold, frame in windows.items():
        scores = frame.select(*KEY, "target").with_columns(
            pl.Series(n, blend(frame, s)) for n, s in specs.items()
        )
        scored[fold] = scores
        for name in specs:
            groups[fold, name] = per_search(
                scores.select(*KEY, "target", pl.col(name).alias("score"))
            )
    if stage in ("confirm", "control"):
        expected = 0.30231932151709917 if stage == "control" else 0.30139512161961685
        observed = pl.concat([groups[f, "both-base"] for f in folds])["ndcg"].mean()
        if not np.isclose(observed, expected, rtol=0, atol=1e-12):
            raise ValueError("Both E5-base NDCG differs from the archived result")
    rows = []
    correlations = []
    scopes = [(f, [f]) for f in folds] + ([("A+B", folds)] if len(folds) == 2 else [])
    for scope, fs in scopes:
        merged = pl.concat([scored[f] for f in fs]).sort(KEY)
        for name in specs:
            values = [groups[f, name] for f in fs]
            pooled = pl.concat(values)
            rows.append(
                {
                    "name": name,
                    "scope": scope,
                    **summarize(pooled),
                    "searches": len(pooled),
                    **paired(
                        values, [groups[f, "both-base"] for f in fs], 42, cfg["bootstrap_draws"]
                    ),
                }
            )
            if name != "both-base":
                correlations.extend(
                    {"scope": scope, **r} for r in diversity(merged, ["both-base", name])[0]
                )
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
    print(
        f"{phase}: {len(resources)} verified component/fold records and {len(rows)} aggregate rows"
    )
