"""Reproduce the fixed CPU/GPU ensemble comparison from saved predictions."""

import argparse
from contextlib import chdir
from pathlib import Path

from ..runtime import configure_values


def analyze(cpu, gpu, historical, verified, out, peak):
    import math

    import polars as pl
    import yaml

    from ..data import KEY
    from ..ensemble import align, blend
    from ..ensemble_diversity import diversity
    from ..experiment import csv_file, fingerprint
    from ..experiment_config import FOLDS
    from ..experiment_worker import write_json
    from ..metrics import per_search, summarize
    from ..release import prepared
    from ..release_config import WINDOWS, load_release
    from ..runtime import digest
    from ..screen_report import paired
    from .sources import (
        REQUESTS,
        check,
        cpu_control,
        find_cpu_runner,
        gpu_lineage,
        read,
        train_info,
        verify_runner,
    )

    release_path = Path("configs/release/release-01.yaml")
    release = load_release(release_path)
    data = prepared(release, "train")
    with chdir(cpu):
        _, cpu_hash = prepared(release, "train")
    check(
        data[1] == cpu_hash and digest(release_path) == digest(cpu / release_path),
        "shared data and release",
    )
    ref = {"data_sha256": data[1]["parquet_sha256"], "raw_sha256": data[1]["raw_sha256"]}
    cpu_ensemble_path = cpu / "artifacts/ensembles/ens-pairs-optimize/result.json"
    gpu_ensemble_path = gpu / "artifacts/gpu-opt-01-rrf-best-best/result.json"
    cpu_anchors, gpu_anchors = [
        read(p)["components"] for p in (cpu_ensemble_path, gpu_ensemble_path)
    ]
    hist = release["candidates"]["pairs-ab"]
    check(
        hist["order"] == list(REQUESTS)
        and hist["weights"] == [0.5, 0.5]
        and hist["method"] == {"name": "rrf", "parameter": 10},
        "historical RRF",
    )
    candidates = {
        "cpu-pairs": ["cpu-classifier", "cpu-yeti"],
        "gpu-best-best": ["gpu-classifier", "gpu-yeti"],
        "cpu-classifier-gpu-yeti": ["cpu-classifier", "gpu-yeti"],
        "gpu-classifier-cpu-yeti": ["gpu-classifier", "cpu-yeti"],
    }
    source_metadata = {
        "trial_lineage": {},
        "folds": {},
        "published_ensemble_sha256": {
            "cpu": digest(cpu_ensemble_path),
            "gpu": digest(gpu_ensemble_path),
        },
    }
    gpu_runs = {}
    for name in REQUESTS:
        lineage, records, code = gpu_lineage(
            gpu,
            name,
            release["components"][name],
            ref["data_sha256"],
            ref["raw_sha256"],
            digest(release_path),
            FOLDS,
        )
        source_metadata["trial_lineage"][name] = lineage
        gpu_runs[name] = records, code
    train, valid, _ = WINDOWS["control"]
    windows = FOLDS | {"control": {"train_days": train, "validation_day": valid[0]}}
    groups, diversity_rows, fold_frames = {}, [], {}
    for fold, window in windows.items():
        truth = (
            pl.scan_parquet(data[0])
            .filter(pl.col("day") == window["validation_day"])
            .select(*KEY, "target")
            .sort(KEY)
            .collect()
        )
        training = train_info(data[0], window["train_days"])
        if fold == "control":
            cpu_scores, cpu_sources = cpu_control(
                cpu, historical, verified, release, release_path, data, truth
            )
        frames = {"truth": truth.with_columns(pl.lit(0.0).alias("score"))}
        metadata = {}
        for name in REQUESTS:
            short = name.removeprefix("cat-")
            spec = release["components"][name]
            if fold == "control":
                pred, meta = cpu_scores[name], cpu_sources[name]
            else:
                anchor = cpu_anchors[name]["runs"][fold]
                check(anchor["run_id"] == spec["source"][fold], f"{name}/{fold} frozen CPU source")
                pred, meta = verify_runner(
                    cpu,
                    find_cpu_runner(cpu, anchor["run_id"]),
                    anchor,
                    spec,
                    window,
                    fold,
                    truth,
                    training,
                    ref,
                    anchor=anchor,
                )
            frames[f"cpu-{short}"], metadata[f"cpu-{short}"] = pred, meta
            records, code = gpu_runs[name]
            source = records[fold]
            directory = (
                gpu / "artifacts/experiments" / source["runner_experiment"] / source["runner_key"]
            )
            anchor = None if fold == "control" else gpu_anchors[name]["runs"][fold]
            pred, meta = verify_runner(
                gpu,
                directory,
                source,
                spec,
                window,
                fold,
                truth,
                training,
                ref,
                anchor=anchor,
                gpu_params=REQUESTS[name][1],
                code=code,
            )
            frames[f"gpu-{short}"], metadata[f"gpu-{short}"] = pred, meta
        aligned = align(frames).drop("truth")
        grouped = {}
        for name, order in candidates.items():
            score = blend(aligned, hist | {"order": order})
            grouped[name] = per_search(
                aligned.select(*KEY, "target").with_columns(pl.Series("score", score))
            )
            aligned = aligned.with_columns(pl.Series(name, score))
        # Names of ensemble scores and components are distinct.
        components = [name for name in frames if name != "truth"]
        groups[fold] = grouped
        fold_frames[fold] = aligned
        source_metadata["folds"][fold] = metadata
        print(
            f"{fold}: {len(truth)} checked rows, {len(grouped['cpu-pairs'])} eligible", flush=True
        )

    def diversity_scope(scope, aligned, names):
        for kind, cols in (("components", components), ("ensembles", names)):
            pairs, _ = diversity(aligned, cols)
            diversity_rows.extend({"scope": scope, "kind": kind, **pair} for pair in pairs)

    for scope, aligned in fold_frames.items():
        diversity_scope(scope, aligned, list(candidates))
    check(
        fold_frames["A"]
        .select("search_id")
        .join(fold_frames["B"].select("search_id"), on="search_id", how="semi")
        .is_empty(),
        "disjoint A/B searches",
    )
    pooled = pl.concat([fold_frames["A"], fold_frames["B"]]).sort(KEY)
    diversity_scope("A+B", pooled, list(candidates))
    ranking = []
    draws = 3000
    for name in candidates:
        for scope, folds in (
            ("A", ["A"]),
            ("B", ["B"]),
            ("A+B", ["A", "B"]),
            ("control", ["control"]),
        ):
            series = [groups[f][name] for f in folds]
            baseline = [groups[f]["cpu-pairs"] for f in folds]
            entries = pl.concat(series)
            ranking.append(
                {
                    "ensemble": name,
                    "scope": scope,
                    "searches": len(entries),
                    "contact_searches": int(entries["contact"].sum()),
                    **summarize(entries),
                    **paired(series, baseline, 42, draws),
                }
            )
    for name, scope, expected in (
        ("cpu-pairs", "A+B", 0.30007573629154655),
        ("cpu-pairs", "control", 0.2993351227838495),
        ("gpu-best-best", "A+B", 0.30054635769156407),
    ):
        actual = next(r["ndcg"] for r in ranking if r["ensemble"] == name and r["scope"] == scope)
        check(
            math.isclose(actual, expected, rel_tol=0, abs_tol=1e-14),
            f"published {name}/{scope}: {actual:.17g}",
        )
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "experiment": "EXP-ENS-03",
        "data": ref,
        "bootstrap_draws": draws,
        "seed": 42,
        "specification": {
            "method": hist["method"],
            "weights": hist["weights"],
            "numerical_layout": hist["numerical_layout"],
            "candidates": candidates,
        },
        "ranking": ranking,
        "diversity": diversity_rows,
        "sources": source_metadata,
        "peak_bytes": peak(),
    }
    write_json(out / "results.json", report)
    csv_file(out / "ranking.csv", ranking)
    csv_file(out / "diversity.csv", diversity_rows)
    for name in ("gpu-best-best", "cpu-classifier-gpu-yeti"):
        order = ["cat-classifier", "yeti"]
        params = {}
        parts = {}
        for part, alias in zip(order, candidates[name], strict=True):
            component = release["components"][part].copy()
            if alias.startswith("gpu"):
                component["source"] = {f: gpu_runs[part][0][f]["run_id"] for f in FOLDS}
                final = gpu_runs[part][0]["control"]["parameters"] | {
                    "task_type": "GPU",
                    "devices": "0",
                    "gpu_ram_part": 0.7,
                }
            else:
                final = release["final_fit"]["parameters"][part]
            parts[part], params[part] = component, final
        result = {
            k: v for k, v in release.items() if k not in {"components", "candidates", "final_fit"}
        }
        result.update(
            components=parts,
            candidates={
                name: {k: hist[k] for k in ("order", "weights", "method", "numerical_layout")}
                | {
                    "source": {
                        "experiment": "EXP-ENS-03",
                        "report_sha256": digest(out / "results.json"),
                    }
                }
            },
            final_fit={
                "policy": "Frozen screening lineage. Final training on days 0–4.",
                "parameters": params,
            },
        )
        target = out / f"{name}.yaml"
        target.write_text(
            yaml.safe_dump(result, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        check(fingerprint(load_release(target)) == fingerprint(result), f"generated YAML {name}")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-root", type=Path, required=True)
    parser.add_argument("--historical", type=Path, default=Path("D:/ltr-release-01"))
    parser.add_argument("--verified", type=Path, default=Path("D:/ltr-release-02-verified"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, peak = configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
    if args.out.exists():
        parser.error("Choose a new output directory")
    analyze(
        args.cpu_root.resolve(),
        Path.cwd(),
        args.historical.resolve(),
        args.verified.resolve(),
        args.out.resolve(),
        peak,
    )


if __name__ == "__main__":
    main()
