"""Experiment Runner commands for ensembles on saved validation predictions."""

import json
import re
import time
from pathlib import Path

import yaml

from .experiment_config import ID, UniqueLoader, keys, number, sequence
from .experiment_worker import write_json
from .runtime import configure_values


def config(path):
    from .ensemble import Method

    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    defaults = {
        "data": "data/processed/train.parquet",
        "strategy": "equal",
        "budget": 200,
        "max_active": None,
        "seed": 42,
        "alphas": [0.3, 1, 3],
        "threads": 4,
        "directions": ["A", "B", "AB"],
        "methods": [{"name": "rank"}],
        "baseline": None,
        "weights": None,
    }
    cfg = defaults | keys(raw, [*defaults, "id", "components"], "ensemble config")
    if not isinstance(cfg.get("id"), str) or not ID.fullmatch(cfg["id"]):
        raise ValueError("Invalid ensemble ID")
    components = cfg.get("components")
    if not isinstance(components, dict) or not components:
        raise ValueError("Specify a nonempty components mapping")
    for name, value in components.items():
        if (
            not isinstance(name, str)
            or not ID.fullmatch(name)
            or name in {"search_id", "item_id", "target", "score"}
        ):
            raise ValueError(f"Invalid component ID: {name}")
        spec = keys(value, ["score", "runs", "contact_gain"], name)
        mode = spec.get("score", "saved")
        if mode not in {"pctr", "saved", "contact"}:
            raise ValueError(f"{name}: unknown score definition")
        if mode == "pctr":
            if set(spec) != {"score"}:
                raise ValueError(f"{name}: pCTR reads directly from source keys")
        else:
            ids = keys(spec.get("runs"), ["A", "B"], f"{name} runs")
            if set(ids) != {"A", "B"} or not all(
                isinstance(v, str) and re.fullmatch(r"[a-f0-9]{32}", v) for v in ids.values()
            ):
                raise ValueError(f"{name}: specify exact run IDs for A and B")
        if mode == "contact":
            number(spec.get("contact_gain"), 0, 100, "contact_gain")
        elif "contact_gain" in spec:
            raise ValueError("contact_gain requires score: contact")
    cfg["max_active"] = len(components) if cfg["max_active"] is None else cfg["max_active"]
    number(cfg["max_active"], 1, len(components), "max_active", True)
    number(cfg["budget"], 1, 3000, "budget", True)
    number(cfg["seed"], 0, 2**31 - 1, "seed", True)
    number(cfg["threads"], 1, 6, "threads", True)
    if cfg["strategy"] not in {"equal", "pair", "extended"}:
        raise ValueError("strategy must be equal, pair or extended")
    for alpha in sequence(cfg["alphas"], "alphas"):
        number(alpha, 0, 100, "alpha", strict=True)
    sequence(cfg["directions"], "directions", ["A", "B", "AB"])
    cfg["baseline"] = next(iter(components)) if cfg["baseline"] is None else cfg["baseline"]
    if cfg["baseline"] not in components:
        raise ValueError("Unknown baseline component")
    cfg["methods"] = [
        Method(**keys(m, ["name", "parameter"], "method")).serial()
        for m in sequence(cfg["methods"], "methods")
    ]
    if cfg["weights"] is not None:
        from .ensemble import weights_array

        values = keys(cfg["weights"], components, "weights")
        if set(values) != set(components):
            raise ValueError("Specify weights for every component")
        w = weights_array([values[k] for k in components], len(components))
        if (w > 0).sum() > cfg["max_active"]:
            raise ValueError("Weights exceed max_active")
    return cfg


def register(commands):
    cli = commands.add_parser("ensemble", help="Saved-prediction ensembles")
    sub = cli.add_subparsers(dest="ensemble_command", required=True)
    for name in ("list", "diversity", "evaluate", "optimize"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", required=True, type=Path)
        if name != "list":
            cmd.add_argument("--out", type=Path)
    report = sub.add_parser("report")
    report.add_argument("--source", required=True, type=Path)
    report.add_argument("--out", required=True, type=Path)
    export = sub.add_parser("export")
    export.add_argument("--source", required=True, type=Path)
    export.add_argument("--choice", default="w_A")
    export.add_argument("--out", required=True, type=Path)
    export.add_argument(
        "--allow-over-limit",
        action="store_true",
        help="Confirm export when the number of active models exceeds max_active",
    )


def run(args):
    command = args.ensemble_command
    if command == "export":
        document = json.loads((args.source / "result.json").read_text(encoding="utf-8"))
        if args.choice not in document["choices"]:
            raise ValueError(f"Unknown choice: {args.choice}")
        from .ensemble import compact_spec

        spec = compact_spec(document["choices"][args.choice]["spec"])
        cap = document.get("config", {}).get("max_active")
        if cap is not None and len(spec["order"]) > cap:
            warning = f"Active models exceed max_active ({len(spec['order'])} > {cap})"
            if not args.allow_over_limit:
                raise ValueError(f"{warning}. Confirm with --allow-over-limit.")
            import sys

            print(f"Warning: {warning}", file=sys.stderr)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(spec, file, ensure_ascii=False, indent=2)
        print(args.out)
        return
    if command == "report":
        report(args.source, args.out)
        return

    # Apply the limit before importing numerical libraries.
    raw = yaml.load(args.config.read_text(encoding="utf-8"), Loader=UniqueLoader)
    _, peak = configure_values(
        {
            "threads": number(raw.get("threads", 4), 1, 6, "threads", True),
            "memory_bytes": 24_000_000_000,
        }
    )
    cfg = config(args.config)
    from .ensemble_io import Registry, load_pool

    registry = Registry()
    if command == "list":
        for rid, (row, _) in sorted(registry.index.items()):
            if row["fold"] in ("A", "B"):
                print(rid, row["fold"], row["model"], row["experiment"], row.get("features", "F0"))
        return
    started = time.perf_counter()
    frames, metadata = load_pool(cfg, registry)
    prep = time.perf_counter() - started
    out = args.out or Path("artifacts/ensembles") / f"{cfg['id']}-{command}"
    out.mkdir(parents=True, exist_ok=False)
    doc = {
        "config": cfg,
        "components": metadata,
        "choices": {},
        "timing": {"prepare_seconds": prep},
    }
    started = time.perf_counter()
    if command == "diversity":
        from .ensemble_diversity import diversity

        entries, fold_results = [], {}
        for fold, frame in frames.items():
            rows, stats = diversity(frame, list(cfg["components"]))
            entries.extend({"fold": fold, **r} for r in rows)
            fold_results[fold] = stats
        doc.update(diversity=entries, folds=fold_results)
        doc["oracle_pooled"] = sum(
            r["oracle_ndcg"] * r["positive_queries"] for r in fold_results.values()
        ) / sum(r["positive_queries"] for r in fold_results.values())
    else:
        evaluate(cfg, frames, metadata, doc, out, command == "optimize")
    doc["timing"].update(operation_seconds=time.perf_counter() - started, peak_bytes=peak())
    publish(cfg, doc, out, command)
    print(out)


def evaluate(cfg, frames, metadata, doc, out, optimize):
    import numpy as np
    import polars as pl

    from .ensemble import Method, ranks, transform
    from .ensemble_io import short_hash
    from .ensemble_search import Choice, search
    from .metrics import per_search, summarize
    from .screen import SearchMetric
    from .screen_report import paired

    names = list(cfg["components"])
    methods = [Method(**m) for m in cfg["methods"]]
    rank_cache = {f: ranks(df, names) for f, df in frames.items()}
    positive = {f: SearchMetric(df).eligible for f, df in frames.items()}
    keys_by_fold = {
        f: df.filter(pl.Series(positive[f])).select("search_id", "item_id", "target")
        for f, df in frames.items()
    }
    metrics = {f: SearchMetric(df) for f, df in keys_by_fold.items()}
    baseline = {}
    for f, df in frames.items():
        groups = per_search(
            df.select("search_id", "item_id", "target", pl.col(cfg["baseline"]).alias("score"))
        )
        baseline[f] = groups
    doc["baseline"] = cfg["baseline"]
    doc["baseline_ndcg"] = {f: summarize(g) for f, g in baseline.items()}
    results = {}
    observations = []
    fixed = cfg["weights"]
    strategy = cfg["strategy"] if optimize else "equal"
    search_started = time.perf_counter()
    transform_seconds = 0.0
    for index, method in enumerate(methods):
        tick = time.perf_counter()
        mats = {
            f: transform(df, names, method, rank_cache[f])[:, positive[f]]
            for f, df in frames.items()
        }
        transform_seconds += time.perf_counter() - tick
        for direction in cfg["directions"]:
            use = ("A", "B") if direction == "AB" else (direction,)

            def objective(w, use=use, matrices=mats):
                sum_ndcg = sum(metrics[f].values(w @ matrices[f]).sum() for f in use)
                return float(sum_ndcg / sum(len(metrics[f].ids) for f in use))

            if fixed is not None:
                w = np.asarray([fixed[n] for n in names])
                choice, count = Choice(objective(w), w), 1
            else:
                choice, count = search(
                    objective,
                    len(names),
                    strategy,
                    cfg["budget"],
                    cfg["max_active"],
                    cfg["seed"],
                    cfg["alphas"],
                )
            observations.append(
                {
                    "method": method.serial(),
                    "scope": direction,
                    "ndcg": choice.value,
                    "weights": choice.weights.tolist(),
                    "evaluations": count,
                }
            )
            key = choice.key()[:2] + (-index, choice.key()[2])
            if direction not in results or key > results[direction][0]:
                results[direction] = (key, method, choice.weights)
        if not optimize:
            w = (
                np.asarray([fixed[n] for n in names])
                if fixed
                else np.r_[
                    np.full(cfg["max_active"], 1 / cfg["max_active"]),
                    np.zeros(len(names) - cfg["max_active"]),
                ]
            )
            results[f"method_{index + 1:02d}"] = ((), method, w)
        del mats
    doc["timing"]["optimization_seconds"] = time.perf_counter() - search_started - transform_seconds
    doc["timing"]["transform_seconds"] = transform_seconds
    selection = {
        f"w_{k}" if k in {"A", "B", "AB"} else k: (method, w)
        for k, (_, method, w) in results.items()
    }
    if "w_A" in selection and "w_B" in selection:
        method, w = selection["w_A"]
        selection["w_mean"] = (method, (w + selection["w_B"][1]) / 2)
    doc["search"] = observations
    doc["evaluations"] = sum(o["evaluations"] for o in observations)

    for label, (method, weights) in selection.items():
        by_fold = {}
        for f, df in frames.items():
            matrix = transform(df, names, method, rank_cache[f])
            score = weights @ matrix
            fast = SearchMetric(df).groups(score)
            official = per_search(
                df.select("search_id", "item_id", "target").with_columns(pl.Series("score", score))
            )
            if not fast["search_id"].equals(official["search_id"]) or not np.allclose(
                fast["ndcg"].to_numpy(), official["ndcg"].to_numpy(), rtol=0, atol=1e-12
            ):
                raise ValueError("Fast scoring does not match official NDCG")
            by_fold[f] = official
            official.write_parquet(out / f"{label}-{f}-groups.parquet")
        spec = {
            "order": names,
            "weights": weights.tolist(),
            "method": method.serial(),
            "components": metadata,
        }
        doc["choices"][label] = {
            "spec": spec,
            "active_models": int(np.count_nonzero(weights)),
            "within_active_limit": int(np.count_nonzero(weights)) <= cfg["max_active"],
            "inference_scope": {
                "w_A": "A→B",
                "w_B": "B→A",
                "w_AB": "A+B",
                "w_mean": "A+B, mean weights with method selected on A",
            }.get(label, "fixed"),
            "folds": {
                f: {
                    **summarize(g),
                    "positive_searches": len(g),
                    "contact_searches": int(g["contact"].sum()),
                    "vs_baseline": paired([g], [baseline[f]], 42, 3000),
                }
                for f, g in by_fold.items()
            },
            "pooled": summarize(pl.concat(list(by_fold.values()))),
            "vs_baseline": paired(list(by_fold.values()), list(baseline.values()), 42, 3000),
            "id": short_hash(spec)[:12],
        }


def publish(cfg, doc, out, command):
    from shutil import copyfile

    import mlflow

    from .ensemble_io import short_hash
    from .experiment import ROOT

    with mlflow.start_run(run_name=f"{cfg['id']}/{command}") as run:
        mlflow.log_params(
            {
                "strategy": cfg["strategy"],
                "method_count": len(cfg["methods"]),
                "components": len(cfg["components"]),
                "budget": cfg["budget"],
            }
        )
        doc["run_id"] = run.info.run_id
        for k, v in doc["timing"].items():
            mlflow.log_metric(k, v)
        mlflow.log_metric("evaluations", doc.get("evaluations", 0))
        for i, (label, choice) in enumerate(doc["choices"].items(), 1):
            mlflow.log_metric(f"{label}_ndcg", choice["pooled"]["ndcg"])
            for fold, stats in choice["folds"].items():
                mlflow.log_metric(f"{label}_{fold}_ndcg", stats["ndcg"])
                dst = ROOT / cfg["id"] / short_hash([run.info.run_id, label, fold])
                dst.mkdir(parents=True, exist_ok=False)
                groups = out / f"{label}-{fold}-groups.parquet"
                copyfile(groups, dst / "groups.parquet")
                with mlflow.start_run(run_name=f"{label}/{fold}", nested=True) as child:
                    mlflow.log_param("fold", fold)
                    mlflow.log_param("method", choice["spec"]["method"]["name"])
                    mlflow.log_metric("ndcg", stats["ndcg"])
                    mlflow.log_dict(choice["spec"], "spec.json")
                    mlflow.log_artifact(str(groups))
                stats["run_id"] = child.info.run_id
                write_json(
                    dst / "result.json",
                    {
                        "experiment": cfg["id"],
                        "model": f"ensemble-{label}",
                        "fold": fold,
                        "fraction": 1.0,
                        "variant": i,
                        "status": "FINISHED",
                        "run_id": child.info.run_id,
                        "features": "ensemble",
                        "identity": {
                            "config_sha256": short_hash(cfg),
                            "code_sha256": short_hash(choice["spec"]),
                            "ensemble_result": run.info.run_id,
                        },
                        "metrics": {
                            k: v for k, v in stats.items() if k not in {"vs_baseline", "run_id"}
                        }
                        | {"delta_baseline": stats["vs_baseline"]["delta"]},
                    },
                )
        write_json(out / "result.json", doc)
        mlflow.log_dict(doc, "ensemble.json")
        for path in out.glob("*-groups.parquet"):
            mlflow.log_artifact(str(path), "groups")


def report(source, out):
    import csv

    doc = json.loads((source / "result.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "result.json", doc)
    tables = {}
    if "diversity" in doc:
        tables["diversity"] = doc["diversity"]
        names = list(doc["components"])
        for fold in ("A", "B"):
            subset = [r for r in doc["diversity"] if r["fold"] == fold]
            for metric in (
                "spearman",
                "spearman_positive",
                "top10_jaccard",
                "ndcg_correlation",
                "win",
                "loss",
                "tie",
            ):
                vals = {(r["first"], r["second"]): r[metric] for r in subset}
                vals.update(
                    {
                        (r["second"], r["first"]): r[
                            {"win": "loss", "loss": "win"}.get(metric, metric)
                        ]
                        for r in subset
                    }
                )
                tables[f"{metric}-{fold}"] = [
                    {"component": a, **{b: vals.get((a, b)) for b in names}} for a in names
                ]
    if doc["choices"]:
        tables["ranking"] = [
            {
                "choice": label,
                "scope": c["inference_scope"],
                "A": c["folds"]["A"]["ndcg"],
                "B": c["folds"]["B"]["ndcg"],
                "A+B": c["pooled"]["ndcg"],
                **c["vs_baseline"],
            }
            for label, c in doc["choices"].items()
        ]
        tables["search"] = doc["search"]
    for name, rows in tables.items():
        if rows:
            with (out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as file:
                exporter = csv.DictWriter(file, fieldnames=list(rows[0]))
                exporter.writeheader()
                exporter.writerows(rows)
    print(out)
