"""Local command-line interface for repeatable F0 experiments."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from .experiment_config import DEFAULTS, FEATURE_GROUPS, FOLDS, ID, NLP, PARAMS, load, project_root
from .experiment_worker import write_json
from .runtime import digest

ROOT = Path("artifacts/experiments")
JOURNAL = Path("experiments/journal.json")
ARCHIVE = Path("reports/model-screen-ab/results.json")


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def code_identity():
    files = sorted(
        {
            *Path("ltr").glob("*.py"),
            *Path("benchmark").glob("*.py"),
            Path("uv.lock"),
            Path("pyproject.toml"),
        }
    )

    def git(*args):
        process = (
            subprocess.run(["git", *args], capture_output=True, check=False)
            if git_available
            else None
        )
        return process.stdout if process and process.returncode == 0 else None

    from shutil import which

    git_available = which("git") is not None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    changes = git("diff", "--binary", "HEAD")
    return {
        "git_commit": commit.decode().strip() if commit else None,
        "git_dirty": bool(status) if status is not None else None,
        "git_state_sha256": hashlib.sha256((status or b"") + (changes or b"")).hexdigest(),
        "code_sha256": fingerprint({p.as_posix(): digest(p) for p in files}),
    }


def records(experiment=None):
    rows = []
    for path in sorted(ROOT.glob("*/*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if experiment is None or row["experiment"] == experiment:
            rows.append(row)
    return rows


def version_for(row):
    return fingerprint(
        [
            row["identity"] | {"baseline_run_id": None},
            row["fraction"],
            row["variant"],
            row.get("axes", {}),
        ]
    )[:12]


def baseline_for(selector, fold, raw_sha, data_sha=None):
    if selector == "pctr":
        return None
    name = selector if isinstance(selector, str) else selector.get("experiment")
    candidates = [
        r
        for r in records(name)
        if r["status"] == "FINISHED"
        and r["fold"] == fold
        and r["identity"].get("raw_sha256") == raw_sha
        and (data_sha is None or r["identity"].get("data_sha256") == data_sha)
    ]
    if isinstance(selector, dict):
        run_id = selector.get("run_id") or selector.get("run_ids", {}).get(fold)
        if run_id:
            candidates = [r for r in candidates if r["run_id"] == run_id]
        else:
            candidates = [
                r
                for r in candidates
                if r["model"] == selector["model"] and version_for(r) == selector["version"]
            ]
    if len(candidates) != 1:
        raise ValueError(
            f"{name}/{fold}: expected exactly one completed baseline run for these data"
        )
    row = candidates[0]
    return {
        "experiment": row["experiment"],
        "run_id": row["run_id"],
        "ndcg": row["metrics"]["ndcg"],
    }


def runtime(cfg):
    es = cfg["early_stopping"]
    return {
        "raw": "data/raw",
        "cache": cfg["cache"]["directory"],
        "output": "artifacts",
        "experiment": "search-ltr-experiments",
        "threads": cfg["threads"],
        "memory_bytes": int(cfg.get("resources", {}).get("memory_limit_gb", 12) * 1_000_000_000),
        "screen": {
            "folds": FOLDS,
            "seed": cfg["seed"],
            "patience": es["patience"],
            "inner_fraction": es["inner_fraction"],
            "curve_every": 20,
            "extra_checkpoints": [150, 300, 500, 1000],
        },
    }


def execute_run(args):
    cfg, matrix = load(args.config)
    if args.dry_run:
        print(json.dumps(matrix, indent=2))
        print(f"Planned: {len(matrix)} combinations")
        return 0
    rt = runtime(cfg)
    parquet = Path(rt["cache"]) / "train.parquet"
    raw_sha = digest(Path(rt["raw"]) / "train.csv.gz")
    data_sha = digest(parquet)
    if cfg["cache"]["verify"]:
        expected = json.loads((parquet.parent / "manifest.json").read_text())["train"]
        if (expected["raw_sha256"], expected["parquet_sha256"]) != (raw_sha, data_sha):
            raise ValueError("Cache manifest mismatch. Run python -m ltr prepare.")
    identity = code_identity() | {
        "data_sha256": data_sha,
        "raw_sha256": raw_sha,
        "config_sha256": fingerprint(cfg),
    }
    baselines = {
        fold: baseline_for(cfg["baseline"], fold, raw_sha, data_sha) for fold in cfg["folds"]
    }
    if cfg["baseline"] != "pctr":
        identity["baseline_set_sha256"] = fingerprint(baselines)
    planned = []
    for row in matrix:
        baseline = baselines[row["fold"]]
        job_identity = identity | {"baseline_run_id": baseline["run_id"] if baseline else None}
        key = fingerprint([job_identity, row])
        planned.append((ROOT / cfg["id"] / key, row, baseline, job_identity))
    errors = 0
    for directory, row, baseline, job_identity in planned:
        result = run_combination(
            directory, row, baseline, job_identity, cfg, rt, resume=args.resume
        )
        errors += result["status"] != "FINISHED"
    if not errors:
        publish_summary(cfg, planned)
    return int(bool(errors))


def run_combination(directory, row, baseline, job_identity, cfg, rt, *, resume, timeout=None):
    """Run or recover a single content-addressed Experiment Runner worker."""
    from .release import locked

    dest = directory / "result.json"
    with locked(directory / "lock"):
        if dest.exists():
            existing = json.loads(dest.read_text(encoding="utf-8"))
            if existing["status"] == "FINISHED":
                print("SKIP", row, flush=True)
                return existing
            if not resume:
                print("RETRY with --resume", row, flush=True)
                return existing
        write_json(
            directory / "job.json",
            {
                "config": cfg,
                "runtime": rt,
                "combination": row,
                "identity": job_identity,
                "baseline": baseline,
            },
        )
        print("RUN", row, flush=True)
        try:
            with (directory / "run.log").open("a", encoding="utf-8") as log:
                completed = subprocess.run(
                    [sys.executable, "-m", "ltr.experiment_worker", str(directory)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=timeout,
                )
        except subprocess.TimeoutExpired:
            mark_aborted(dest, row, cfg, job_identity, "KILLED", "Worker budget exceeded")
            raise
        except KeyboardInterrupt:
            mark_aborted(dest, row, cfg, job_identity, "KILLED", "Interrupted by Ctrl+C")
            raise
        if completed.returncode:
            mark_aborted(
                dest, row, cfg, job_identity, "FAILED", f"Worker exit {completed.returncode}"
            )
            print("FAILED", directory / "run.log")
        result = json.loads(dest.read_text(encoding="utf-8"))
        if result["status"] == "FINISHED":
            print("NDCG@10", result["metrics"]["ndcg"])
        return result


def mark_aborted(dest, row, cfg, identity, status, error):
    previous = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    if previous.get("status") in {"FINISHED", "FAILED", "KILLED"}:
        return
    result = {
        **row,
        "experiment": cfg["id"],
        "identity": identity,
        **previous,
        "status": status,
        "error": error,
    }
    write_json(dest, result)
    if result.get("run_id"):
        import mlflow

        from .tracking import setup

        setup(runtime(cfg))
        client = mlflow.MlflowClient()
        client.set_tag(result["run_id"], "error", error)
        client.set_terminated(result["run_id"], status=status)


def publish_summary(cfg, planned):
    rows = [json.loads((d / "result.json").read_text(encoding="utf-8")) for d, *_ in planned]
    key = fingerprint(sorted({r["run_id"] for r in rows}))
    marker = ROOT / cfg["id"] / f"summary-{key}.json"
    if marker.exists():
        return
    import mlflow

    from .tracking import setup

    setup(runtime(cfg))
    scores = ranking(rows)
    with mlflow.start_run(run_name=f"{cfg['id']}/summary") as run:
        mlflow.log_dict(cfg, "experiment.json")
        mlflow.log_dict({"ranking": scores, "run_ids": [r["run_id"] for r in rows]}, "summary.json")
        for r in scores:
            prefix = f"{r['model']}_{r['fraction']}_{r['variant']}"
            mlflow.log_metrics(
                {
                    f"{prefix}_{k}": v
                    for k, v in r.items()
                    if k in {"ndcg", "contact_ndcg", "delta_pctr", "delta_baseline"}
                }
            )
        write_json(marker, {"run_id": run.info.run_id})


def archive_rows():
    if not ARCHIVE.exists():
        return []
    snapshot = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    book = snapshot.get("development", snapshot)
    lookup = {r["model_id"]: r for r in book["ranking"]}
    result = []
    runs = snapshot["runs"]
    for row in runs:
        if row["model_id"] == "pctr":
            continue
        model = lookup[row["model_id"]]
        result.append(
            {
                "experiment": "screen-" + row["phase"],
                "model": row["model_id"],
                "fold": row["fold"],
                "fraction": row["fraction"],
                "variant": 1,
                "identity": {"config_sha256": "historical"},
                "status": "FINISHED",
                "run_id": row["run_id"],
                "metrics": {**row, "positive_searches": 5958 if row["fold"] == "A" else 5938},
                "screen_selected": row["phase"] == model["variant"] and row["fraction"] == 1,
            }
        )
    return result


def ranking(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "FINISHED":
            key = (
                r["experiment"],
                r["model"],
                r["fraction"],
                r["variant"],
                version_for(r),
                r.get("features", "F0"),
                json.dumps(r.get("axes", {}), sort_keys=True),
            )
            groups[key].append(r)
    result = []
    for (name, model, fraction, variant, version, features, axes), group in groups.items():
        total = sum(r["metrics"]["positive_searches"] for r in group)
        row = {
            "experiment": name,
            "model": model,
            "fraction": fraction,
            "variant": variant,
            "version": version,
            "features": features,
            "axes": json.loads(axes),
            "folds": "+".join(sorted(r["fold"] for r in group)),
            "ndcg": sum(r["metrics"]["positive_searches"] * r["metrics"]["ndcg"] for r in group)
            / total,
        }
        for metric, count in [
            ("contact_ndcg", "contact_searches"),
            ("delta_pctr", "positive_searches"),
            ("delta_baseline", "positive_searches"),
        ]:
            eligible = [
                r["metrics"]
                for r in group
                if r["metrics"].get(metric) is not None and r["metrics"].get(count)
            ]
            if eligible:
                row[metric] = sum(m[metric] * m[count] for m in eligible) / sum(
                    m[count] for m in eligible
                )
        result.append(row)
    return sorted(result, key=lambda r: -r["ndcg"])


def journal(args):
    if not ID.fullmatch(args.id):
        raise ValueError("Invalid journal ID")
    entries = json.loads(JOURNAL.read_text(encoding="utf-8")) if JOURNAL.exists() else []
    runs = records(args.id)
    previous = next((x for x in entries if x["id"] == args.id), None)
    job = next(iter(sorted((ROOT / args.id).glob("*/job.json"))), None)
    config = json.loads(job.read_text(encoding="utf-8"))["config"] if job else None
    if config is None and previous is None and not args.hypothesis:
        raise ValueError("New journal entry requires --hypothesis or an existing experiment")
    entry = {
        "id": args.id,
        "hypothesis": args.hypothesis or (config or previous)["hypothesis"],
        "method": args.method
        or (previous or {}).get("method")
        or "Временная валидация на фолдах из конфигурации.",
        "config": config or (previous or {}).get("config"),
        "results": ranking(runs) or (previous or {}).get("results", []),
        "mlflow_ids": [r["run_id"] for r in runs if r.get("run_id")]
        or (previous or {}).get("mlflow_ids", []),
        "comment": args.comment,
        "decision": args.decision,
        "updated": datetime.now().astimezone().isoformat(),
    }
    history = list((previous or {}).get("comments", []))
    if not history and previous and previous.get("comment"):
        history.append(
            {
                "comment": previous["comment"],
                "decision": previous["decision"],
                "updated": previous.get("updated"),
            }
        )
    entry["comments"] = [*history, {k: entry[k] for k in ("comment", "decision", "updated")}]
    entries = [x for x in entries if x["id"] != args.id] + [entry]
    write_json(JOURNAL, entries)
    render_journal(entries, Path("experiments/JOURNAL.md"))


def render_journal(entries, path):
    lines = ["# Исследовательский журнал", ""]
    for e in entries:
        lines.extend(
            [
                f"## {e['id']}",
                "",
                e["hypothesis"],
                "",
                e["method"],
                "",
                f"**Решение** — {e['decision']}",
                "",
                ""
                if e.get("comments")
                else e["comment"] or "Комментарий пользователя отсутствует.",
                "",
            ]
        )
        for note in e.get("comments", []):
            lines.extend(
                [
                    f"- {note.get('updated') or 'Без даты'} · {note['decision']} · {note['comment']}",
                    "",
                ]
            )
        if e["results"]:
            lines.extend(
                [
                    "| Модель | Фолды | NDCG@10 |",
                    "|---|---|---:|",
                    *[f"| {r['model']} | {r['folds']} | {r['ndcg']:.6f} |" for r in e["results"]],
                    "",
                ]
            )
        lines.extend(
            [f"Записей MLflow — {len(e['mlflow_ids'])}. Подробности и конфигурации в JSON.", ""]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["experiment", "model", "ndcg"]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(args, rows):
    target = args.out or Path("artifacts") / f"chatgpt-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if target.exists() or (args.zip and target.with_suffix(".zip").exists()):
        raise ValueError("Choose a new report directory")
    target.mkdir(parents=True)
    scores = ranking(rows)
    metadata = []
    config_dir = target / "configs"
    config_dir.mkdir()
    for path in sorted(ROOT.glob("*/*/job.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if not any(
            r["identity"] == spec["identity"] and r["experiment"] == spec["config"]["id"]
            for r in rows
        ):
            continue
        config = spec["config"].copy()
        config["cache"] = {k: v for k, v in config["cache"].items() if k != "directory"}
        key = fingerprint(config)[:16]
        settings = config_dir / f"{config['id']}-{key}.yaml"
        if not settings.exists():
            settings.write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
            metadata.append(settings.name)
    history = any(r["experiment"].startswith("screen-") for r in rows)
    if history:
        from shutil import copyfile

        copyfile("configs/screen.yaml", config_dir / "screen.yaml")
        for p in ARCHIVE.parent.glob("*.png"):
            copyfile(p, target / p.name)
    if scores:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [
            f"{r['model']} {r['features']} {r['fraction']:.0%} [{r['folds']}]" for r in scores[:20]
        ]
        fig, ax = plt.subplots(figsize=(9, max(3, len(labels) * 0.32)), layout="constrained")
        ax.barh(range(len(labels)), [r["ndcg"] for r in scores[:20]])
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel("NDCG@10")
        fig.savefig(target / "ranking.png", dpi=140)
        plt.close(fig)
    comments = json.loads(JOURNAL.read_text(encoding="utf-8")) if JOURNAL.exists() else []
    render_journal(comments, target / "journal.md")
    write_json(
        target / "results.json",
        {"ranking": scores, "runs": rows, "journal": comments, "configs": metadata},
    )
    csv_file(target / "ranking.csv", scores)
    csv_file(
        target / "results.csv",
        [
            {
                **{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
                **{
                    k: v
                    for k, v in r.get("metrics", {}).items()
                    if isinstance(v, (int, float, type(None)))
                },
            }
            for r in rows
        ],
    )
    notes = [
        f"{r['experiment']} {r['model']} {r['fold']} — {msg}"
        for r in rows
        for msg in [
            *r.get("warnings", r.get("metrics", {}).get("warnings", [])),
            *([r["error"]] if r.get("error") else []),
        ]
    ]
    (target / "warnings.txt").write_text("\n".join(notes), encoding="utf-8")
    summary = [
        "# Локальные эксперименты",
        "",
        f"Записей — {len(rows)}.",
        "",
        "| Эксперимент | Модель | Фолды | NDCG@10 |",
        "|---|---|---|---:|",
    ]
    summary.extend(
        f"| {r['experiment']} | {r['model']} | {r['folds']} | {r['ndcg']:.6f} |"
        for r in scores[:20]
    )
    (target / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    if args.zip:
        archive = target.with_suffix(".zip")
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as dest:
            for path in target.rglob("*"):
                if path.is_file():
                    dest.write(path, path.relative_to(target))
        print(archive)
    else:
        print(target)


def parser():
    from .drift import register as register_drift
    from .ensemble_cli import register
    from .gpu_cli import register as register_gpu
    from .optuna_cli import register as register_optuna
    from .release import register as register_release
    from .review_command import register as register_review
    from .robust import register as register_robust

    cli = argparse.ArgumentParser(description="Local ranking experiment runner")
    commands = cli.add_subparsers(dest="command", required=True)
    register(commands)
    register_release(commands)
    register_review(commands)
    register_robust(commands)
    register_optuna(commands)
    register_gpu(commands)
    register_drift(commands)
    commands.add_parser("list", help="Models, features, folds and parameters")
    boot = commands.add_parser("bootstrap", help="Paired NDCG@10 bootstrap on saved runs")
    boot.add_argument("--first", nargs="+", required=True, metavar="RUN_ID")
    boot.add_argument("--second", nargs="+", required=True, metavar="RUN_ID")
    contact = commands.add_parser("contact-search", help="Rescore saved p1 and p3 on A/B")
    contact.add_argument("--runs", nargs="+", required=True)
    contact.add_argument("--gains", nargs="+", type=float, required=True)
    run = commands.add_parser("run", help="Run a YAML experiment matrix")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--dry-run", action="store_true", help="Validate and display the matrix")
    run.add_argument(
        "--resume", action="store_true", help="Retry failed or interrupted combinations"
    )
    for cmd in ("status", "compare", "best", "report"):
        p = commands.add_parser(
            cmd,
            help={
                "status": "Run status",
                "compare": "Compare local scores",
                "best": "Top results per validation scope",
                "report": "Export a compact report",
            }[cmd],
        )
        p.add_argument("--id", help="Filter by experiment ID")
        p.add_argument(
            "--no-archive", action="store_true", help="Exclude historical screening results"
        )
        if cmd == "report":
            p.add_argument("--out", type=Path)
            p.add_argument("--zip", action="store_true")
    note = commands.add_parser("journal", help="Add or update a research comment")
    note.add_argument("--id", required=True)
    note.add_argument("--comment", required=True)
    note.add_argument("--hypothesis")
    note.add_argument("--method")
    note.add_argument(
        "--decision", choices=["accepted", "rejected", "inconclusive", "pending"], default="pending"
    )
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        project_root()
        if args.command == "list":
            print(
                json.dumps(
                    {
                        "models": DEFAULTS,
                        "parameters": PARAMS,
                        "features": FEATURE_GROUPS,
                        "requires": {"F7": ["F5"]},
                        "nlp": NLP,
                        "folds": FOLDS,
                    },
                    indent=2,
                )
            )
        elif args.command == "run":
            return execute_run(args)
        elif args.command == "journal":
            journal(args)
        elif args.command == "review":
            from .review_command import run

            run(args)
        elif args.command == "release":
            from .release import run

            return run(args)
        elif args.command == "ensemble":
            from .ensemble_cli import run

            run(args)
        elif args.command == "drift":
            from .drift import run

            return run(args)
        elif args.command == "robust":
            from .robust import run

            return run(args)
        elif args.command == "optuna":
            from .optuna_cli import run

            return run(args)
        elif args.command == "gpu":
            from .gpu_cli import run

            return run(args)
        elif args.command == "contact-search":
            from .contact_search import contact_search

            print(json.dumps(contact_search(args.runs, args.gains), indent=2))
        elif args.command == "bootstrap":
            from .experiment_bootstrap import paired_runs

            print(json.dumps(paired_runs(args.first, args.second), indent=2))
        else:
            rows = records(args.id)
            if not args.no_archive:
                rows.extend(
                    r for r in archive_rows() if args.id is None or r["experiment"] == args.id
                )
            if args.command == "report":
                report(args, rows)
            elif args.command == "status":
                from collections import Counter

                counts = Counter((r["experiment"], r["status"]) for r in rows)
                print(
                    "\n".join(f"{e}\t{s}\t{n}" for (e, s), n in sorted(counts.items())) or "No runs"
                )
            else:
                scores = ranking(rows)
                if args.command == "best":
                    best = defaultdict(list)
                    for row in scores:
                        if len(best[row["folds"]]) < 5:
                            best[row["folds"]].append(row)
                    scores = [r for group in best.values() for r in group]
                for r in scores:
                    print(
                        f"{r['folds']}  {r['ndcg']:.6f}  {r['model']:12}  {r['features']}  {r['fraction']:.0%}  {r['experiment']}  v{r['variant']} {r['version']}"
                    )
    except KeyboardInterrupt:
        print("Interrupted. Use --resume to retry unfinished combinations.", file=sys.stderr)
        return 130
    except (ValueError, OSError, yaml.YAMLError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0
