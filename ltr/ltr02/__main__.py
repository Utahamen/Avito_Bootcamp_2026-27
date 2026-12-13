"""CLI for the EXP-LTR-02 research lifecycle."""

import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.optuna_protocol import save_yaml
from ltr.runtime import configure_values, digest

from .protocol import COMPONENTS, ROOT, control_plan, definition, read, settings, training


def freeze(phase, names):
    from ltr.experiment_worker import write_json
    from ltr.release import locked

    report = read(ROOT / "reports" / f"{phase}.json")
    ranking = {r["name"]: r for r in report["ranking"] if r["scope"] == "A+B"}
    if report["fraction"] != 1 or any(n not in ranking or n == "both-base" for n in names):
        raise ValueError("Select candidates evaluated on both full development folds")
    specs = {n: report["specs"][n] for n in names}
    leaves = sorted({n for s in specs.values() for n in s["order"] if not n.endswith("-s42")})
    if not leaves:
        raise ValueError("Shortlist must contain at least one new component")
    with locked(ROOT / "gpu.lock"):
        plan = ROOT / "control-plan.json"
        if plan.exists():
            raise ValueError("Control shortlist is already frozen")
        basis = ROOT / "reports" / "selection.json"
        write_json(basis, report)
        write_json(
            plan,
            {
                "formed_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
                "basis_sha256": digest(basis),
                "candidates": specs,
                "new_components": leaves,
                "development": {n: ranking[n] for n in names},
            },
        )
    print(plan)


def release_yaml(name, out):
    cfg, release = settings()
    plan = ROOT / "control-plan.json"
    frozen = control_plan()
    basis = ROOT / "reports" / "selection.json"
    if frozen["basis_sha256"] != digest(basis):
        raise ValueError("Control shortlist basis changed")
    control = read(ROOT / "reports" / "control.json")
    if not any(r["name"] == name and r["scope"] == "control" for r in control["ranking"]):
        raise ValueError("Candidate needs the frozen control report")
    spec = deepcopy(frozen["candidates"][name])
    if spec != control["specs"].get(name):
        raise ValueError("Evaluated control candidate differs from the frozen spec")
    ab = read(basis)
    components = {}
    parameters = {}
    for leaf in spec["order"]:
        original, _, _, seed, loss = definition(leaf, cfg, release)
        components[leaf] = deepcopy(original)
        components[leaf]["seed"] = seed
        if loss:
            components[leaf]["ranking_loss"] = loss
        components[leaf]["source"] = {
            r["fold"]: r["run_id"] for r in ab["runs"] if r["model"] == leaf
        }
        base = COMPONENTS["classifier" if original["model"] == "cat_multi" else "yeti"]
        parameters[leaf] = release["final_fit"]["parameters"][base]
    spec["source"] = {
        "experiment": "EXP-LTR-02",
        "control_plan_sha256": digest(plan),
        "development": name,
    }
    release.update(
        components=components,
        candidates={name: spec},
        fingerprint_scope="recursive",
        final_fit={"parameters": parameters, "policy": "Frozen A/B shortlist, train on days 0–4."},
    )
    if out.exists():
        raise ValueError("Choose a new release YAML path")
    save_yaml(out, release)
    from ltr.release_config import load_release

    load_release(out)
    print(out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    stages = ["seed", "screening", "promotion", "confirm", "control"]
    run.add_argument("phase", choices=stages)
    run.add_argument("variants", nargs="*")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--minutes", type=float)
    evaluate = sub.add_parser("analyze")
    evaluate.add_argument("phase", choices=stages)
    baseline = sub.add_parser("audit-baselines")
    baseline.add_argument("phase", choices=["screening", "promotion", "confirm"])
    plan = sub.add_parser("freeze")
    plan.add_argument("phase", choices=["seed", "confirm"])
    plan.add_argument("names", nargs="+")
    release = sub.add_parser("release-yaml")
    release.add_argument("name")
    release.add_argument("--out", required=True, type=Path)
    export = sub.add_parser("export")
    export.add_argument("--out", required=True, type=Path)
    export.add_argument("--review", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        training(args.phase, args.variants, args.dry_run, args.minutes)
    elif args.command in {"analyze", "audit-baselines"}:
        cfg, _ = settings()
        configure_values(
            {"threads": cfg["threads"], "memory_bytes": int(cfg["memory_limit_gb"] * 1e9)}
        )
        from .report import compare

        compare(args.phase, baseline_only=args.command == "audit-baselines")
    elif args.command == "freeze":
        freeze(args.phase, args.names)
    elif args.command == "release-yaml":
        release_yaml(args.name, args.out)
    else:
        from .export import export_results

        print(export_results(args.out, review=args.review))


if __name__ == "__main__":
    main()
