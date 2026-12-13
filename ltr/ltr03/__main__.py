"""Command-line entry point for EXP-LTR-03."""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.experiment_worker import write_json
from ltr.release import locked
from ltr.runtime import configure_values, digest

from .models import CANDIDATES
from .protocol import ROOT, read, run


def freeze(names):
    report = read(ROOT / "reports" / "confirm.json")
    ranked = {r["name"] for r in report["ranking"] if r["scope"] == "A+B"}
    specs = {}
    for name in names:
        spec = report["specs"][name]
        leaves = set(spec["order"])
        if (
            name not in ranked
            or not leaves & set(CANDIDATES)
            or leaves - set(CANDIDATES) - {"classifier-s42", "yeti-s42"}
        ):
            raise ValueError(
                "Freeze candidates with a completed A/B comparison and reusable leaves"
            )
        specs[name] = spec
    if len({n for s in specs.values() for n in s["order"] if n in CANDIDATES}) > 2:
        raise ValueError("Select at most two new models")
    with locked(ROOT / "gpu.lock"):
        plan = ROOT / "control-plan.json"
        if plan.exists():
            raise ValueError("Control shortlist is already frozen")
        basis = ROOT / "reports" / "selection.json"
        write_json(basis, report)
        write_json(
            plan,
            {
                "formed_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds"),
                "basis_sha256": digest(basis),
                "specs": specs,
            },
        )
    print(plan)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("run")
    phases = ["screening", "promotion", "confirm", "control"]
    job.add_argument("phase", choices=phases)
    job.add_argument("names", nargs="*")
    job.add_argument("--dry-run", action="store_true")
    job.add_argument("--minutes", type=float, default=120)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("phase", choices=["prior", *phases])
    sub.add_parser("freeze").add_argument("names", nargs="+")
    release = sub.add_parser("release-yaml")
    release.add_argument("name")
    release.add_argument("--out", required=True, type=Path)
    final = sub.add_parser("final")
    final.add_argument("action", choices=["fit", "infer", "submission", "verify", "pack"])
    final.add_argument("--config", required=True, type=Path)
    final.add_argument("--out", required=True, type=Path)
    final.add_argument("--candidate", required=True)
    export = sub.add_parser("export")
    export.add_argument("--out", required=True, type=Path)
    export.add_argument("--review", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        run(args.phase, args.names, args.dry_run, args.minutes)
    elif args.command == "analyze":
        configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
        from .report import compare

        compare(args.phase)
    elif args.command == "freeze":
        freeze(args.names)
    elif args.command == "release-yaml":
        from .final import release_yaml

        release_yaml(args.name, args.out)
    elif args.command == "final":
        from .final import final

        final(args.action, args.config, args.out, args.candidate)
    else:
        from .export import export

        print(export(args.out, args.review))


if __name__ == "__main__":
    main()
