"""PowerShell-friendly entry point for EXP-LTR-04."""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.experiment_worker import write_json
from ltr.release import locked
from ltr.runtime import configure_values, digest

from .protocol import ROOT, read, run


def freeze(phase, names):
    if not 1 <= len(set(names)) == len(names) <= 3:
        raise ValueError("Freeze one to three distinct candidates")
    report = read(ROOT / "reports" / f"{phase}.json")
    eligible = {r["name"] for r in report["ranking"] if r["scope"] == "A+B"}
    if report["fraction"] != 1 or not set(names) <= eligible:
        raise ValueError("Freeze candidates evaluated on both full development folds")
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
                "specs": {n: report["specs"][n] for n in names},
            },
        )
    print(plan)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    job = subs.add_parser("run")
    stages = ["screening", "promotion", "confirm", "control"]
    job.add_argument("phase", choices=stages)
    job.add_argument("names", nargs="*")
    job.add_argument("--dry-run", action="store_true")
    job.add_argument("--minutes", default=120, type=float)
    analysis = subs.add_parser("analyze")
    analysis.add_argument("phase", choices=["prior", "ensemble", *stages])
    freeze_arg = subs.add_parser("freeze")
    freeze_arg.add_argument("phase", choices=["prior", "ensemble", "confirm"])
    freeze_arg.add_argument("names", nargs="+")
    release = subs.add_parser("release-yaml")
    release.add_argument("name")
    release.add_argument("--out", required=True, type=Path)
    final = subs.add_parser("final")
    final.add_argument("action", choices=["fit", "infer", "submission", "verify", "pack"])
    final.add_argument("--config", required=True, type=Path)
    final.add_argument("--out", required=True, type=Path)
    final.add_argument("--candidate", required=True)
    export = subs.add_parser("export")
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
        freeze(args.phase, args.names)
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
