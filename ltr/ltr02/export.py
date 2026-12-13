"""Export source review or aggregate-only results with a verified allowlist."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.review_command import snapshot
from ltr.review_export import Export, inspect_bytes, safe_path
from ltr.runtime import digest

from .protocol import CONFIG, ROOT

REPORTS = (
    "baseline-screening",
    "baseline-promotion",
    "baseline-confirm",
    "seed",
    "screening",
    "promotion",
    "confirm",
    "control",
    "selection",
)


def add_reports(export):
    for name in REPORTS:
        path = safe_path(export.root, (ROOT / "reports" / f"{name}.json").as_posix())
        if path:
            export.add(f"{name}.json", path.read_bytes(), "json")
        if name != "selection" and f"{name}.json" in export.payload:
            path = safe_path(export.root, (ROOT / "reports" / f"{name}.csv").as_posix())
            if path:
                import csv
                import io

                rows = json.loads(export.payload[f"{name}.json"])["ranking"]
                buffer = io.StringIO()
                writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                export.add(f"{name}.csv", buffer.getvalue().encode(), "aggregate")
    path = safe_path(export.root, (ROOT / "control-plan.json").as_posix())
    if path:
        export.add("control-plan.json", path.read_bytes(), "json")
    statuses = []
    for path in sorted((ROOT / "runs").glob("*/*/*/*/result.json")):
        safe = safe_path(export.root, path.as_posix())
        if safe is None:
            continue
        row = json.loads(safe.read_bytes())
        statuses.append(
            {
                **dict(
                    zip(
                        ("phase", "component", "fold"),
                        path.relative_to(ROOT / "runs").parts[:3],
                        strict=True,
                    )
                ),
                **{k: row[k] for k in ("status", "run_id", "failure_kind") if k in row},
            }
        )
    export.json("statuses.json", {"runs": statuses})
    if export.excluded:
        raise ValueError(f"Sensitive or invalid report fields: {export.excluded}")


def export_results(out, *, review):
    if out.exists() or out.with_suffix(".zip").exists() or out.suffix:
        raise ValueError("Choose a new output directory name without extension")
    export = Export(Path.cwd())
    add_reports(export)
    if review:
        target = Path("reports/ltr-02")
        target.mkdir(parents=True, exist_ok=True)
        for name, value in export.payload.items():
            if name.endswith(".json") and not inspect_bytes(value, kind="json"):
                (target / name).write_bytes(value)
        return snapshot(Path.cwd(), out, with_zip=True)
    return export.emit(
        out,
        True,
        {
            "formed_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
            "kind": "EXP-LTR-02 aggregate results",
            "protocol_sha256": digest(CONFIG),
            "manifest_note": "The manifest does not hash itself.",
        },
    )
