"""Export audited aggregate reports or an independent source review."""

import csv
import io
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.review_command import snapshot
from ltr.review_export import Export, safe_path

from .protocol import ROOT

REPORTS = ("prior", "screening", "promotion", "confirm", "control", "selection")


def export(out, review):
    if out.suffix or out.exists() or out.with_suffix(".zip").exists():
        raise ValueError("Choose a new output directory name without extension")
    collector = Export(Path.cwd())
    files = {f"{n}.json": ROOT / "reports" / f"{n}.json" for n in REPORTS}
    files |= {n: ROOT / n for n in ("control-plan.json", "smoke.json")}
    for name, p in files.items():
        path = safe_path(collector.root, p.as_posix())
        if path:
            collector.add(name, path.read_bytes(), "json")
    for n in REPORTS[:-1]:
        if f"{n}.json" in collector.payload:
            rows = json.loads(collector.payload[f"{n}.json"])["ranking"]
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            collector.add(f"{n}.csv", buffer.getvalue().encode(), "aggregate")
    statuses = []
    for p in sorted((ROOT / "runs").glob("*/*/*/*/result.json")):
        path = safe_path(collector.root, p.as_posix())
        if path:
            row = json.loads(path.read_bytes())
            phase, model, fold, _, _ = p.relative_to(ROOT / "runs").parts
            statuses.append(
                {
                    "phase": phase,
                    "model": model,
                    "fold": fold,
                    "status": row["status"],
                    "run_id": row["run_id"],
                }
            )
    collector.json("statuses.json", {"runs": statuses})
    if collector.excluded:
        raise ValueError(f"Sensitive or invalid report fields: {collector.excluded}")
    if review:
        target = Path("reports/ltr-03")
        target.mkdir(parents=True, exist_ok=True)
        for name, value in collector.payload.items():
            if name.endswith(".json"):
                (target / name).write_bytes(value)
        return snapshot(Path.cwd(), out, with_zip=True)
    return collector.emit(
        out,
        True,
        {
            "formed_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
            "kind": "EXP-LTR-03 aggregate results",
            "manifest_note": "The manifest does not hash itself.",
        },
    )
