"""Export audited aggregates or an independent source snapshot."""

import csv
import io
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.review_command import snapshot
from ltr.review_export import Export, safe_path

from .protocol import ROOT

REPORTS = ("prior", "screening", "promotion", "confirm", "ensemble", "control")


def export(out, review):
    if out.suffix or out.exists() or out.with_suffix(".zip").exists():
        raise ValueError("Choose a new output directory name without extension")
    collector = Export(Path.cwd())
    files = {f"{k}.json": ROOT / "reports" / f"{k}.json" for k in (*REPORTS, "selection")}
    files.update({k: ROOT / k for k in ("control-plan.json", "smoke.json")})
    for name, p in files.items():
        path = safe_path(collector.root, p.as_posix())
        if path:
            collector.add(name, path.read_bytes(), "json")
    for n in REPORTS:
        if f"{n}.json" in collector.payload:
            rows = json.loads(collector.payload[f"{n}.json"])["ranking"]
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            collector.add(f"{n}.csv", buffer.getvalue().encode(), "aggregate")
    rows = []
    for p in sorted((ROOT / "runs").glob("*/*/*/*/result.json")):
        path = safe_path(collector.root, p.as_posix())
        if path:
            record = json.loads(path.read_bytes())
            phase, candidate, fold, _, _ = p.relative_to(ROOT / "runs").parts
            rows.append(
                {
                    "phase": phase,
                    "candidate": candidate,
                    "fold": fold,
                    "status": record["status"],
                    "run_id": record.get("run_id"),
                }
            )
    collector.json("statuses.json", {"runs": rows})
    if collector.excluded:
        raise ValueError(f"Sensitive or invalid report fields: {collector.excluded}")
    if review:
        target = Path("reports/ltr-04")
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
            "kind": "EXP-LTR-04 aggregate results",
            "manifest_note": "The manifest does not hash itself.",
        },
    )
