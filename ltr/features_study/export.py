"""Export audited aggregate reports without model or candidate-level payloads."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ltr.review_export import Export, inspect_bytes, safe_path
from ltr.runtime import digest

ROOT = Path("artifacts/features-01")
REPORTS = (
    "history-diagnostics",
    "encoders",
    "screening",
    "promotion",
    "confirm",
    "control",
)


def inputs():
    """Use only the named, structured outputs of the report generators."""
    paths = {f"{name}.json": ROOT / "reports" / f"{name}.json" for name in REPORTS}
    paths["control-plan.json"] = ROOT / "control-plan.json"
    return paths


def receipts():
    rows = []
    for phase in ("smoke", "screening", "promotion", "confirm", "control"):
        for path in sorted((ROOT / phase).glob("*/*/*.json")):
            if path.stem not in ("A", "B", "control"):
                continue
            row = json.loads(path.read_bytes())
            fields = (
                "status",
                "run_id",
                "parameters",
                "ndcg",
                "contact_ndcg",
                "no_contact_ndcg",
                "positive_searches",
                "fit_seconds",
                "worker_wall_seconds",
                "peak_bytes",
                "effective_model_parameters",
                "failure_kind",
            )
            record = {k: row[k] for k in fields if k in row}
            for kind, checksum in row.get("artifact_sha256", {}).items():
                record[f"{kind}_file_sha256"] = checksum
            if "gpu_telemetry" in row:
                record["peak_vram_mib"] = row["gpu_telemetry"].get("peak_vram_mib")
            rows.append(
                {
                    "phase": phase,
                    "block": path.parent.parent.name,
                    "model": path.parent.name,
                    "fold": path.stem,
                    **record,
                }
            )
    return {"runs": rows}


def results(out):
    root = Path.cwd()
    export = Export(root)
    missing = []
    for name, p in inputs().items():
        file = safe_path(root, p)
        if file is None:
            missing.append(name)
        else:
            export.add(name, file.read_bytes(), "json")
    export.json("mlflow-runs.json", receipts())
    for name in ("screening", "promotion", "confirm", "control"):
        json_name = f"{name}.json"
        if json_name in export.payload:
            import csv
            import io

            rows = json.loads(export.payload[json_name])["ranking"]
            if rows:
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                export.add(f"{name}.csv", buf.getvalue().encode(), "aggregate")
    if export.excluded:
        raise ValueError(f"Aggregate export rejected files: {export.excluded}")
    return export.emit(
        out,
        True,
        {
            "formed_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
            "kind": "EXP-F4-F6-NLP aggregate results",
            "missing": missing,
            "protocol_sha256": digest(Path("configs/features-01/protocol.yaml")),
            "manifest_note": "The manifest does not hash itself.",
        },
    )


def review(out):
    from ltr.review_command import snapshot

    report_dir = Path("reports/features-01")
    report_dir.mkdir(exist_ok=True, parents=True)
    for name, path in inputs().items():
        if path.is_file():
            payload = path.read_bytes()
            if issue := inspect_bytes(payload, kind="json"):
                raise ValueError(f"{name}: {issue}")
            (report_dir / name).write_bytes(payload)
    from ltr.experiment_worker import write_json

    write_json(report_dir / "smoke.json", receipts())
    return snapshot(Path.cwd(), out, with_zip=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["review", "results"])
    p.add_argument("--out", required=True, type=Path, help="New directory name without extension")
    args = p.parse_args()
    if args.out.suffix or args.out.exists() or args.out.with_suffix(".zip").exists():
        p.error("Choose an unused output path without an extension")
    print((results if args.mode == "results" else review)(args.out))
