"""Freeze a reproducible control shortlist based on full development results."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from ltr.runtime import digest


def freeze(names, out):
    from .run import OUT, STUDY

    report = OUT / "reports" / "confirm.json"
    data = json.loads(report.read_bytes())
    specs = data["ensemble_specs"]
    ranking = {r["name"]: r for r in data["ranking"] if r["scope"] == "A+B"}
    components = set()
    for n in names:
        if n == "best-best" or n not in specs or n not in ranking:
            raise ValueError(f"{n}: expected an ensemble confirmed on A and B")
        for model in specs[n]["order"]:
            if model in {"cat_multi", "cat_yeti"}:
                continue
            block, kind = model.split("_", 1)
            if block not in STUDY["blocks"] or kind not in {"cat_multi", "cat_yeti"}:
                raise ValueError("Unknown component")
            components.add((block, "cat-classifier" if kind == "cat_multi" else "yeti"))
    result = {
        "formed_at": datetime.now().astimezone().isoformat(),
        "basis_sha256": digest(report),
        "components": [list(c) for c in sorted(components)],
        "ensembles": {n: specs[n] for n in names},
        "development": {n: ranking[n] for n in names},
    }
    with Path(out).open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--out", type=Path, default=Path("artifacts/features-01/control-plan.json"))
    a = p.parse_args()
    freeze(a.names, a.out)
