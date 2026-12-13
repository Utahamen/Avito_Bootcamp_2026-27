"""Build a release YAML from a development-frozen ensemble and confirmed model states."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import yaml

from ltr.release_config import load_release
from ltr.runtime import digest


def build(name, out):
    from .analysis import directory
    from .run import OUT, STUDY

    plan = OUT / "control-plan.json"
    frozen = json.loads(plan.read_bytes())
    spec = deepcopy(frozen["ensembles"][name])
    path = Path(STUDY["release"])
    release = load_release(path)
    original = release["components"]
    params = release["final_fit"]["parameters"]
    mapping = {}
    components = {}
    parameters = {}
    for key in spec["order"]:
        block, model = key.split("_", 1) if not key.startswith("cat_") else ("", key)
        parent = "cat-classifier" if model == "cat_multi" else "yeti"
        comp = deepcopy(original[parent])
        component_id = parent
        if block:
            component_id = parent + "-" + block
            comp["features"] += STUDY["blocks"][block]
            comp["source"] = {}
            for fold in ("A", "B"):
                rec = json.loads((OUT / "confirm" / block / model / f"{fold}.json").read_bytes())
                run = json.loads((directory(rec) / "result.json").read_bytes())
                if fold == "B" and comp["columns"] != run["feature_columns"]:
                    raise ValueError("Inconsistent A/B schema")
                comp["columns"] = run["feature_columns"]
                comp["source"][fold] = run["run_id"]
        mapping[key] = component_id
        components[component_id] = comp
        parameters[component_id] = params[parent]
    spec["order"] = [mapping[k] for k in spec["order"]]
    spec["source"] = {
        "experiment": "EXP-F4-F6-NLP",
        "frozen_plan_sha256": digest(plan),
        "development_spec": name,
    }
    release.update(
        components=components,
        candidates={"features-01": spec},
        final_fit={
            "parameters": parameters,
            "policy": "Fixed optimized GPU fits on days 0–4. Research candidate.",
        },
    )
    with out.open("x", encoding="utf-8") as f:
        yaml.safe_dump(release, f, allow_unicode=True, sort_keys=False)
    load_release(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.name, a.out)
