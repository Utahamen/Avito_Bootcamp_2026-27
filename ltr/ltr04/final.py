"""Generate and execute a frozen release with read-only prediction reuse."""

from copy import deepcopy
from pathlib import Path

from ltr.ltr03 import protocol as earlier
from ltr.ltr03.final import verified_reuse
from ltr.optuna_protocol import save_yaml
from ltr.release import locked, make_plan, prepared, run_models, verify_or_package, write_results
from ltr.release_config import load_release
from ltr.runtime import configure_values, digest

from .fusion import ARCHIVED, CANDIDATES
from .protocol import ROOT, control_plan, definition, read, settings

TRAINABLE = set(CANDIDATES) | set(ARCHIVED)


def sources(cfg):
    return [
        cfg["submission_05"]
        | {
            "config": cfg["release"],
            "label": "submission-05",
            "aliases": {"classifier-s42": "cat-classifier-base", "yeti-s42": "yeti-base"},
        },
        cfg["submission_06"]
        | {
            "config": cfg["seed_release"],
            "label": "submission-06",
            "aliases": {
                k: k for k in ("classifier-s42", "classifier-s123", "classifier-s2026", "yeti-s42")
            },
            "active": {"classifier-s123", "classifier-s2026"},
        },
        cfg["submission_04"]
        | {
            "config": cfg["gpu_release"],
            "label": "submission-04",
            "aliases": {"gpu-classifier": "cat-classifier", "gpu-yeti": "yeti"},
        },
    ]


def definitions(names, cfg, baseline):
    comps = {}
    params = {}
    for source in sources(cfg):
        active = source.get("active", set(source["aliases"])) & set(names)
        if active:
            old = load_release(source["config"])
            for name in sorted(active):
                parent = source["aliases"][name]
                comps[name] = deepcopy(old["components"][parent])
                params[name] = deepcopy(old["final_fit"]["parameters"][parent])
    for name in names:
        if name in CANDIDATES:
            comps[name], params[name] = definition(name, cfg, baseline)
        elif name in ARCHIVED:
            old, _ = earlier.settings()
            comps[name] = baseline["components"]["cat-classifier-base"] | {
                "model": "cat_reg",
                "ltr03": name,
                "source": {"experiment": "EXP-LTR-03"},
            }
            params[name] = old["residual" if name == "residual" else "neural"]
    if set(comps) != set(names):
        raise ValueError("Unknown frozen release component")
    return comps, params


def release_yaml(name, out):
    cfg, baseline = settings()
    plan = control_plan()
    spec = deepcopy(plan["specs"][name])
    report = read(ROOT / "reports" / "control.json")
    if report["specs"].get(name) != spec:
        raise ValueError("Frozen candidate must be scored on Control")
    comp, params = definitions(spec["order"], cfg, baseline)
    spec["source"] = {
        "experiment": "EXP-LTR-04",
        "control_plan_sha256": digest(ROOT / "control-plan.json"),
    }
    config = baseline | {
        "components": comp,
        "candidates": {name: spec},
        "fingerprint_scope": "recursive",
        "final_fit": {
            "parameters": params,
            "policy": "Days 0–4 for new components. Verified release reuse.",
        },
    }
    if out.exists():
        raise ValueError("Choose a new release YAML path")
    save_yaml(out, config)
    load_release(out)
    print(out)


def final(action, config, out, name):
    study, baseline = settings()
    cfg = load_release(config)
    spec = cfg["candidates"][name]
    plan04 = control_plan()
    comps, params = definitions(spec["order"], study, baseline)
    if (
        {k: v for k, v in spec.items() if k != "source"} != plan04["specs"][name]
        or spec["source"]["control_plan_sha256"] != digest(ROOT / "control-plan.json")
        or comps != cfg["components"]
        or params != cfg["final_fit"]["parameters"]
    ):
        raise ValueError("Release differs from the frozen development candidate")
    names = [k for k in spec["order"] if k in TRAINABLE]
    if action in ("fit", "infer") and "lambdarank" in names:
        earlier.check_neural()
    _, peak = configure_values(
        {"threads": cfg["threads"], "memory_bytes": int(cfg["memory_limit_gb"] * 1e9)}
    )
    root = out.resolve() / "final"
    if any(root.is_relative_to(Path(s["root"]).resolve().parent) for s in sources(study)):
        raise ValueError("Choose a new release output directory")
    with locked(ROOT / "gpu.lock"), locked(out / "release.lock"):
        plan = make_plan(cfg, config, root, "final", write=action == "fit")
        if action == "fit":
            run_models(cfg, plan, root, "final", names, fit=True)
        elif action == "infer":
            test = prepared(cfg, "test")
            reused = {}
            for source in sources(study):
                active = source.get("active", set(source["aliases"])) & set(spec["order"])
                if active:
                    reused.update(
                        verified_reuse(cfg, active, plan["train_hashes"], test, source=source)
                    )
            if set(reused) | set(names) != set(spec["order"]):
                raise ValueError("Unverified final component")
            new = run_models(cfg, plan, root, "final", names, data=test)
            write_results(cfg, plan, root, "final", [name], new | reused, peak)
        else:
            verify_or_package(cfg, plan, root, name, action)
