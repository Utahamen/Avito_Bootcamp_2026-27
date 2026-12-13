"""Fit only new leaves and reuse verified, read-only submission-05 release predictions."""

from copy import deepcopy
from pathlib import Path

from ltr.optuna_protocol import save_yaml
from ltr.release import locked, make_plan, prepared, run_models, verify_or_package, write_results
from ltr.release_config import WINDOWS, load_release
from ltr.release_worker import content_key, verified_artifact
from ltr.runtime import configure_values, digest

from .models import CANDIDATES
from .protocol import check_neural, frozen, read, settings

ORIGINAL = {"classifier-s42": "cat-classifier-base", "yeti-s42": "yeti-base"}


def release_yaml(name, out):
    cfg, baseline = settings()
    plan = frozen()
    spec = deepcopy(plan["specs"][name])
    from .protocol import ROOT

    control = read(ROOT / "reports" / "control.json")
    if control["specs"].get(name) != spec:
        raise ValueError("The shortlisted candidate must be scored on Control")
    comp = {}
    params = {}
    for leaf in spec["order"]:
        if leaf not in CANDIDATES:
            parent = ORIGINAL[leaf]
            comp[leaf] = deepcopy(baseline["components"][parent])
            params[leaf] = baseline["final_fit"]["parameters"][parent]
        else:
            comp[leaf] = deepcopy(baseline["components"]["cat-classifier-base"])
            comp[leaf].update(model="cat_reg", ltr03=leaf, source={"experiment": "EXP-LTR-03"})
            params[leaf] = cfg["residual" if leaf == "residual" else "neural"]
    spec["source"] = {
        "experiment": "EXP-LTR-03",
        "control_plan_sha256": digest(ROOT / "control-plan.json"),
    }
    baseline.update(
        components=comp,
        candidates={name: spec},
        fingerprint_scope="recursive",
        final_fit={
            "policy": "Days 0–4 with verified submission-05 baseline components.",
            "parameters": params,
        },
    )
    if out.exists():
        raise ValueError("Choose a new release YAML path")
    save_yaml(out, baseline)
    load_release(out)
    print(out)


def verified_reuse(cfg, active, train_hashes, test, *, source=None):
    """Call only during explicit final inference. Prior artifacts remain read-only."""
    import polars as pl

    from ltr.ensemble import KEY, align, blend

    if source is None:
        study, baseline = settings()
        source = {
            "root": study["final_baseline"],
            "candidate": "features-01",
            "config": study["release"],
            "packed_sha256": study["baseline_submission_sha256"],
            "aliases": ORIGINAL,
            "label": "submission-05",
        }
    else:
        baseline = load_release(source["config"])
    old = Path(source["root"])
    plan = read(old / "plan.json")
    name = source["candidate"]
    result = read(old / "candidates" / f"{name}.json")
    lineage = read(old / "submissions" / name / "manifest.json")
    test_path, test_hash = test
    config_hash = digest(Path(source["config"]))
    expected = baseline["candidates"][name]
    if (
        result["config_sha256"] != config_hash
        or plan["config_sha256"] != config_hash
        or plan["config"] != baseline
        or result["specification"] != expected
        or train_hashes != result["train_hashes"]
        or train_hashes != plan["train_hashes"]
        or result["windows"] != list(WINDOWS["final"][:2])
        or result["mode"] != "final"
        or lineage["submission_top10_sha256"] != source["packed_sha256"]
        or lineage["lineage"]["test_hashes"] != test_hash
        or lineage["lineage"]["ensemble_score_sha256"] != result["sha256"]
        or lineage["lineage"]["config_sha256"] != config_hash
        or digest(old / "candidates" / f"{name}-scores.parquet") != result["sha256"]
    ):
        raise ValueError(f"{source['label']} candidate provenance differs from the requested data")
    truth = pl.read_parquet(test_path, columns=KEY).sort(KEY)
    output = {}
    frames = {}
    for alias, parent in source["aliases"].items():
        ref = result["components"][parent]
        ident = ref["fit_identity"]
        comp = baseline["components"][parent] | {
            "parameters": baseline["final_fit"]["parameters"][parent]
        }
        expected_fit = {
            "train_days": WINDOWS["final"][0],
            "train_sha256": train_hashes["parquet_sha256"],
            "raw_train_sha256": train_hashes["raw_sha256"],
            "threads": baseline["threads"],
            "model": {k: v for k, v in comp.items() if k not in {"score", "source"}},
            "code_sha256": plan["code_sha256"],
            "libraries": plan["libraries"],
        }
        if ident != expected_fit or ref["definition"] != comp:
            raise ValueError(f"{source['label']} model definition differs")
        folder = old / "components" / content_key(ident)
        fit = verified_artifact(folder, "fit.json", "model.joblib", ident)
        base_pid = {
            "days": WINDOWS["final"][1],
            "data_sha256": test_hash["parquet_sha256"],
            "raw_sha256": test_hash["raw_sha256"],
            "score": comp["score"],
        }
        key = "predict-" + content_key(base_pid)[:24]
        if fit != ref["fit"]:
            raise ValueError(f"{source['label']} fitted model does not match the candidate")
        pred = verified_artifact(
            folder, key + ".json", key + ".parquet", base_pid | {"model_sha256": fit["sha256"]}
        )
        if pred != ref["prediction"]:
            raise ValueError(f"{source['label']} prediction does not match the candidate")
        frames[parent] = pl.read_parquet(folder / (key + ".parquet"))
        if alias in active:
            requested = cfg["components"][alias] | {
                "parameters": cfg["final_fit"]["parameters"][alias]
            }
            if requested != comp:
                raise ValueError("The requested reused leaf has different semantics")
            output[alias] = {
                "directory": folder,
                "job": {"component": comp, "fit_identity": ident, "prediction_name": key},
                "fit": fit,
                "prediction": pred,
                "provenance": {"source": source["label"], "candidate_sha256": result["sha256"]},
            }
    aligned = align(frames, target=False)
    historical = pl.read_parquet(old / "candidates" / f"{name}-scores.parquet").sort(KEY)
    rebuilt = aligned.select(KEY).with_columns(pl.Series("score", blend(aligned, expected)))
    if not aligned.select(KEY).equals(truth) or not rebuilt.equals(historical):
        raise ValueError(f"{source['label']} sizes, keys or ensemble scores differ")
    return output


def final(action, config, out, name):
    cfg = load_release(config)
    spec = cfg["candidates"][name]
    names = [k for k in spec["order"] if k in CANDIDATES]
    if not names or set(spec["order"]) - set(names) - set(ORIGINAL):
        raise ValueError("Expected new candidates with optional submission-05 leaves")
    if action in ("fit", "infer") and any(k != "residual" for k in names):
        check_neural()
    _, peak = configure_values(
        {"threads": cfg["threads"], "memory_bytes": int(cfg["memory_limit_gb"] * 1e9)}
    )
    root = out.resolve() / "final"
    from .protocol import ROOT

    with locked(ROOT / "gpu.lock"), locked(out / "release.lock"):
        plan = make_plan(cfg, config, root, "final", write=action == "fit")
        if action == "fit":
            run_models(cfg, plan, root, "final", names, fit=True)
        elif action == "infer":
            test = prepared(cfg, "test")
            reused = (
                verified_reuse(cfg, spec["order"], plan["train_hashes"], test)
                if set(ORIGINAL) & set(spec["order"])
                else {}
            )
            new = run_models(cfg, plan, root, "final", names, data=test)
            write_results(cfg, plan, root, "final", [name], new | reused, peak)
        else:
            verify_or_package(cfg, plan, root, name, action)
