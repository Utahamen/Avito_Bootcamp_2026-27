"""Resume fixed-budget screening and enforce a pre-Control shortlist."""

import math
from pathlib import Path
from time import monotonic

import yaml

from ltr.catboost_device import matching_parameters
from ltr.ens03.sources import mlflow_record
from ltr.experiment import code_identity, fingerprint, run_combination, runtime
from ltr.experiment_config import load
from ltr.ltr02.protocol import WINDOW, read, source_hash
from ltr.optuna_protocol import fold_parameters, runner_yaml, save_yaml
from ltr.release import locked, prepared
from ltr.release_config import load_release
from ltr.runtime import digest

from .fusion import CANDIDATES

ROOT = Path("artifacts/ltr-04")
CONFIG = Path("configs/ltr-04/protocol.yaml")


def settings():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return cfg, load_release(cfg["release"])


def definition(name, cfg, release):
    if name not in CANDIDATES:
        raise ValueError("Unknown LTR-04 candidate")
    parent = "yeti-base" if name == "xendcg-compact" else "cat-classifier-base"
    base = release["components"][parent]
    spec = base | {"source": {"experiment": "EXP-LTR-04"}}
    if name == "classifier-no-location":
        spec |= {
            "exclude_columns": ["location_id"],
            "columns": [c for c in base["columns"] if c != "location_id"],
        }
        return spec, release["final_fit"]["parameters"][parent].copy()
    spec |= {"model": "lgb_xendcg", "raw_rank_labels": True}
    return spec, cfg["xendcg"].copy()


def control_plan():
    plan = read(ROOT / "control-plan.json")
    basis = ROOT / "reports" / "selection.json"
    if digest(basis) != plan["basis_sha256"]:
        raise ValueError("Frozen A/B report changed")
    # JSON object order is relevant for reporting, but leaf order is fixed by the spec.
    specs = read(basis)["specs"]
    if not 1 <= len(plan["specs"]) <= 3 or any(specs[n] != s for n, s in plan["specs"].items()):
        raise ValueError("Invalid frozen shortlist")
    return plan


def chosen(phase, names):
    if phase == "screening":
        return names or list(CANDIDATES)
    if phase == "control":
        if names:
            raise ValueError("Control uses the frozen shortlist")
        return sorted(
            {n for s in control_plan()["specs"].values() for n in s["order"] if n in CANDIDATES}
        )
    if not 1 <= len(names) <= 2:
        raise ValueError("Choose one or two new candidates")
    return names


def job_specs(phase, names, cfg, release, *, persist=False):
    selected = chosen(phase, names)
    if set(selected) - set(CANDIDATES) or len(set(selected)) != len(selected):
        raise ValueError("Unknown or duplicate candidate")
    for name in selected:
        spec, params = definition(name, cfg, release)
        model = spec["model"]
        device = {k: params.pop(k) for k in ("task_type", "devices", "gpu_ram_part") if k in params}
        if device:
            params["iterations_B"] = params.pop("iterations")
        source = Path(release["parquet"]) / "train.parquet"
        # Use the same defaults and cohorts as the proven runner, including feature-cache keys.
        raw = runner_yaml(
            {
                "seed": 42,
                "threads": 4,
                "memory_limit_gb": 24,
                **({"device": device} if device else {}),
            },
            model,
            spec,
            params,
            phase,
            source.as_posix(),
        )
        if not device:
            raw["models"] = {model: {"params": params}}
        else:
            assert raw["models"][model]["by_fold"] == fold_parameters(model, params)
        raw["id"] = f"ltr04-{phase}-{name}"
        raw["save"]["weights"] = True
        # The frozen input is represented by the checked job.json for each worker.
        path = ROOT / "configs" / f"{raw['id']}.yaml"
        if persist:
            save_yaml(path, raw)
            config, rows = load(path)
        else:
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=ROOT if ROOT.exists() else None) as temp:
                draft = Path(temp) / "config.yaml"
                save_yaml(draft, raw)
                config, rows = load(draft)
        config.update({k: spec[k] for k in ("exclude_columns", "raw_rank_labels") if k in spec})
        rt = runtime(config) | {"ltr04": True, "experiment": "search-ltr-04"}
        if phase == "control":
            rt["screen"]["folds"] = {"control": WINDOW}
            rows = [r | {"fold": "control"} for r in rows if r["fold"] == "B"]
        for row in rows:
            yield config, rt, row | {"candidate": name, "feature_count": len(spec["columns"])}


def verify(path, result, identity):
    job = read(path / "job.json")
    conf = job["config"]
    row = job["combination"]
    actual = result["effective_model_parameters"]
    wanted = row["parameters"].copy()
    if row["model"] == "lgb_xendcg":
        wanted["n_estimators"] = wanted.pop("iterations")
        wanted.update(objective="rank_xendcg", device_type="cpu", n_jobs=4, random_state=42)
    else:
        wanted.update(conf["device"], loss_function="MultiClass", random_seed=42)
    cfg, release = settings()
    spec, _ = definition(row["candidate"], cfg, release)
    if (
        result["status"] != "FINISHED"
        or result["identity"] != identity
        or job["identity"] != identity
        or fingerprint(conf) != identity["config_sha256"]
        or any(result[k] != v for k, v in row.items())
        or result["feature_columns"] != spec["columns"]
        or not matching_parameters(actual, wanted)
    ):
        raise ValueError(f"Unverified LTR-04 job: {path}")
    for filename, key in (
        ("predictions.parquet", "prediction_sha256"),
        ("groups.parquet", "groups_sha256"),
        ("model.joblib", "model_sha256"),
    ):
        if digest(path / filename) != result[key]:
            raise ValueError(f"Artifact checksum mismatch: {filename}")
    if read(mlflow_record(Path.cwd(), result["run_id"]) / "result.json") != result:
        raise ValueError("MLflow job changed")
    return job


def run(phase, names, dry, minutes):
    cfg, release = settings()
    if dry:
        jobs = list(job_specs(phase, names, cfg, release))
        for _, rt, row in jobs:
            print(row, rt["screen"]["folds"][row["fold"]])
        print(f"Planned: {len(jobs)}")
        return
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Expected a positive time budget")
    _, hashes = prepared(release, "train")
    identity = code_identity() | {
        "code_sha256": source_hash([CONFIG, Path(cfg["release"])]),
        "data_sha256": hashes["parquet_sha256"],
        "raw_sha256": hashes["raw_sha256"],
    }
    if phase == "control":
        identity["control_plan_sha256"] = digest(ROOT / "control-plan.json")
    deadline = monotonic() + minutes * 60
    with locked(ROOT / "gpu.lock"):
        if phase in ("promotion", "confirm"):
            earlier = {p.name for p in (ROOT / "runs" / phase).glob("*")}
            if len(earlier | set(chosen(phase, names))) > 2:
                raise ValueError("Select at most two models across the entire stage")
        for conf, rt, row in job_specs(phase, names, cfg, release, persist=True):
            job_id = identity | {"config_sha256": fingerprint(conf)}
            key = fingerprint([job_id, row, rt["screen"]["folds"]])
            path = ROOT / "runs" / phase / row["candidate"] / row["fold"] / key
            left = deadline - monotonic()
            if left <= 0:
                raise TimeoutError("Stage time budget exhausted")
            previous = path / "result.json"
            if previous.is_file() and (result := read(previous))["status"] == "FINISHED":
                verify(path, result, job_id)
                print("SKIP", row["candidate"], row["fold"])
                continue
            result = run_combination(path, row, None, job_id, conf, rt, resume=True, timeout=left)
            verify(path, result, job_id)
