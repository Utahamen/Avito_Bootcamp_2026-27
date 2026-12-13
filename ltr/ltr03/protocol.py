"""Time folds, fixed budgets and resumable Experiment Runner jobs."""

import math
from pathlib import Path
from time import monotonic

import yaml

from ltr.ens03.sources import mlflow_record
from ltr.experiment import code_identity, fingerprint, run_combination, runtime
from ltr.experiment_config import FOLDS
from ltr.ltr02.protocol import WINDOW, read, source_hash
from ltr.optuna_protocol import FRACTIONS
from ltr.release import locked, prepared
from ltr.release_config import load_release
from ltr.runtime import digest

from .models import CANDIDATES

ROOT = Path("artifacts/ltr-03")
CONFIG = Path("configs/ltr-03/protocol.yaml")
TORCH_LOCK = CONFIG.parent / "torch/uv.lock"
REQUIRED_TORCH = "2.9.1+cu126"


def settings():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return cfg, load_release(cfg["release"])


def validate_adapter(component, params):
    name = component["ltr03"]
    if (
        name not in CANDIDATES
        or component["model"] != "cat_reg"
        or component.get("objective")
        or component.get("ranking_loss")
    ):
        raise ValueError("Invalid EXP-LTR-03 component")
    if name == "residual":
        return
    if set(params) != {"epochs", "learning_rate", "batch_rows", "batch_searches", "max_pairs"}:
        raise ValueError("Invalid neural hyperparameters")
    if not 0 < params["learning_rate"] <= 1 or any(
        type(params[k]) is not int or params[k] <= 0 for k in params if k != "learning_rate"
    ):
        raise ValueError("Invalid neural training budget")


def check_neural():
    import torch

    if torch.__version__ != REQUIRED_TORCH or not torch.cuda.is_available():
        raise ValueError(f"Expected CUDA PyTorch {REQUIRED_TORCH}")


def frozen():
    path = ROOT / "control-plan.json"
    plan = read(path)
    source = ROOT / "reports" / "selection.json"
    if digest(source) != plan["basis_sha256"]:
        raise ValueError("The frozen development report differs")
    specs = read(source)["specs"]
    if not plan["specs"] or any(specs[k] != v for k, v in plan["specs"].items()):
        raise ValueError("The shortlist differs from Confirm")
    return plan


def variants(phase, names):
    if phase == "screening":
        return names or list(CANDIDATES)
    if phase == "control":
        if names:
            raise ValueError("Control uses the frozen shortlist")
        return sorted(
            {k for spec in frozen()["specs"].values() for k in spec["order"] if k in CANDIDATES}
        )
    if not 1 <= len(names) <= 2:
        raise ValueError("Select one or two candidates for this stage")
    return names


def job_specs(phase, names, cfg, release):
    chosen = variants(phase, names)
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(CANDIDATES):
        raise ValueError("Unknown or duplicate candidate")
    windows = {"control": WINDOW} if phase == "control" else FOLDS
    base = release["components"]["cat-classifier-base"]
    for name in chosen:
        params = cfg["residual" if name == "residual" else "neural"]
        validate_adapter({"ltr03": name, "model": "cat_reg"}, params)
        config = {
            "id": f"ltr03-{phase}-{name}",
            "ltr03": name,
            "features": base["features"],
            "columns": base["columns"],
            "nlp": base["nlp"],
            "seed": cfg["seed"],
            "threads": cfg["threads"],
            "cache": {"directory": release["parquet"], "features": True},
            "early_stopping": {"enabled": False, "patience": 50, "inner_fraction": 0.1},
            "resources": {"memory_limit_gb": cfg["memory_limit_gb"]},
        }
        rt = runtime(config) | {"experiment": "search-ltr-03"}
        rt["screen"]["folds"] = windows
        for fold in windows:
            yield (
                config,
                rt,
                {
                    "model": name,
                    "fold": fold,
                    "fraction": FRACTIONS[phase],
                    "variant": 1,
                    "parameters": params,
                },
            )


def verify(directory, result, job_id):
    job = read(directory / "job.json")
    if (
        result["status"] != "FINISHED"
        or result["identity"] != job_id
        or job["identity"] != job_id
        or fingerprint(job["config"]) != job_id["config_sha256"]
        or any(result[k] != v for k, v in job["combination"].items())
        or result["columns"] != job["config"]["columns"]
        or result["effective"]["task_type"] != "GPU"
    ):
        raise ValueError(f"Run identity mismatch: {directory}")
    for filename, key in (
        ("predictions.parquet", "prediction_sha256"),
        ("groups.parquet", "groups_sha256"),
        ("model.joblib", "model_sha256"),
    ):
        if digest(directory / filename) != result[key]:
            raise ValueError(f"Artifact checksum mismatch: {filename}")
    if read(mlflow_record(Path.cwd(), result["run_id"]) / "result.json") != result:
        raise ValueError("MLflow provenance mismatch")
    return job


def run(phase, names, dry, minutes):
    cfg, release = settings()
    jobs = list(job_specs(phase, names, cfg, release))
    if dry:
        for config, rt, row in jobs:
            print(row, rt["screen"]["folds"][row["fold"]], len(config["columns"]), "features")
        print(f"Planned: {len(jobs)}")
        return
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Use a positive time budget")
    if any(row["model"] != "residual" for _, _, row in jobs):
        check_neural()
    _, hashes = prepared(release, "train")
    src = [CONFIG, Path(cfg["release"]), TORCH_LOCK, TORCH_LOCK.with_name("pyproject.toml")]
    identity = code_identity() | {
        "code_sha256": source_hash(src),
        "data_sha256": hashes["parquet_sha256"],
        "raw_sha256": hashes["raw_sha256"],
    }
    if phase == "control":
        identity["control_plan_sha256"] = digest(ROOT / "control-plan.json")
    deadline = monotonic() + minutes * 60
    with locked(ROOT / "gpu.lock"):
        for config, rt, row in jobs:
            job_id = identity | {"config_sha256": fingerprint(config)}
            key = fingerprint([job_id, row, rt["screen"]["folds"]])
            directory = ROOT / "runs" / phase / row["model"] / row["fold"] / key
            left = deadline - monotonic()
            if left <= 0:
                raise TimeoutError("Stage time budget exhausted")
            previous = directory / "result.json"
            if previous.is_file() and (result := read(previous))["status"] == "FINISHED":
                verify(directory, result, job_id)
                print("SKIP", row["model"], row["fold"], result["run_id"])
                continue
            result = run_combination(
                directory, row, None, job_id, config, rt, resume=True, timeout=left
            )
            verify(directory, result, job_id)
