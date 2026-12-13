"""Immutable search protocol and Experiment Runner fold adapter."""

import math
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic

import yaml

from .catboost_device import device_options, matching_parameters
from .experiment import ROOT, fingerprint, run_combination, runtime
from .experiment_config import FOLDS, UniqueLoader, keys, load, number
from .release_config import WINDOWS, load_release

MODELS = {"cat_multi": ("cat-classifier", 229), "cat_yeti": ("yeti", 148)}
FRACTIONS = {"screening": 0.30, "promotion": 0.50, "confirm": 1.0, "control": 1.0, "smoke": 0.30}
SMOKE = {"train_searches": 350, "validation_searches": 500, "iterations": 4}
BASE = {"depth": 6, "learning_rate": 0.1, "random_strength": 1.0}


class FoldFailed(RuntimeError):
    """The trial cannot be scored because a worker failed or exhausted its budget."""


def config(path):
    names = (
        "name",
        "release_config",
        "seed",
        "threads",
        "memory_limit_gb",
        "startup_trials",
        "screening_trials",
        "promotion_candidates",
        "confirm_candidates",
        "timeouts_seconds",
    )
    cfg = keys(
        yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader),
        (*names, "device"),
        "Optuna",
    )
    from .experiment_config import ID

    if (
        not set(names) <= set(cfg)
        or not isinstance(cfg["name"], str)
        or not ID.fullmatch(cfg["name"])
    ):
        raise ValueError("Invalid or incomplete Optuna config")
    cfg["device"] = device_options(cfg.get("device", {}))
    max_trials = 100 if cfg["device"]["task_type"] == "GPU" else 20
    if (cfg["seed"], cfg["threads"]) != (42, 4):
        raise ValueError("Use seed 42 and four threads")
    for field, a, b in (
        ("memory_limit_gb", 1, 24),
        ("startup_trials", 1, 20),
        ("screening_trials", 1, max_trials),
        ("promotion_candidates", 1, 5),
        ("confirm_candidates", 2, 3),
    ):
        number(cfg[field], a, b, field, integer=True)
    timeouts = keys(cfg["timeouts_seconds"], FRACTIONS, "timeouts_seconds")
    if set(timeouts) != set(FRACTIONS):
        raise ValueError("Set a time budget for each phase")
    for phase, value in timeouts.items():
        number(value, 1, 31_536_000, phase, integer=True)
    return cfg


def model_specs(path):
    cfg = load_release(path)
    specs = {}
    for model, (name, count) in MODELS.items():
        spec = cfg["components"][name]
        order = ["F0", "F1", "F5", "F7"] + (["F2", "F3"] if model == "cat_multi" else [])
        if (
            spec["model"] != model
            or spec["features"] != order
            or len(spec["columns"]) != count
            or spec["objective"] is not None
            or spec["seed"] != 42
            or spec["score"] != {}
        ):
            raise ValueError(f"{model}: baseline model definition differs from the protocol")
        specs[model] = spec
    return specs


def baseline(model):
    return BASE | (
        {"l2_leaf_reg": 3.0, "iterations_B": 400}
        if model == "cat_multi"
        else {"l2_leaf_reg": 0.0, "iterations": 80}
    )


def suggest(trial, model):
    common = {
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.20, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 3.0),
    }
    if model == "cat_multi":
        return common | {"iterations_B": trial.suggest_int("iterations_B", 200, 600, step=100)}
    return common | {"iterations": trial.suggest_int("iterations", 40, 240, step=40)}


def fold_parameters(model, params):
    fields = {k: v for k, v in params.items() if not k.startswith("iterations")}
    if model == "cat_multi":
        b = params["iterations_B"]
        return {f: fields | {"iterations": n} for f, n in {"A": b // 2, "B": b}.items()}
    return {f: fields | {"iterations": params["iterations"]} for f in FOLDS}


def runner_yaml(cfg, model, spec, params, phase, source):
    return {
        "id": f"opt-{model}-{phase}",
        "title": f"EXP-OPT-01 {model} {phase}",
        "hypothesis": "Improve A/B temporal NDCG with fixed baseline features.",
        "seed": cfg["seed"],
        "threads": cfg["threads"],
        "features": spec["features"],
        "nlp": spec["nlp"],
        "fractions": [FRACTIONS[phase]],
        "resources": {"memory_limit_gb": cfg["memory_limit_gb"]},
        "save": {"predictions": True, "weights": False},
        "cache": {"directory": Path(source).parent.as_posix(), "features": True, "verify": True},
        "models": {model: {"by_fold": fold_parameters(model, params)}},
        **({"device": cfg["device"]} if "device" in cfg else {}),
    }


def save_yaml(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(value, allow_unicode=True, sort_keys=False)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def fit_folds(
    cfg,
    spec,
    identity,
    model,
    params,
    phase,
    folder,
    deadline,
    on_fold,
    *,
    variant=None,
    subset=None,
    fraction=None,
):
    raw = runner_yaml(cfg, model, spec, params, phase, identity["parquet"])
    if variant is not None:
        raw["id"] = f"gpu-{model}-{variant}"
    if fraction is not None:
        raw["fractions"] = [fraction]
    target = folder / "runner-configs" / f"{fingerprint(raw)[:24]}.yaml"
    save_yaml(target, raw)
    run_cfg, matrix = load(target)
    if subset is not None:
        matrix = [row for row in matrix if row["fold"] in subset]
    rt = runtime(run_cfg) | {"optuna_protocol": True}
    if phase == "smoke":
        rt["smoke"] = SMOKE
    if phase == "control":
        train, valid, _ = WINDOWS["control"]
        rt["screen"]["folds"] = {"control": {"train_days": train, "validation_day": valid[0]}}
        matrix = [next(row for row in matrix if row["fold"] == "B") | {"fold": "control"}]

    results = {}
    for row in matrix:
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutExpired(model, 0)
        job_id = {k: identity[k] for k in ("data_sha256", "raw_sha256", "code_sha256")}
        job_id |= {
            "git_commit": identity["git_commit"],
            "config_sha256": fingerprint(run_cfg),
            "baseline_run_id": None,
        }
        key = fingerprint([job_id, row, rt["screen"]["folds"], rt.get("smoke")])
        directory = ROOT / run_cfg["id"] / key
        try:
            result = run_combination(
                directory, row, None, job_id, run_cfg, rt, resume=True, timeout=left
            )
        except (TimeoutExpired, KeyboardInterrupt):
            path = directory / "result.json"
            if path.exists():
                import json

                aborted = json.loads(path.read_text(encoding="utf-8"))
                on_fold(row["fold"], {"run_id": aborted.get("run_id"), "status": aborted["status"]})
            raise
        if result["status"] != "FINISHED":
            on_fold(
                row["fold"],
                {
                    k: result[k]
                    for k in (
                        "run_id",
                        "status",
                        "failure_kind",
                        "error",
                        "gpu_telemetry",
                        "peak_bytes",
                    )
                    if k in result
                },
            )
            raise FoldFailed(f"{model}/{row['fold']} worker ended with {result['status']}")
        if (
            result["identity"] != job_id
            or any(result[k] != v for k, v in row.items())
            or result["feature_columns"] != spec["columns"]
            or result.get("objective") is not None
        ):
            raise ValueError(f"Incompatible worker result in {directory}")
        if not all((directory / f"{kind}.parquet").is_file() for kind in ("groups", "predictions")):
            raise ValueError(f"Finished worker artifacts are missing in {directory}")
        metrics = result["metrics"]
        counts = result["params"]
        actual = result["effective_model_parameters"]
        expected = row["parameters"] | {"iterations": metrics["iterations"]} | cfg.get("device", {})
        if not matching_parameters(actual, expected):
            raise ValueError(f"CatBoost fitted parameters differ on {row['fold']}")
        trial_fold = {
            "run_id": result["run_id"],
            "status": "FINISHED",
            "runner_key": key,
            "runner_experiment": run_cfg["id"],
            "runner_config": target.relative_to(folder).as_posix(),
            "parameters": row["parameters"],
            "cohort_sha256": result["cohort_sha256"],
            "effective_model_parameters": actual,
            "worker_wall_seconds": metrics["worker_wall_seconds"],
            "gpu_telemetry": result.get("gpu_telemetry"),
            "train_sha256": result["train_searches_sha256"],
            "train_searches": counts["train_searches"],
            "validation_searches": counts["valid_searches"],
            **{
                k: metrics[k]
                for k in (
                    "ndcg",
                    "contact_ndcg",
                    "no_contact_ndcg",
                    "positive_searches",
                    "contact_searches",
                    "fit_seconds",
                    "peak_bytes",
                    "iterations",
                )
            },
        }
        results[row["fold"]] = trial_fold
        on_fold(row["fold"], trial_fold)
    return results


def aggregate(folds):
    if set(folds) != set(FOLDS) or any(row["status"] != "FINISHED" for row in folds.values()):
        raise FoldFailed("Objective requires two finished compatible A/B folds")

    def weighted(metric, counts):
        values = [(row[metric], n) for row, n in zip(folds.values(), counts, strict=True) if n]
        if not values:
            return None
        result = sum(value * count for value, count in values) / sum(count for _, count in values)
        if not math.isfinite(result):
            raise ValueError(f"Nonfinite {metric}")
        return result

    eligible = [r["positive_searches"] for r in folds.values()]
    contacts = [r["contact_searches"] for r in folds.values()]
    return {
        "ndcg": weighted("ndcg", eligible),
        "contact_ndcg": weighted("contact_ndcg", contacts),
        "no_contact_ndcg": weighted(
            "no_contact_ndcg", [a - b for a, b in zip(eligible, contacts, strict=True)]
        ),
        "positive_searches": sum(eligible),
        "contact_searches": sum(contacts),
        "fit_seconds": sum(r["fit_seconds"] for r in folds.values()),
        "peak_bytes": max(r["peak_bytes"] for r in folds.values()),
    }
