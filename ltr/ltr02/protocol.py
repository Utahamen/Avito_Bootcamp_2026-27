"""Generate and run the fixed EXP-LTR-02 matrix using the existing Experiment Runner."""

import json
import math
from pathlib import Path

import yaml

from ltr.experiment import code_identity, fingerprint, run_combination, runtime
from ltr.experiment_config import FOLDS, UniqueLoader, load
from ltr.optuna_protocol import FRACTIONS, fold_parameters, runner_yaml, save_yaml
from ltr.release import locked, prepared
from ltr.release_config import WINDOWS, load_release
from ltr.runtime import digest

ROOT = Path("artifacts/ltr-02")
CONFIG = Path("configs/ltr-02/protocol.yaml")
COMPONENTS = {"classifier": "cat-classifier-base", "yeti": "yeti-base"}
WINDOW = dict(
    zip(
        ("train_days", "validation_day"),
        (WINDOWS["control"][0], WINDOWS["control"][1][0]),
        strict=True,
    )
)
DEVICE_FIELDS = ("task_type", "devices", "gpu_ram_part")


def source_hash(configs):
    paths = {
        *Path("ltr").rglob("*.py"),
        *Path("benchmark").rglob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        Path("configs/features-01/encoders.yaml"),
        *configs,
    }
    return fingerprint({p.as_posix(): digest(p) for p in sorted(paths)})


def read(path):
    return json.loads(path.read_bytes())


def settings():
    cfg = yaml.load(CONFIG.read_text(encoding="utf-8"), Loader=UniqueLoader)
    release = load_release(cfg["release"])
    if cfg["seed"] != release["seed"] or cfg["seed"] != 42:
        raise ValueError("Sampling seed must remain 42")
    return cfg, release


def definition(name, cfg, release):
    if name in cfg["objective_candidates"]:
        family, seed, loss = "yeti", cfg["seed"], name
    else:
        family, seed = name.split("-s")
        seed, loss = int(seed), None
        if seed not in [cfg["seed"], *cfg["model_seeds"]]:
            raise ValueError("Unknown model seed")
    component = COMPONENTS[family]
    spec = release["components"][component]
    params = release["final_fit"]["parameters"][component].copy()
    device = {k: params.pop(k) for k in DEVICE_FIELDS}
    if family == "classifier":
        params["iterations_B"] = params.pop("iterations")
    return spec, params, device, seed, loss


def control_plan():
    plan = read(ROOT / "control-plan.json")
    basis = ROOT / "reports" / "selection.json"
    if digest(basis) != plan["basis_sha256"]:
        raise ValueError("Development shortlist basis changed")
    selection = read(basis)
    expected = {name: selection["specs"][name] for name in plan["candidates"]}
    components = sorted(
        {n for spec in expected.values() for n in spec["order"] if not n.endswith("-s42")}
    )
    if not expected or plan["candidates"] != expected or plan["new_components"] != components:
        raise ValueError("Control plan differs from frozen development specifications")
    return plan


def experiments(phase, names, cfg):
    if names and phase in {"seed", "screening", "control"}:
        raise ValueError(f"{phase} uses its fixed component list")
    seeds = [f"{family}-s{s}" for family in COMPONENTS for s in cfg["model_seeds"]]
    if phase == "seed":
        return seeds
    if phase == "screening":
        return cfg["objective_candidates"]
    if phase == "control":
        return control_plan()["new_components"]
    if not names or not set(names) <= set(cfg["objective_candidates"]):
        raise ValueError("Choose confirmed objective variants for the next development phase")
    return list(dict.fromkeys(names))


def make_jobs(phase, name, cfg, release, data, identity):
    spec, params, device, seed, loss = definition(name, cfg, release)
    schedule = "confirm" if phase == "seed" else phase
    raw = runner_yaml(
        cfg | {"device": device}, spec["model"], spec, params, schedule, data.as_posix()
    )
    raw["id"] = f"ltr02-{phase}-{name}"
    path = ROOT / "configs" / f"{raw['id']}.yaml"
    save_yaml(path, raw)
    conf, rows = load(path)
    if loss:
        conf["ranking_loss"] = loss
    rt = runtime(conf) | {"optuna_protocol": True, "experiment": "search-ltr-02"}
    if phase == "control":
        rt["screen"]["folds"] = {"control": WINDOW}
        rows = [r | {"fold": "control"} for r in rows if r["fold"] == "B"]
    for row in rows:
        item = row | {"model_seed": seed}
        jobid = identity | {"config_sha256": fingerprint(conf), "baseline_run_id": None}
        key = fingerprint([jobid, item, rt["screen"]["folds"]])
        yield ROOT / "runs" / phase / name / item["fold"] / key, item, conf, rt, jobid, spec, device


def training(phase, names, dry_run, minutes):
    from time import monotonic

    from .report import verify_new

    cfg, release = settings()
    data = Path(release["parquet"]) / "train.parquet"
    chosen = experiments(phase, names, cfg)
    if dry_run:
        window = {"control": WINDOW} if phase == "control" else FOLDS
        schedule = "confirm" if phase == "seed" else phase
        for n in chosen:
            spec, p, device, seed, loss = definition(n, cfg, release)
            for fold in window:
                print(
                    n,
                    fold,
                    window[fold],
                    FRACTIONS[schedule],
                    f"model_seed={seed}",
                    loss or spec["model"],
                    f"{len(spec['columns'])} features",
                    fold_parameters(spec["model"], p)["B" if fold == "control" else fold],
                    device,
                )
        print(f"Planned: {len(chosen) * len(window)}")
        return
    _, sums = prepared(release, "train")
    identity = code_identity() | {
        "code_sha256": source_hash(
            [CONFIG, Path(cfg["release"]), Path("configs/features-01/encoders.yaml")]
        ),
        "data_sha256": sums["parquet_sha256"],
        "raw_sha256": sums["raw_sha256"],
    }
    if phase == "control":
        identity["control_plan_sha256"] = digest(ROOT / "control-plan.json")
    minutes = cfg["resource_timeout_minutes"] if minutes is None else minutes
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("Time budget must be positive and finite")
    deadline = monotonic() + 60 * minutes
    with locked(ROOT / "gpu.lock"):
        for n in chosen:
            for path, row, conf, rt, jobid, spec, device in make_jobs(
                phase, n, cfg, release, data, identity
            ):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Stage time budget exhausted")
                result = run_combination(
                    path, row, None, jobid, conf, rt, resume=True, timeout=remaining
                )
                if result["status"] != "FINISHED":
                    raise RuntimeError(f"Unfinished run: {path}")
                if result["identity"] != jobid:
                    raise ValueError("Saved worker identity differs")
                verify_new(path, result, spec, device)
