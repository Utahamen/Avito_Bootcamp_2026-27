"""Sequential fold adapter for the fixed, optimized GPU components."""

import argparse
import json
from pathlib import Path
from time import monotonic

import yaml

from ltr.experiment import code_identity, fingerprint
from ltr.feature_pipeline import GROUPS
from ltr.optuna_protocol import fit_folds, fold_parameters, runner_yaml
from ltr.release_config import load_release
from ltr.runtime import digest

PROTOCOL = Path("configs/features-01/protocol.yaml")
OUT = Path("artifacts/features-01")
STUDY = yaml.safe_load(PROTOCOL.read_text())


def setup():
    source = Path("data/processed/train.parquet")
    manifest = json.loads(source.with_name("manifest.json").read_text())["train"]
    if (
        digest(source) != manifest["parquet_sha256"]
        or digest(Path("data/raw/train.csv.gz")) != manifest["raw_sha256"]
    ):
        raise ValueError("Train data SHA mismatch")
    code = code_identity()
    code["code_sha256"] = fingerprint(
        [
            code["code_sha256"],
            digest(PROTOCOL),
            digest(PROTOCOL.with_name("encoders.yaml")),
            digest(Path(__file__)),
        ]
    )
    return code | {
        "data_sha256": manifest["parquet_sha256"],
        "raw_sha256": manifest["raw_sha256"],
        "parquet": source.as_posix(),
    }


def completed(folder, folds, cfg, spec, params, phase, identity):
    """Reuse saved completed fold receipts, including runs made before reporting changes."""
    from ltr.ens03.sources import mlflow_record
    from ltr.experiment_config import FOLDS
    from ltr.release_config import WINDOWS

    from .analysis import directory

    remaining = []
    normalized = runner_yaml(cfg, spec["model"], spec, params, phase, identity["parquet"])
    for fold in folds:
        receipt = folder / f"{fold}.json"
        record = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
        if record.get("status") != "FINISHED":
            remaining.append(fold)
            continue
        path = directory(record)
        job = json.loads((path / "job.json").read_bytes())
        result = json.loads((path / "result.json").read_bytes())
        days, validation, _ = WINDOWS["control"]
        window = FOLDS.get(fold, {"train_days": days, "validation_day": validation[0]})
        expected_params = fold_parameters(spec["model"], params)["B" if fold == "control" else fold]
        expected_values = {
            "features": normalized["features"],
            "nlp": normalized["nlp"],
            "fractions": normalized["fractions"],
            "seed": cfg["seed"],
            "device": cfg["device"],
            "threads": cfg["threads"],
            "resources": normalized["resources"],
        }
        if not (
            result["status"] == "FINISHED"
            and result["run_id"] == record["run_id"]
            and result["fold"] == fold
            and result["model"] == spec["model"]
            and result["fraction"] == normalized["fractions"][0]
            and result["feature_columns"] == spec["columns"]
            and result["parameters"] == record["parameters"] == expected_params
            and result["identity"] == job["identity"]
            and result["identity"]["config_sha256"] == fingerprint(job["config"])
            and all(result["identity"][k] == identity[k] for k in ("data_sha256", "raw_sha256"))
            and job["runtime"]["screen"]["folds"][fold] == window
            and job["runtime"]["screen"]["seed"] == cfg["seed"]
            and (("smoke" in job["runtime"]) == (phase == "smoke"))
            and not job["config"]["early_stopping"]["enabled"]
            and all(job["config"][k] == v for k, v in expected_values.items())
            and all((path / f"{kind}.parquet").is_file() for kind in ("groups", "predictions"))
            and (
                not record.get("artifact_sha256")
                or all(
                    digest(path / f"{kind}.parquet") == checksum
                    for kind, checksum in record["artifact_sha256"].items()
                )
            )
            and json.loads(
                (mlflow_record(Path.cwd(), record["run_id"]) / "result.json").read_bytes()
            )
            == result
        ):
            raise ValueError(f"Finished receipt is incompatible: {receipt}")
        print(
            f"SKIP {phase}/{folder.parent.name}/{spec['model']}/{fold}: {record['run_id']}",
            flush=True,
        )
    return remaining


def run(args):
    from ltr.experiment_worker import write_json
    from ltr.release import locked

    from .analysis import directory

    release = load_release(Path(STUDY["release"]))
    identity = setup()
    deadline = monotonic() + args.minutes * 60
    if args.phase == "control":
        plan = json.loads((OUT / "control-plan.json").read_bytes())
        if digest(OUT / "reports" / "confirm.json") != plan["basis_sha256"]:
            raise ValueError("Confirm report differs from the frozen control basis")
        if args.blocks or args.components or args.folds:
            raise ValueError("Control runs exactly the components in the frozen plan")
        tasks = [tuple(x) for x in plan["components"]]
    else:
        blocks = args.blocks or (STUDY["screening"] if args.phase == "screening" else [])
        if not blocks:
            raise ValueError("Specify the development blocks to run")
        tasks = [
            (block, component)
            for block in blocks
            for component in (args.components or ["cat-classifier", "yeti"])
        ]
    with locked(OUT / "gpu.lock"):
        for block, component in tasks:
            spec = release["components"][component].copy()
            extra = STUDY["blocks"][block]
            spec["features"] = spec["features"] + extra
            spec["columns"] = spec["columns"] + [c for g in extra for c in GROUPS[g]]
            params = release["final_fit"]["parameters"][component].copy()
            cfg = {
                "seed": STUDY["seed"],
                "threads": 4,
                "memory_limit_gb": 24,
                "device": {k: params.pop(k) for k in ("task_type", "devices", "gpu_ram_part")},
            }
            if component == "cat-classifier":
                params["iterations_B"] = params.pop("iterations")
            folds = (
                ["control"]
                if args.phase == "control"
                else args.folds or (["B"] if "F4_FREQ" in extra else ["A", "B"])
            )
            if "F4_FREQ" in extra and "A" in folds:
                raise ValueError("F4 has no training history on A")
            folder = OUT / args.phase / block / spec["model"]
            folds = completed(folder, folds, cfg, spec, params, args.phase, identity)
            if args.dry_run:
                print(component, block, args.phase, folds, len(spec["columns"]), params)
                continue
            if not folds:
                continue
            folder.mkdir(parents=True, exist_ok=True)

            def save(fold, record, folder=folder):
                if record["status"] == "FINISHED":
                    path = directory(record)
                    record["artifact_sha256"] = {
                        kind: digest(path / f"{kind}.parquet") for kind in ("groups", "predictions")
                    }
                write_json(folder / f"{fold}.json", record)

            fit_folds(
                cfg,
                spec,
                identity,
                spec["model"],
                params,
                args.phase,
                folder,
                deadline,
                save,
                variant=f"features01-{args.phase}-{block}",
                subset=None if args.phase == "control" else folds,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["smoke", "screening", "promotion", "confirm", "control"])
    parser.add_argument("blocks", nargs="*", choices=list(STUDY["blocks"]))
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["cat-classifier", "yeti"],
    )
    parser.add_argument("--folds", nargs="+", choices=["A", "B"])
    parser.add_argument("--minutes", default=220, type=float)
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())
