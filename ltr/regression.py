"""Admit the pinned submission-05 artifacts and compare cleaned release outputs."""

import shutil
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from .release import prepared, verify_or_package, worker, write_results
from .release_config import CANDIDATE, WINDOWS
from .release_worker import content_key, read_json, verified_artifact
from .runtime import digest, write_json

REFERENCE = Path("configs/release/both-base-reference.json")


def require_sha(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Reference SHA-256 mismatch: {path.name}")


def copy_verified(src, dst, checksum):
    if dst.exists():
        require_sha(dst, checksum)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(src, tmp)
        require_sha(tmp, checksum)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


class Reference:
    def __init__(self, path, cfg, plan, test):
        self.root = path.resolve()
        self.pin = read_json(REFERENCE)
        self.submission = self.root / "submissions" / CANDIDATE
        candidate = self.root / "candidates" / f"{CANDIDATE}.json"
        for file, key in (
            (self.root / "plan.json", "plan_sha256"),
            (candidate, "candidate_sha256"),
            (self.submission / "manifest.json", "manifest_sha256"),
            (self.submission / "submission.csv", "csv_sha256"),
            (self.submission / "submission-top10.txt", "top10_sha256"),
        ):
            require_sha(file, self.pin[key])
        self.plan = read_json(self.root / "plan.json")
        self.result = read_json(candidate)
        self.manifest = read_json(self.submission / "manifest.json")
        test_parquet, test_hashes = test
        self.test = test_parquet
        self.test_hashes = test_hashes
        if (
            self.plan["code_sha256"] != self.pin["fit_code_sha256"]
            or self.plan["windows"] != list(WINDOWS["final"][:2])
            or plan["train_hashes"] != self.plan["train_hashes"]
            or self.result["train_hashes"] != plan["train_hashes"]
            or self.result["config_sha256"] != self.plan["config_sha256"]
            or self.result["specification"] != cfg["candidates"][CANDIDATE]
            or self.manifest["lineage"]["test_hashes"] != test_hashes
            or self.manifest["lineage"]["sample_sha256"]
            != digest(Path(cfg["raw"]) / "sample_submission.csv")
            or self.manifest["lineage"]["ensemble_score_sha256"] != self.result["sha256"]
            or self.result["rows"] != self.pin["rows"]
        ):
            raise ValueError("Reference data or candidate specification changed")
        self.scores = self.root / "candidates" / f"{CANDIDATE}-scores.parquet"
        require_sha(self.scores, self.result["sha256"])

    def runs(self, cfg, root, *, infer):
        if root.resolve().is_relative_to(self.root.parent):
            raise ValueError("Use a new directory outside the reference release")
        runs = {}
        for name in cfg["candidates"][CANDIDATE]["order"]:
            ref = self.result["components"][name]
            identity = ref["fit_identity"]
            comp = cfg["components"][name] | {"parameters": cfg["final_fit"]["parameters"][name]}
            expected_fit = {
                "train_days": WINDOWS["final"][0],
                "train_sha256": self.plan["train_hashes"]["parquet_sha256"],
                "raw_train_sha256": self.plan["train_hashes"]["raw_sha256"],
                "threads": cfg["threads"],
                "model": {k: v for k, v in comp.items() if k not in {"score", "source"}},
                "code_sha256": self.pin["fit_code_sha256"],
                "libraries": self.plan["libraries"],
            }
            if ref["definition"] != comp or identity != expected_fit:
                raise ValueError(f"Historical component definition differs: {name}")
            key = content_key(identity)
            incoming = self.root / "components" / key
            fit = verified_artifact(incoming, "fit.json", "model.joblib", identity)
            if fit is None or fit != ref["fit"] or fit["columns"] != comp["columns"]:
                raise ValueError(f"Historical fitted model differs: {name}")
            pid = {
                "days": WINDOWS["final"][1],
                "data_sha256": self.test_hashes["parquet_sha256"],
                "raw_sha256": self.test_hashes["raw_sha256"],
                "score": comp["score"],
            }
            prediction_name = "predict-" + content_key(pid)[:24]
            forecast = verified_artifact(
                incoming,
                prediction_name + ".json",
                prediction_name + ".parquet",
                pid | {"model_sha256": fit["sha256"]},
            )
            if forecast is None or forecast != ref["prediction"]:
                raise ValueError(f"Historical prediction differs: {name}")
            job = {
                "component": comp,
                "fit_identity": identity,
                "mode": "final",
                "threads": cfg["threads"],
                "memory_bytes": int(cfg["memory_limit_gb"] * 1e9),
                "batch_rows": cfg["batch_rows"],
                "feature_cache": cfg["feature_cache"],
                "shared": str(root / "feature_store"),
                "predict": str(self.test),
                "predict_days": WINDOWS["final"][1],
                "prediction_identity": pid,
                "prediction_name": prediction_name,
            }
            directory = incoming
            if infer:
                # The old identity is preserved. New inference is written only to the new release.
                for lib, expected in identity["libraries"].items():
                    if lib != "lightgbm" and version(lib) != expected:
                        raise ValueError(f"Library version differs from reference: {lib}")
                state_id = {
                    k: identity[k]
                    for k in ("train_sha256", "train_days", "code_sha256", "libraries")
                }
                state_id |= {"nlp": comp["nlp"], "extra": ["F6_BASE"]}
                state_key = content_key(state_id)
                state_src = self.root / "feature_store" / "state" / state_key
                state = verified_artifact(state_src, "state.json", "state.joblib", state_id)
                if state is None or state["sha256"] != fit["state_sha256"]:
                    raise ValueError("Historical fitted feature state differs")
                state_dst = Path(job["shared"]) / "state" / state_key
                copy_verified(
                    state_src / "state.joblib", state_dst / "state.joblib", state["sha256"]
                )
                copy_verified(
                    state_src / "state.json",
                    state_dst / "state.json",
                    digest(state_src / "state.json"),
                )
                directory = root / "components" / key
                copy_verified(incoming / "model.joblib", directory / "model.joblib", fit["sha256"])
                copy_verified(
                    incoming / "fit.json", directory / "fit.json", digest(incoming / "fit.json")
                )
                forecast = worker(directory, job, "predict", recompute=True)
            runs[name] = {
                "directory": directory,
                "job": job,
                "fit": fit,
                "prediction": forecast,
                "provenance": {
                    "tag": self.pin["tag"],
                    "historical_code_sha256": self.pin["fit_code_sha256"],
                    "reference_prediction_sha256": ref["prediction"]["sha256"],
                    "fresh_inference": infer,
                },
            }
        return runs


def assert_score_match(observed, expected):
    import numpy as np

    from .ensemble import KEY, canonical

    for name, frame in (("current", observed), ("reference", expected)):
        canonical(frame, name, target=False)
    if not observed.select(KEY).equals(expected.select(KEY)):
        raise ValueError("Keys or row order differ")
    if not np.array_equal(observed["score"].to_numpy(), expected["score"].to_numpy()):
        raise ValueError("Numerical Float64 predictions differ")


def check_outputs(ref, root):

    from .ensemble import KEY
    from .release_submission import read_submission

    folder = root / "submissions" / CANDIDATE
    path = folder / "submission.csv"
    a, b = (read_submission(p) for p in (path, ref.submission / "submission.csv"))
    assert_score_match(a, b)
    count = a["search_id"].n_unique()
    if (len(a), count) != (ref.pin["rows"], ref.pin["searches"]):
        raise ValueError("Reference row or group counts differ")

    def top(frame):
        return (
            frame.sort([*KEY[:1], "score", KEY[1]], descending=[False, True, False])
            .group_by("search_id", maintain_order=True)
            .head(10)
            .select(KEY)
        )

    current, old = top(a), top(b)
    if not current.equals(old) or len(current) != ref.pin["top10_positions"]:
        raise ValueError("TOP10 differs")
    require_sha(folder / "submission-top10.txt", ref.pin["top10_sha256"])
    identical = digest(path) == ref.pin["csv_sha256"]
    result = {
        "rows": len(a),
        "searches": count,
        "top10_positions": len(current),
        "numeric_scores_equal": True,
        "ranking_equal": True,
        "csv_byte_identical": identical,
        "txt_byte_identical": True,
    }
    if not identical:
        result["csv_difference"] = (
            "CSV bytes differ with identical parsed Float64 scores and ordered keys"
        )
    return result


def regression(cfg, plan, root, reference, peak, *, infer, packer):
    import polars as pl

    ref = Reference(reference, cfg, plan, prepared(cfg, "test"))
    packer = packer or Path(cfg["raw"]) / "pack_submission.py"
    require_sha(packer, ref.manifest["pack_script_sha256"])
    runs = ref.runs(cfg, root, infer=infer)
    for run in runs.values():
        current = run["directory"] / (run["job"]["prediction_name"] + ".parquet")
        old = ref.root / "components" / content_key(run["job"]["fit_identity"]) / current.name
        assert_score_match(pl.read_parquet(current), pl.read_parquet(old))
    write_results(cfg, plan, root, "final", [CANDIDATE], runs, peak)
    assert_score_match(
        pl.read_parquet(root / "candidates" / f"{CANDIDATE}-scores.parquet"),
        pl.read_parquet(ref.scores),
    )
    for action in ("submission", "verify", "pack"):
        verify_or_package(cfg, plan, root, CANDIDATE, action, packer=packer)
    result = check_outputs(ref, root) | {
        "mode": "fixed-model-inference" if infer else "archived-score-replay",
        "historical_code_sha256": ref.pin["fit_code_sha256"],
    }
    write_json(root / "regression.json", result)
    print(result)
