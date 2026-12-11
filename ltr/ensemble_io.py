"""Load exact local artifacts and their MLflow lineage."""

import hashlib
import json
from pathlib import Path

import polars as pl

from .ensemble import KEY, align, component_score
from .experiment_config import FOLDS
from .runtime import digest
from .tracking import setup


class Registry:
    def __init__(self):
        import mlflow

        setup({"output": "artifacts", "experiment": "search-ltr-ensembles"})
        self.client = mlflow.MlflowClient()
        self.index = {}
        for path in Path("artifacts/experiments").glob("*/*/result.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            if (
                row.get("status") == "FINISHED"
                and row.get("run_id")
                and path.with_name("predictions.parquet").exists()
            ):
                self.index[row["run_id"]] = (row, path)

    def metadata(self, rid, fold):
        if rid not in self.index:
            raise ValueError(f"No finished run with predictions: {rid}")
        row, path = self.index[rid]
        ml = self.client.get_run(rid)
        if (
            row["fold"] != fold
            or ml.info.status != "FINISHED"
            or ml.data.params.get("fold") != fold
        ):
            raise ValueError(f"Run {rid} is not a finished run for fold {fold}")
        if ml.data.params.get("data_sha256") != row["identity"]["data_sha256"]:
            raise ValueError(f"Run {rid} has inconsistent data provenance")
        job = json.loads(path.with_name("job.json").read_text(encoding="utf-8"))
        if "feature_columns" not in row:
            raise ValueError(f"Run {rid} lacks ordered feature metadata")
        source = path.with_name("predictions.parquet")
        return {
            "run_id": rid,
            "fold": fold,
            "model": row["model"],
            "config": job["config"],
            "feature_columns": row["feature_columns"],
            "parameters": row["parameters"],
            "objective": job["config"].get("objective"),
            "data_sha256": row["identity"]["data_sha256"],
            "artifact_sha256": digest(source),
        }, source


def load_pool(cfg, registry):
    file = Path(cfg["data"])
    version = digest(file)
    folds = {}
    components = {
        name: {"score": spec.get("score", "saved"), "runs": {}}
        for name, spec in cfg["components"].items()
    }
    for fold in ("A", "B"):
        day = FOLDS[fold]["validation_day"]
        source = (
            pl.scan_parquet(file)
            .filter(pl.col("day") == day)
            .select(*KEY, "target", pl.col("pctr").cast(pl.Float64).alias("score"))
            .collect()
        )
        if not source.height:
            raise ValueError(f"No candidates on fold {fold}")
        candidates = {"_reference": source}
        for name, spec in cfg["components"].items():
            if spec.get("score") == "pctr":
                meta = {
                    "fold": fold,
                    "model": "pCTR",
                    "config": None,
                    "run_id": None,
                    "feature_columns": ["pctr"],
                    "parameters": {},
                    "objective": None,
                    "data_sha256": version,
                    "artifact_sha256": version,
                }
                frame = source
            else:
                meta, path = registry.metadata(spec["runs"][fold], fold)
                if meta["data_sha256"] != version:
                    raise ValueError(f"{name}/{fold}: artifact and source data versions differ")
                schema = pl.read_parquet_schema(path)
                mode = spec.get("score", "saved")
                cols = ["score"] if mode == "saved" else ["p1", "p3"]
                if {*KEY, "target", *cols} - set(schema):
                    raise ValueError(
                        f"{name}/{fold}: missing score or component probabilities {cols}"
                    )
                frame = pl.read_parquet(path, columns=[*KEY, "target", *cols])
                if "fold" in schema:
                    actual = pl.read_parquet(path, columns=["fold"])["fold"].unique().to_list()
                    if actual != [fold]:
                        raise ValueError(f"{name}/{fold}: artifact contains a different fold")
                try:
                    frame = component_score(frame, spec)
                except ValueError as error:
                    raise ValueError(f"{name}/{fold}: {error}") from error
            meta["score_definition"] = spec
            components[name]["runs"][fold] = meta
            candidates[name] = frame
        folds[fold] = align(candidates).drop("_reference")
    for name, value in components.items():
        a, b = (value["runs"][f] for f in ("A", "B"))
        if any(a[k] != b[k] for k in ("model", "feature_columns", "objective", "config")):
            raise ValueError(f"{name}: incompatible model definitions across folds")
    return folds, components


def short_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
