"""One release component per process, with local persisted transforms."""

import json
import sys
import time
from pathlib import Path
from uuid import uuid4

from .experiment_config import needs_text
from .experiment_worker import write_json
from .runtime import configure_values, digest


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def content_key(values):
    import hashlib

    return hashlib.sha256(
        json.dumps(values, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def verified_artifact(directory, name, filename, identity):
    meta = directory / name
    if not meta.exists():
        return None
    data = read_json(meta)
    file = directory / filename
    if data["identity"] != identity or not file.is_file() or data["sha256"] != digest(file):
        raise ValueError(f"Artifact failed provenance check: {file}")
    return data


def write_binary(directory, name, writer):
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / name
    tmp = directory / f".{name}.{uuid4().hex}.tmp"
    try:
        writer(tmp)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    return digest(file)


def frame_for(path, days, *, labeled, include_text=True):
    import polars as pl

    from .data import KEY, SCHEMA

    read = pl.scan_parquet(path)
    schema = read.collect_schema()
    if ("target" in schema) != labeled or any(schema.get(k) != pl.String for k in KEY):
        raise ValueError("Unexpected target or identifier schema")
    cols = [c for c in SCHEMA if include_text or c not in {"query", "title"}]
    frame = (
        read.filter(pl.col("day").is_in(days))
        .select(*cols, *(["target"] if labeled else []))
        .sort(KEY)
        .collect()
    )
    if sorted(frame["day"].unique().to_list()) != days:
        raise ValueError(f"Missing required days {days}")
    if frame.select(
        pl.any_horizontal(*(pl.col(k).is_null() | (pl.col(k) == "") for k in KEY)).any()
    ).item():
        raise ValueError("Missing query or candidate identifier")
    if frame.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError("Duplicate query/candidate key")
    if frame.group_by("search_id").agg(pl.col("day").n_unique().alias("days"))["days"].max() != 1:
        raise ValueError("A search spans multiple days")
    if labeled and frame.select((~pl.col("target").is_in([0, 1, 3]).fill_null(False)).any()).item():
        raise ValueError("Invalid training label")
    return frame


def batches(frame, max_rows):
    """The target batch size can be exceeded by one large search."""
    import numpy as np

    ids = frame["search_id"]
    lengths = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    boundaries = np.cumsum(lengths, dtype=np.int64)
    start = 0
    while start < len(ids):
        i = int(np.searchsorted(boundaries, start + max_rows, side="right")) - 1
        end = int(boundaries[i]) if i >= 0 else start
        if end <= start:
            end = int(boundaries[np.searchsorted(boundaries, start, side="right")])
        yield frame.slice(start, end - start)
        start = end


def pipeline_for(job):
    from .feature_pipeline import FeaturePipeline

    comp = job["component"]
    cfg = {
        "features": comp["features"],
        "nlp": comp["nlp"],
        "seed": comp["seed"],
        "exclude_columns": comp.get("exclude_columns", []),
        "cache": {"directory": job["shared"], "features": False},
    }
    pipeline = FeaturePipeline(
        cfg,
        {"data_sha256": job["fit_identity"]["train_sha256"]},
        {"fold": job["mode"], "fraction": 1},
    )
    if comp.get("columns") is not None and comp["columns"] != pipeline.columns:
        raise ValueError("Feature order differs from frozen component definition")
    return pipeline


def state_for(job, pipeline, train=None):
    import joblib

    from .personal import INPUTS, fit_priors
    from .text_features import TextFeatures

    fit = job["fit_identity"]
    identity = {k: fit[k] for k in ("train_sha256", "train_days", "code_sha256", "libraries")}
    text = "F5" in pipeline.core
    identity.update(nlp=pipeline.settings if text else None)
    if pipeline.extra:
        identity["extra"] = pipeline.extra
    root = Path(job["shared"]) / "state" / content_key(identity)
    meta = verified_artifact(root, "state.json", "state.joblib", identity)
    if meta is None:
        if train is None:
            raise ValueError("Fitted feature state is missing. Run fit first.")
        state = {
            "text": TextFeatures(train.select("query", "title"), pipeline.settings)
            if text
            else None,
            "priors": fit_priors(train.select("search_id", *INPUTS)),
        }
        if pipeline.extra:
            state["extra"] = pipeline.fit_extra(train)
        sha = write_binary(root, "state.joblib", lambda file: joblib.dump(state, file, compress=3))
        write_json(root / "state.json", {"identity": identity, "sha256": sha})
    else:
        state = joblib.load(root / "state.joblib")
        sha = meta["sha256"]
    return state, sha


def build_matrix(job, pipeline, state, state_sha, frame, segment):
    import polars as pl

    from .data import KEY
    from .feature_pipeline import keys_digest

    if pipeline.core:
        cache = job["feature_cache"]
        key = {
            "input": segment,
            "state": state_sha,
            "groups": pipeline.core,
            "code": job["fit_identity"]["code_sha256"],
            "keys": keys_digest(frame, KEY),
        }
        root = Path(job["shared"]) / "core" / content_key(key)
        meta = verified_artifact(root, "features.json", "core.parquet", key) if cache else None
        if meta is not None:
            core = pl.read_parquet(root / "core.parquet")
            if not core.select(KEY).equals(frame.select(KEY)):
                raise ValueError("Feature cache candidate mismatch")
        else:
            core = pipeline.build_core(frame, state["text"])
            if cache:
                sha = write_binary(root, "core.parquet", lambda file: core.write_parquet(file))
                write_json(root / "features.json", {"identity": key, "sha256": sha})
        frame = frame.hstack(core.drop(KEY))
    frame = pipeline.attach_personal(frame, state["priors"])
    return pipeline.attach_extra(frame, state.get("extra", {}))


def train_model(job, directory, peak):
    import joblib

    from .feature_pipeline import keys_digest
    from .pointwise import PointwiseModel, fit_pointwise
    from .screen_models import ModelData, fit, iteration_counts

    component = job["component"]
    ident = job["fit_identity"]
    started = time.perf_counter()
    pipeline = pipeline_for(job)
    frame = frame_for(
        job["train"], ident["train_days"], labeled=True, include_text=needs_text(pipeline.groups)
    )
    selected_rows_sha256 = keys_digest(frame, frame.columns)
    state, state_sha = state_for(job, pipeline, frame)
    processed = build_matrix(job, pipeline, state, state_sha, frame, ident["train_sha256"])
    pipeline.encoder = None
    target = frame.select("search_id", "item_id", "target")
    del state, frame
    if "ltr03" in component:
        from .ltr03.models import fit_model

        model, effective = fit_model(
            component["ltr03"],
            processed,
            pipeline.columns,
            component["parameters"],
            job["threads"],
            component["seed"],
        )
        counts = {
            "model": component["parameters"].get(
                "epochs", component["parameters"].get("iterations")
            )
        }
        convergence = {"model": None}
        del processed
    else:
        data = ModelData(
            component["model"],
            processed,
            columns=pipeline.columns,
            raw_rank_labels=component.get("raw_rank_labels", False),
        )
        del processed
        params = component["parameters"].copy()
        iterations = params.pop("max_iter" if component["model"] == "logistic" else "iterations")
        if component.get("objective") is None:
            model = fit(
                data,
                iterations,
                job["threads"],
                component["seed"],
                hyperparameters=params,
                ranking_loss=component.get("ranking_loss"),
            )
            if component["model"].startswith("cat_") and model.random_seed_ != component["seed"]:
                raise ValueError(
                    "CatBoost fitted model seed differs from the release configuration"
                )
            count, _, converged = iteration_counts(component["model"], model)
            counts, convergence = {"model": count}, {"model": converged}
        else:
            model, counts, convergence = fit_pointwise(
                data,
                target,
                iterations,
                job["threads"],
                component["seed"],
                component["objective"],
                params,
            )
        del data
        estimators = model.components if isinstance(model, PointwiseModel) else {"model": model}
        effective = {}
        for label, estimator in estimators.items():
            if component["model"] == "logistic":
                effective[label] = estimator.named_steps["logisticregression"].get_params(
                    deep=False
                )
            elif component["model"].startswith("cat_"):
                effective[label] = estimator.get_all_params()
            else:
                effective[label] = estimator.get_params(deep=False)
    sha = write_binary(directory, "model.joblib", lambda file: joblib.dump(model, file, compress=3))
    write_json(
        directory / "fit.json",
        {
            "identity": ident,
            "sha256": sha,
            "state_sha256": state_sha,
            "columns": pipeline.columns,
            "component": component,
            "estimator_parameters": effective,
            "selected_rows_sha256": selected_rows_sha256,
            "rows": len(target),
            "iterations": counts,
            "converged": convergence,
            "seconds": time.perf_counter() - started,
            "peak_bytes": peak(),
        },
    )


def predict_model(job, directory, peak):
    import joblib
    import polars as pl
    import pyarrow.parquet as pq

    from .data import KEY
    from .ensemble import component_score
    from .screen_models import ModelData, predict

    started = time.perf_counter()
    ident = job["fit_identity"]
    fit_record = verified_artifact(directory, "fit.json", "model.joblib", ident)
    if fit_record is None:
        raise ValueError("No compatible fitted component. Run fit first.")
    pipeline = pipeline_for(job)
    if fit_record["columns"] != pipeline.columns:
        raise ValueError("Fitted columns do not match the current feature schema")
    state, state_sha = state_for(job, pipeline)
    if fit_record["state_sha256"] != state_sha:
        raise ValueError("Fitted feature state differs from the training state")
    model = joblib.load(directory / "model.joblib")
    comp = job["component"]
    labeled = job["mode"] == "control"
    frame = frame_for(
        job["predict"],
        job["predict_days"],
        labeled=labeled,
        include_text=needs_text(pipeline.groups),
    )
    target_cols = ["target"] if labeled else []
    prediction_identity = job["prediction_identity"] | {"model_sha256": fit_record["sha256"]}

    def write_predictions(file):
        writer = None
        try:
            for part in batches(frame, job["batch_rows"]):
                # The verified row keys distinguish parts inside the shared cache.
                features = build_matrix(
                    job, pipeline, state, state_sha, part, prediction_identity["data_sha256"]
                )
                if "ltr03" in comp:
                    from .ltr03.models import score

                    scores, probs = score(comp["ltr03"], model, features, pipeline.columns), {}
                    del features
                else:
                    data = ModelData(
                        comp["model"],
                        features,
                        columns=pipeline.columns,
                        raw_rank_labels=comp.get("raw_rank_labels", False),
                    )
                    del features
                    if comp.get("objective") is None:
                        scores, probs = predict(model, data, "train"), {}
                    else:
                        scores, probs = model.predict(data.x["train"])
                    del data
                output = part.select(*KEY, *target_cols).with_columns(
                    pl.Series("score", scores), *(pl.Series(k, v) for k, v in probs.items())
                )
                output = component_score(output, comp["score"]).select(*KEY, *target_cols, "score")
                if not output["score"].is_finite().all():
                    raise ValueError("Non-finite component prediction")
                table = output.to_arrow()
                if writer is None:
                    writer = pq.ParquetWriter(file, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()

    filename = job["prediction_name"]
    sha = write_binary(directory, filename + ".parquet", write_predictions)
    write_json(
        directory / (filename + ".json"),
        {
            "identity": prediction_identity,
            "sha256": sha,
            "rows": len(frame),
            "seconds": time.perf_counter() - started,
            "peak_bytes": peak(),
        },
    )


def main():
    directory, action = Path(sys.argv[1]), sys.argv[2]
    job = read_json(Path(sys.argv[3]))
    _, peak = configure_values({"threads": job["threads"], "memory_bytes": job["memory_bytes"]})
    if action == "fit":
        train_model(job, directory, peak)
    elif action == "predict":
        predict_model(job, directory, peak)
    else:
        raise ValueError("Invalid release worker action")


if __name__ == "__main__":
    main()
