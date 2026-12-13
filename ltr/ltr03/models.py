"""Shared EXP-LTR-03 training and inference adapters."""

from time import perf_counter

import numpy as np
import polars as pl

from ltr.catboost_device import fitted_parameters, matching_parameters
from ltr.screen_models import ModelData, fit, predict

CANDIDATES = ("residual", "ranknet", "lambdarank", "listnet")


def base_score(frame):
    pctr = frame["pctr"].cast(pl.Float32).to_numpy()
    return np.where(np.isfinite(pctr), np.clip(pctr, 0, 1), 0).astype(np.float32, copy=False)


def residual_data(frame, columns):
    clean = frame.with_columns(
        pl.when(pl.col("pctr").is_finite()).then(pl.col("pctr")).alias("pctr")
    )
    return ModelData("cat_reg", clean, columns=columns)


def residual_labels(frame):
    return frame["target"].to_numpy().astype(np.float32) - base_score(frame)


def fit_model(name, train, columns, params, threads, seed):
    if name not in CANDIDATES:
        raise ValueError(f"Unknown EXP-LTR-03 model {name}")
    if name != "residual":
        from .neural import train as fit_neural

        return fit_neural(train, columns, name, params, seed)
    start = perf_counter()
    data = residual_data(train, columns)
    labels = residual_labels(train)
    prepare = perf_counter() - start
    iterations = params["iterations"]
    overrides = {k: v for k, v in params.items() if k != "iterations"}
    started = perf_counter()
    model = fit(
        data,
        iterations,
        threads,
        seed,
        hyperparameters=overrides,
        pointwise=(data.x["train"], labels, None, False),
    )
    fit_seconds = perf_counter() - started
    effective = fitted_parameters(model)
    if (
        not matching_parameters(
            effective, overrides | {"iterations": iterations, "loss_function": "RMSE"}
        )
        or model.random_seed_ != seed
    ):
        raise ValueError("Residual fit parameters differ from the request")
    return model, {"fit_seconds": fit_seconds, "preprocess_seconds": prepare, **effective}


def score(name, model, frame, columns):
    if name != "residual":
        from .neural import predict as score_neural

        return score_neural(model, frame)
    return base_score(frame) + predict(model, residual_data(frame, columns), "train")
