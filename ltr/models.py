"""The two frozen CatBoost adapters for Both E5-base."""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .catboost_device import fitted_parameters, matching_parameters

CAT = ("category", "location_id")


def model_matrix(frame, columns):
    categories = [col for col in CAT if col in columns]
    if any(not frame.schema[col].is_integer() for col in categories):
        raise ValueError("Categorical IDs must be integer columns")
    matrix = (
        frame.select(columns)
        .cast({col: pl.Int32 if col in categories else pl.Float32 for col in columns})
        .to_pandas(use_pyarrow_extension_array=False)
    )
    for col in categories:
        matrix[col] = matrix[col].fillna(-1).astype("int32").astype(str)
    return matrix, categories


def fit(frame, columns, component, threads):
    matrix, categories = model_matrix(frame, columns)
    name = component["model"]
    sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    ranker = name == "cat_yeti"
    ids = np.repeat(np.arange(len(sizes)), sizes) if ranker else None
    pool = Pool(
        matrix,
        frame["target"].to_numpy(),
        group_id=ids,
        cat_features=categories,
        thread_count=threads,
    )
    model_type, loss = (
        (CatBoostRanker, "YetiRank") if ranker else (CatBoostClassifier, "MultiClass")
    )
    params = component["parameters"]
    model = model_type(
        loss_function=loss,
        thread_count=threads,
        random_seed=component["seed"],
        verbose=False,
        allow_writing_files=False,
        **params,
    ).fit(pool)
    expected = params | {"loss_function": loss}
    if model.random_seed_ != component["seed"] or not matching_parameters(
        fitted_parameters(model), expected
    ):
        raise ValueError("CatBoost effective parameters differ from the frozen configuration")
    return model


def predict(model, frame, columns, kind):
    matrix, _ = model_matrix(frame, columns)
    args = {"thread_count": model.get_param("thread_count")}
    if kind == "cat_multi":
        return model.predict_proba(matrix, **args) @ np.asarray(model.classes_, dtype=float)
    return model.predict(matrix, **args)
