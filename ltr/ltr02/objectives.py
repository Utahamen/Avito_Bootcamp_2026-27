"""Training-label preparation for grouped CatBoost objectives."""

import numpy as np

LOSSES = {"qsm-raw": "QuerySoftMax", "qsm-idcg": "QuerySoftMax", "pairlogit": "PairLogit"}


def validate(name, model):
    if model != "cat_yeti" or name not in LOSSES:
        raise ValueError("ranking_loss requires a CatBoost ranker and a supported objective")


def normalized_target(target, groups):
    """Use linear gain and discounts at 10. Zero-IDCG groups retain zero labels."""
    y = np.asarray(target)
    result = np.zeros(len(y), dtype=np.float64)
    discount = 1 / np.log2(np.arange(2, 12))
    start = 0
    for size in groups:
        end = start + size
        block = y[start:end]
        ideal = np.sort(block)[-10:][::-1]
        idcg = ideal @ discount[: len(ideal)]
        if idcg > 0:
            result[start:end] = block / idcg
        start = end
    if start != len(y):
        raise ValueError("Groups do not cover the targets")
    return result
