"""Training objectives and component probabilities for pointwise experiments."""

from dataclasses import dataclass

import numpy as np
import polars as pl

CLASSES = (0, 1, 3)
POINTWISE = {"cat_multi", "lgb_multi", "logistic", "cat_reg", "lgb_reg"}
BINARY = {"independent_binary", "conditional_binary"}


def idcg(frame):
    ordered = frame.select("search_id", "target").sort(
        ["search_id", "target"], descending=[False, True]
    )
    ranks = pl.int_range(1, pl.len() + 1).over("search_id")
    totals = (
        ordered.with_columns(ranks.alias("rank"))
        .filter(pl.col("rank") <= 10)
        .group_by("search_id")
        .agg((pl.col("target") / (pl.col("rank") + 1).log(2)).sum().alias("idcg"))
    )
    return (
        frame.select("search_id")
        .join(totals, on="search_id", how="left", maintain_order="left", validate="m:1")["idcg"]
        .to_numpy()
    )


def sampling_mask(frame, fraction, seed):
    if fraction == 1:
        return np.ones(len(frame), dtype=bool)
    hashed = frame.select("search_id", "item_id").hash_rows(seed=seed).to_numpy()
    return (frame["target"].to_numpy() != 0) | (hashed % 1_000_000 < int(fraction * 1_000_000))


def training_inputs(frame, spec, seed):
    y = frame["target"].to_numpy()
    weights = np.ones(len(y))
    if spec["query_weight"] == "inverse_size":
        weights /= frame.select(pl.len().over("search_id")).to_series().to_numpy()
    norm = spec["idcg"]
    if norm != "none":
        ideal = idcg(frame)
        positive = ideal > 0
        if norm == "weight":
            weights *= np.divide(1.0, ideal, out=np.zeros_like(ideal), where=positive)
        else:
            y = np.divide(y, ideal, out=np.zeros_like(ideal), where=positive)
            weights *= positive
    fraction = spec["negative_fraction"]
    keep = sampling_mask(frame, fraction, seed) & (weights > 0)
    if fraction < 1:
        weights[frame["target"].to_numpy() == 0] /= int(fraction * 1_000_000) / 1_000_000
    return y, weights, keep


def undo_label_weights(probabilities, multipliers):
    """Undo constant class-dependent tilting of a proper probability loss."""
    prob = np.asarray(probabilities, dtype=float) / np.asarray(multipliers)
    return prob / prob.sum(axis=1, keepdims=True)


def binary_components(y, strategy):
    all_rows = np.ones(len(y), dtype=bool)
    if strategy == "independent_binary":
        return {"open_only": (y == 1, all_rows), "contact": (y == 3, all_rows)}
    return {"action": (y > 0, all_rows), "contact_given_action": (y == 3, y > 0)}


@dataclass
class PointwiseModel:
    strategy: str
    components: dict
    multipliers: dict
    correct: bool
    contact_gain: float

    def predict(self, matrix):
        first = self.components[next(iter(self.components))]
        if self.strategy == "regression":
            return first.predict(matrix), {}
        if self.strategy == "multiclass":
            prob = first.predict_proba(matrix)
            if self.correct:
                prob = undo_label_weights(prob, self.multipliers["multiclass"])
            values = {f"p{label}": prob[:, i] for i, label in enumerate(first.classes_)}
            return values["p1"] + self.contact_gain * values["p3"], values
        values = {}
        for name, model in self.components.items():
            prob = model.predict_proba(matrix)
            if self.correct:
                prob = undo_label_weights(prob, self.multipliers[name])
            values[f"p_{name}"] = prob[:, 1]
        if self.strategy == "independent_binary":
            values.update(p1=values["p_open_only"], p3=values["p_contact"])
            return values["p1"] + self.contact_gain * values["p3"], values
        a = values["p_action"]
        c = a * values["p_contact_given_action"]
        values.update(p0=1 - a, p1=a - c, p3=c)
        return a + (self.contact_gain - 1) * c, values


def fit_pointwise(data, train, iterations, threads, seed, spec, options):
    from .screen_models import fit, iteration_counts

    y, weights, keep = training_inputs(train, spec, seed)
    strategy = spec["strategy"]
    if strategy == "auto":
        strategy = "regression" if data.name.endswith("_reg") else "multiclass"
    if strategy in BINARY:
        tasks = binary_components(y, strategy)
    else:
        tasks = {strategy: (y, np.ones(len(y), dtype=bool))}
    models, counts, convergence, multipliers = {}, {}, {}, {}
    for name, (labels, eligible) in tasks.items():
        selected = keep & eligible
        observed = labels[selected]
        if not len(observed):
            raise ValueError(f"{name}: no training rows")
        if strategy in BINARY:
            tilt = spec["binary_weights"].get(name, [1.0, 1.0])
            row_weights = np.where(observed, tilt[1], tilt[0])
            expected = 2
        elif strategy == "multiclass":
            tilt = [spec["class_weights"].get(str(k), 1.0) for k in CLASSES]
            row_weights = np.select([observed == 0, observed == 1, observed == 3], tilt)
            expected = 3
        else:
            tilt = []
            row_weights = 1.0
            expected = None
        if expected and len(np.unique(observed)) != expected:
            raise ValueError(f"{name}: training split does not contain every required class")
        matrix = (
            data.x["train"] if selected.all() else data.x["train"].iloc[np.flatnonzero(selected)]
        )
        w = weights[selected] * row_weights
        # Keep regularization scale comparable to an unweighted fit.
        w /= w.mean()
        model = fit(
            data,
            iterations,
            threads,
            seed,
            hyperparameters=options,
            pointwise=(matrix, observed, w, strategy in BINARY),
        )
        counts[name], _, convergence[name] = iteration_counts(data.name, model)
        models[name], multipliers[name] = model, tilt
        del matrix, w
    bundle = PointwiseModel(
        strategy, models, multipliers, spec["correct_probabilities"], spec["contact_gain"]
    )
    return bundle, counts, convergence
