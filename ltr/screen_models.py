"""F0 model adapters. Initial hyperparameters match the archived benchmark."""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor, early_stopping
from lightgbm.callback import EarlyStopException
from xgboost import XGBRanker

from benchmark.benchmark import xgb_categories

from .features import BASE

CAT = ["category", "location_id"]
LOG = [
    "price",
    "item_age_days",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
]
MODELS = {
    "cat_yeti": "CatBoost YetiRank",
    "cat_multi": "CatBoost multiclass",
    "cat_reg": "CatBoost regression",
    "logistic": "LogisticRegression multiclass",
    "lgb_reg": "LightGBM regression",
    "lgb_multi": "LightGBM multiclass",
    "lgb_lambda": "LightGBM LambdaRank",
    "lgb_xendcg": "LightGBM RankXENDCG",
    "xgb_ndcg": "XGBoost rank:ndcg (train-only)",
}


def group_sizes(frame):
    return frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()


class ModelData:
    def __init__(self, name, train, *, columns=None, raw_rank_labels=False, **parts):
        self.name = name
        self.raw_rank_labels = raw_rank_labels
        self.columns = BASE if columns is None else columns
        self.categories = [c for c in CAT if c in self.columns]
        frames = {"train": train, **parts}
        dtypes = {c: pl.Int32 if c in self.categories else pl.Float32 for c in self.columns}
        for frame in frames.values():
            if any(not frame.schema[c].is_integer() for c in self.categories):
                raise ValueError("Categorical IDs must be integer columns")
        self.x = {
            k: v.select(self.columns).cast(dtypes).to_pandas(use_pyarrow_extension_array=False)
            for k, v in frames.items()
        }
        # Pandas can convert nullable integers to Float64, which preserves all Int32 IDs.
        if name != "logistic":
            for frame in self.x.values():
                for col in self.categories:
                    vals = frame[col].fillna(-1).astype("int32")
                    frame[col] = vals.astype(str) if name.startswith("cat_") else vals
        else:
            for frame in self.x.values():
                for col in LOG:
                    if col not in self.columns:
                        continue
                    frame[col] = np.log1p(frame[col].clip(lower=0))
        if name == "xgb_ndcg":
            for col in self.categories:
                train_column = self.x["train"][col]
                for key in parts:
                    self.x["train"][col], self.x[key][col] = xgb_categories(
                        train_column, self.x[key][col]
                    )
        self.y = {k: v["target"].to_numpy() for k, v in frames.items() if "target" in v.columns}
        if name == "lgb_xendcg" and not raw_rank_labels:
            self.y = {k: np.where(y == 3, 2, y) for k, y in self.y.items()}
        self.groups = {k: group_sizes(v) for k, v in frames.items()}
        if raw_rank_labels:
            if name != "lgb_xendcg":
                raise ValueError("raw_rank_labels requires rank_xendcg")
            for key, frame in frames.items():
                ids = frame["search_id"].to_numpy()
                if not len(ids) or np.count_nonzero(ids[1:] != ids[:-1]) + 1 != len(
                    self.groups[key]
                ):
                    raise ValueError("XENDCG requires contiguous search groups")
            if any(not np.isin(y, [0, 1, 3]).all() for y in self.y.values()):
                raise ValueError("XENDCG requires original labels 0, 1, 3")


def fit(
    data,
    iterations,
    threads,
    seed,
    patience=0,
    metric=None,
    hyperparameters=None,
    *,
    pointwise=None,
    ranking_loss=None,
):
    """Fit on train and allow an optional, disjoint inner evaluation set."""
    name, x, y, groups = data.name, data.x, data.y, data.groups
    kwargs = {}
    overrides = hyperparameters or {}
    matrix, target, weights, binary = pointwise or (x["train"], y["train"], None, False)
    if name.startswith("cat_"):
        options = {
            "iterations": iterations,
            "depth": 6,
            "learning_rate": 0.1,
            "thread_count": threads,
            "random_seed": seed,
            "verbose": False,
            "allow_writing_files": False,
        }
        model_type, loss = {
            "cat_yeti": (CatBoostRanker, "YetiRank"),
            "cat_multi": (CatBoostClassifier, "MultiClass"),
            "cat_reg": (CatBoostRegressor, "RMSE"),
        }[name]
        if ranking_loss is not None:
            from .ltr02.objectives import LOSSES, normalized_target, validate

            validate(ranking_loss, name)
            if pointwise is not None or patience:
                raise ValueError(
                    "Fixed-budget ranking objectives require the unmodified training pool"
                )
            loss = LOSSES[ranking_loss]
        if binary:
            loss = "Logloss"

        def pool(key):
            sizes = groups[key]
            ids = np.repeat(np.arange(len(sizes)), sizes) if name == "cat_yeti" else None
            labels = y[key]
            if key == "train" and ranking_loss == "qsm-idcg":
                labels = normalized_target(labels, sizes)
            return Pool(
                x[key], labels, group_id=ids, cat_features=data.categories, thread_count=threads
            )

        if patience:
            if name == "cat_yeti":
                options["eval_metric"] = "NDCG:top=10;type=Base"
            kwargs = {
                "eval_set": pool("inner"),
                "early_stopping_rounds": patience,
                "use_best_model": False,
                "verbose": 100,
            }
        train_pool = (
            pool("train")
            if pointwise is None
            else Pool(
                matrix, target, weight=weights, cat_features=data.categories, thread_count=threads
            )
        )
        model = model_type(loss_function=loss, **(options | overrides)).fit(train_pool, **kwargs)
        if overrides.get("task_type") == "GPU":
            from .catboost_device import fitted_parameters, matching_parameters

            expected = {"loss_function": loss, "iterations": model.tree_count_} | overrides
            if not matching_parameters(fitted_parameters(model), expected):
                raise ValueError("CatBoost effective GPU parameters differ from the request")
        return model
    if name.startswith("lgb_"):
        options = {
            "n_estimators": iterations,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "n_jobs": threads,
            "random_state": seed,
            "verbosity": -1,
        }
        rank = name in {"lgb_lambda", "lgb_xendcg"}
        cls = LGBMRanker if rank else (LGBMClassifier if name == "lgb_multi" else LGBMRegressor)
        if rank:
            kwargs["group"] = groups["train"]
            if name == "lgb_lambda":
                options.update(
                    objective="lambdarank", label_gain=[0, 1, 2, 3], lambdarank_truncation_level=13
                )
            else:
                options["objective"] = "rank_xendcg"
                if data.raw_rank_labels:
                    options["device_type"] = "cpu"
        if patience:

            def evaluate(labels, pred):
                scores = pred @ np.asarray([0, 1, 3]) if pred.ndim == 2 else pred
                return "ndcg_at_10", metric.mean(scores), True

            options["metric"] = "None"
            native_stop = early_stopping(patience, first_metric_only=True, verbose=False)

            def keep_patience_trees(env):
                # Stop at the same round as LightGBM while retaining the tail for diagnostics.
                try:
                    native_stop(env)
                except EarlyStopException as stop:
                    raise EarlyStopException(env.iteration, env.evaluation_result_list) from stop

            keep_patience_trees.order = native_stop.order
            kwargs.update(
                eval_set=[(x["inner"], y["inner"])],
                eval_metric=evaluate,
                callbacks=[keep_patience_trees],
            )
            if rank:
                kwargs["eval_group"] = [groups["inner"]]
        return cls(**(options | overrides)).fit(
            matrix, target, categorical_feature=data.categories, sample_weight=weights, **kwargs
        )
    if name == "xgb_ndcg":
        kwargs["group"] = groups["train"]
        options = {}
        if patience:
            options.update(early_stopping_rounds=patience, eval_metric="ndcg@10-")
            kwargs.update(eval_set=[(x["inner"], y["inner"])], eval_group=[groups["inner"]])
        defaults = {
            "n_estimators": iterations,
            "max_depth": 6,
            "learning_rate": 0.1,
            "tree_method": "hist",
            "enable_categorical": True,
            "n_jobs": threads,
            "random_state": seed,
            "objective": "rank:ndcg",
            "ndcg_exp_gain": False,
            "lambdarank_pair_method": "topk",
            "lambdarank_num_pair_per_sample": 10,
        }
        return XGBRanker(**(defaults | options | overrides)).fit(
            x["train"], y["train"], verbose=False, **kwargs
        )

    from .logistic_preprocess import fit_logistic

    return fit_logistic(data, matrix, target, weights, iterations, seed, overrides)


def predict(model, data, key, iteration=None):
    name = data.name
    args = {}
    if name.startswith("cat_"):
        args["thread_count"] = model.get_param("thread_count")
    if iteration is not None:
        if name.startswith("cat_"):
            args["ntree_end"] = iteration
        elif name.startswith("lgb_"):
            args["num_iteration"] = iteration
        elif name == "xgb_ndcg":
            args["iteration_range"] = (0, iteration)
    probabilities = name in {"cat_multi", "lgb_multi", "logistic"}
    if probabilities:
        factors = np.asarray(model.classes_, dtype=float)
        return model.predict_proba(data.x[key], **args) @ factors
    return model.predict(data.x[key], **args)


def iteration_counts(name, model):
    """Return stored iterations, native best iteration, and solver convergence."""
    if name.startswith("cat_"):
        best = model.get_best_iteration()
        return int(model.tree_count_), None if best is None else best + 1, None
    if name.startswith("lgb_"):
        curve = inner_history(name, model) if model.evals_result_ else []
        return model.n_estimators_, int(np.argmax(curve)) + 1 if curve else None, None
    if name == "xgb_ndcg":
        best = getattr(model, "best_iteration", None)
        return model.get_booster().num_boosted_rounds(), None if best is None else best + 1, None
    actual = int(model[-1].n_iter_.max())
    return actual, None, actual < model[-1].max_iter


def inner_history(name, model):
    """Return all measured early stopping rounds, including the patience window."""
    if name.startswith("cat_"):
        values = model.get_evals_result()["validation"]
        key = {"cat_yeti": "NDCG:top=10;type=Base", "cat_multi": "MultiClass", "cat_reg": "RMSE"}[
            name
        ]
        if key not in values and name == "cat_yeti":
            key = next(k for k in values if k.startswith("NDCG:"))
        return values[key]
    source = model.evals_result_ if name.startswith("lgb_") else model.evals_result()
    return next(iter(next(iter(source.values())).values()))
