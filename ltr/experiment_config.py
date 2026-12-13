"""Validate and expand the user-facing experiment matrix."""

import itertools
import math
import re
from pathlib import Path

import yaml

FOLDS = {
    "A": {"train_days": [0], "validation_day": 2},
    "B": {"train_days": [0, 1], "validation_day": 3},
}
DEFAULTS = {
    "cat_yeti": (80, 80),
    "logistic": (1000, 1000),
    "cat_multi": (200, 400),
    "cat_reg": (281, 160),
    "lgb_reg": (80, 80),
    "lgb_multi": (23, 93),
    "lgb_xendcg": (63, 92),
    "lgb_lambda": (38, 35),
    "xgb_ndcg": (80, 80),
}
CAT = {"depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 3.0, "random_strength": 1.0}
LGB = {"num_leaves": 31, "learning_rate": 0.1, "min_child_samples": 20, "reg_lambda": 0.0}
PARAMS = {
    **{m: CAT for m in DEFAULTS if m.startswith("cat_")},
    **{m: LGB for m in DEFAULTS if m.startswith("lgb_")},
    "lgb_xendcg": LGB | {"objective_seed": 5},
    "xgb_ndcg": {"max_depth": 6, "learning_rate": 0.1, "reg_lambda": 1.0, "min_child_weight": 1.0},
    "logistic": {"C": 1.0, "tol": 0.0001},
}
TOP = [
    "id",
    "title",
    "hypothesis",
    "models",
    "features",
    "folds",
    "fractions",
    "seed",
    "threads",
    "early_stopping",
    "save",
    "cache",
    "baseline",
    "nlp",
    "resources",
    "objective",
    "device",
]
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")
RUN_ID = re.compile(r"[0-9a-f]{32}\Z")
FEATURE_GROUPS = (
    "F0",
    "F1",
    "F5",
    "F7",
    "F2",
    "F3",
    "F2_LOG",
    "F2_LOGIT",
    "F2_INTER",
    "F2_MISSING",
    "F3_RATIO",
    "F3_SMOOTH",
    "F3_RECENCY",
    "F3_INTENSITY",
    "F3_PRICE",
    "F3_RELATIVE",
    "F4_FREQ",
    "F4_COVERAGE",
    "F6_SMALL",
    "F6_BASE",
    "NLP_EXTRA",
)
NLP = {"batch_size": 4096, "word_limit": 60000, "char_limit": 80000}


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return result


def keys(obj, allowed, label):
    if not isinstance(obj, dict) or set(obj).difference(allowed):
        raise ValueError(f"{label}: expected mapping with keys from {', '.join(allowed)}")
    return obj


def number(value, lower, upper, label, integer=False, strict=False):
    if (
        type(value) not in ((int,) if integer else (int, float))
        or not math.isfinite(value)
        or not lower <= value <= upper
        or (strict and value == lower)
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def sequence(obj, label, allowed=None):
    if (
        not isinstance(obj, list)
        or not obj
        or (allowed is not None and any(x not in allowed for x in obj))
    ):
        raise ValueError(f"Invalid {label}: {obj!r}")
    if any(v in obj[:i] for i, v in enumerate(obj)):
        raise ValueError(f"Duplicate value in {label}")
    return obj


def options(name, params, fold):
    cap = "max_iter" if name == "logistic" else "iterations"
    fields = PARAMS[name]
    values = {cap: DEFAULTS[name][list(FOLDS).index(fold)]}
    values.update(keys(params, [cap, *fields], name))
    for k, v in values.items():
        integer = k == cap or type(fields.get(k)) is int
        strict = integer or k in {"learning_rate", "tol", "C"}
        vals = sequence(v, k) if isinstance(v, list) else [v]
        values[k] = [number(x, 0, 1000 if k == cap else 1e6, k, integer, strict) for x in vals]
    for combo in itertools.product(*values.values()):
        yield dict(zip(values, combo, strict=True))


def validate_text_groups(features):
    semantic = set(features) & {"F6_SMALL", "F6_BASE"}
    if len(semantic) > 1 or (semantic and "F5" not in features):
        raise ValueError("Select one F6 encoder with F5 interactions")
    if "F7" in features and "F5" not in features:
        raise ValueError("F7 requires F5")


def needs_text(features):
    return bool(set(features) & {"F5", "F4_FREQ", "F4_COVERAGE", "NLP_EXTRA"})


def load(path):
    cfg = keys(yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader), TOP, "config")
    for k in ("id", "title", "hypothesis"):
        if not isinstance(cfg.get(k), str) or not cfg[k].strip():
            raise ValueError(f"Required text field: {k}")
    if not ID.fullmatch(cfg["id"]):
        raise ValueError("Invalid experiment ID")
    cfg = {
        "features": ["F0"],
        "folds": list(FOLDS),
        "fractions": [1.0],
        "seed": 42,
        "threads": 4,
        "baseline": "pctr",
        **cfg,
    }
    features = sequence(cfg["features"], "features", FEATURE_GROUPS)
    validate_text_groups(features)
    cfg["features"] = [g for g in FEATURE_GROUPS if g in features]
    cfg["nlp"] = NLP | keys(cfg.get("nlp", {}), NLP, "nlp")
    for k, v in cfg["nlp"].items():
        number(v, 1, 200_000 if k.endswith("limit") else 32768, k, True)
    sequence(cfg["folds"], "folds", list(FOLDS))
    for x in sequence(cfg["fractions"], "fractions"):
        number(x, 0, 1, "fraction", strict=True)
    number(cfg["seed"], 0, 2**31 - 1, "seed", True)
    number(cfg["threads"], 1, 6, "threads", True)
    if "resources" in cfg:
        cfg["resources"] = {
            "memory_limit_gb": 24,
            **keys(cfg["resources"], ["memory_limit_gb"], "resources"),
        }
        number(cfg["resources"]["memory_limit_gb"], 1, 32, "memory_limit_gb")
    es = {
        "enabled": False,
        "patience": 50,
        "inner_fraction": 0.10,
        **keys(
            cfg.get("early_stopping", {}),
            ["enabled", "patience", "inner_fraction"],
            "early_stopping",
        ),
    }
    cfg["early_stopping"] = es
    cfg["save"] = {
        "predictions": True,
        "weights": False,
        **keys(cfg.get("save", {}), ["predictions", "weights"], "save"),
    }
    cfg["cache"] = {
        "directory": "data/processed",
        "verify": True,
        "features": True,
        **keys(cfg.get("cache", {}), ["directory", "verify", "features"], "cache"),
    }
    if any(
        type(x) is not bool
        for x in [
            es["enabled"],
            cfg["cache"]["verify"],
            cfg["cache"]["features"],
            *cfg["save"].values(),
        ]
    ):
        raise ValueError("Expected boolean setting")
    if not isinstance(cfg["cache"]["directory"], str) or not cfg["cache"]["directory"]:
        raise ValueError("Expected cache directory")
    number(es["patience"], 1, 1000, "patience", True)
    number(es["inner_fraction"], 0, 0.5, "inner_fraction", strict=True)
    validate_baseline(cfg["baseline"], cfg["folds"])
    models = keys(cfg.get("models"), DEFAULTS, "models")
    if "device" in cfg:
        from .catboost_device import device_options

        cfg["device"] = device_options(cfg["device"])
        if cfg["device"]["task_type"] == "GPU" and any(not name.startswith("cat_") for name in models):
            raise ValueError("GPU device settings are supported only for CatBoost")
    if "objective" in cfg:
        cfg["objective"] = objective_config(cfg["objective"], models, es)
    matrix = []
    for name, spec in models.items():
        spec = keys(spec, ["params", "by_fold"], name)
        if es["enabled"] and name == "logistic":
            raise ValueError("Logistic Regression uses solver convergence, not Early Stopping")
        by_fold = keys(spec.get("by_fold", {}), FOLDS, name)
        common = keys(
            spec.get("params", {}),
            [*PARAMS[name], "max_iter" if name == "logistic" else "iterations"],
            name,
        )
        for fold, override in by_fold.items():
            list(options(name, override, fold))
            if any(
                isinstance(v, list) or isinstance(common.get(k), list) for k, v in override.items()
            ):
                raise ValueError("by_fold accepts scalar overrides outside shared matrix axes")
        for fold in cfg["folds"]:
            for variant, parameters in enumerate(
                options(name, common | by_fold.get(fold, {}), fold), 1
            ):
                matrix.extend(
                    {
                        "model": name,
                        "fold": fold,
                        "fraction": float(f),
                        "parameters": parameters,
                        "variant": variant,
                        "axes": {
                            k: parameters[k] for k, v in common.items() if isinstance(v, list)
                        },
                        "features": "+".join(cfg["features"]),
                    }
                    for f in cfg["fractions"]
                )
    if not matrix:
        raise ValueError("At least one model is required")
    return cfg, matrix


def objective_config(raw, models, early_stopping):
    defaults = {
        "strategy": "auto",
        "idcg": "none",
        "query_weight": "none",
        "negative_fraction": 1.0,
        "contact_gain": 3.0,
        "correct_probabilities": False,
        "class_weights": {},
        "binary_weights": {},
    }
    spec = defaults | keys(raw, defaults, "objective")
    classifiers = {"cat_multi", "lgb_multi", "logistic"}
    regressors = {"cat_reg", "lgb_reg"}
    binary = {"independent_binary", "conditional_binary"}
    mode = spec["strategy"]
    if mode not in {"auto", "regression", "multiclass", *binary}:
        raise ValueError("Unknown objective strategy")
    allowed = (
        classifiers
        if mode in {"multiclass", *binary}
        else regressors
        if mode == "regression"
        else classifiers | regressors
    )
    if set(models) - allowed or early_stopping["enabled"]:
        raise ValueError(
            "Objective requires compatible pointwise models and disabled Early Stopping"
        )
    if spec["idcg"] not in {"none", "weight", "target"} or spec["query_weight"] not in {
        "none",
        "inverse_size",
    }:
        raise ValueError("Invalid IDCG or query weighting mode")
    if spec["idcg"] == "target" and set(models) - regressors:
        raise ValueError("Normalized regression target is only supported for regressors")
    number(spec["negative_fraction"], 0.000001, 1, "negative_fraction")
    number(spec["contact_gain"], 0, 100, "contact_gain")
    if type(spec["correct_probabilities"]) is not bool:
        raise ValueError("Expected boolean correct_probabilities")
    weights = keys(spec["class_weights"], ["0", "1", "3"], "class_weights")
    if weights and (mode in binary or set(models) - classifiers):
        raise ValueError(
            "class_weights apply only to multiclass; use binary_weights for binary strategies"
        )
    for k, v in weights.items():
        number(v, 0, 10000, k, strict=True)
    tasks = {
        "independent_binary": ["open_only", "contact"],
        "conditional_binary": ["action", "contact_given_action"],
    }
    for k, v in keys(spec["binary_weights"], tasks.get(mode, []), "binary_weights").items():
        if not isinstance(v, list) or len(v) != 2:
            raise ValueError("binary_weights must be [negative, positive] for each event")
        for w in v:
            number(w, 0, 10000, k, strict=True)
    return spec


def validate_baseline(baseline, folds):
    if isinstance(baseline, str) and ID.fullmatch(baseline):
        return
    fields = keys(baseline, ["run_id", "run_ids", "experiment", "model", "version"], "baseline")
    if set(fields) == {"run_id"}:
        ids = [fields["run_id"]] if len(folds) == 1 else []
    elif set(fields) == {"run_ids"}:
        mapping = keys(fields["run_ids"], FOLDS, "baseline run_ids")
        ids = [mapping.get(fold) for fold in folds]
    elif set(fields) == {"experiment", "model", "version"}:
        if (
            isinstance(fields["experiment"], str)
            and ID.fullmatch(fields["experiment"])
            and fields["model"] in DEFAULTS
            and isinstance(fields["version"], str)
            and re.fullmatch(r"[a-f0-9]{12}", fields["version"])
        ):
            return
        ids = []
    else:
        ids = []
    if not ids or not all(isinstance(x, str) and RUN_ID.fullmatch(x) for x in ids):
        raise ValueError(
            "Use pctr, an experiment ID, run_id, run_ids by fold, or experiment/model/version"
        )


def project_root():
    if not Path("pyproject.toml").is_file() or not Path("configs").is_dir():
        raise ValueError("Run from the LTR project root")
