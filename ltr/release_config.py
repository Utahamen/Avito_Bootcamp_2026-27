"""Portable fixed definitions for control and final evaluation."""

import re
from pathlib import Path

import yaml

from .experiment_config import (
    FEATURE_GROUPS,
    ID,
    NLP,
    PARAMS,
    UniqueLoader,
    keys,
    number,
    objective_config,
    sequence,
    validate_text_groups,
)

WINDOWS = {
    "control": ([0, 1, 2], [4], "train"),
    "final": ([0, 1, 2, 3, 4], [8, 9, 10, 11, 12], "test"),
}
MODELS = {"cat_multi", "cat_reg", "cat_yeti", "logistic", "lgb_reg", "lgb_multi", "lgb_xendcg"}


def load_release(path):
    raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    defaults = {
        "raw": "data/raw",
        "parquet": "data/processed",
        "threads": 4,
        "seed": 42,
        "memory_limit_gb": 24,
        "batch_rows": 50000,
        "feature_cache": True,
    }
    cfg = defaults | keys(
        raw, [*defaults, "components", "candidates", "final_fit", "fingerprint_scope"], "release"
    )
    if "fingerprint_scope" in cfg and cfg["fingerprint_scope"] != "recursive":
        raise ValueError("Invalid release fingerprint_scope")
    for field in ("raw", "parquet"):
        if not isinstance(cfg[field], str) or not cfg[field]:
            raise ValueError(f"{field} must name a directory")
    number(cfg["threads"], 1, 6, "threads", True)
    number(cfg["seed"], 0, 2**31 - 1, "seed", True)
    number(cfg["memory_limit_gb"], 1, 24, "memory_limit_gb")
    number(cfg["batch_rows"], 1, 1_000_000, "batch_rows", True)
    if type(cfg["feature_cache"]) is not bool:
        raise ValueError("feature_cache must be boolean")
    components = cfg.get("components")
    if not isinstance(components, dict) or not components:
        raise ValueError("Expected component definitions")
    policy = keys(cfg.get("final_fit"), ["policy", "parameters"], "final_fit")
    if not isinstance(policy.get("policy"), str) or not policy["policy"]:
        raise ValueError("final_fit requires a policy description")
    params = keys(policy.get("parameters"), components, "final_fit.parameters")
    for name, c in components.items():
        check_id(name)
        keys(
            c,
            [
                "model",
                "features",
                "columns",
                "objective",
                "ranking_loss",
                "ltr03",
                "exclude_columns",
                "raw_rank_labels",
                "nlp",
                "seed",
                "score",
                "source",
            ],
            name,
        )
        model = c.get("model")
        if model not in MODELS:
            raise ValueError(f"Unsupported release model: {model}")
        features = sequence(c.get("features"), "features", FEATURE_GROUPS)
        validate_text_groups(features)
        if c.get("columns") is not None:
            cols = sequence(c["columns"], "columns")
            if not all(isinstance(col, str) for col in cols):
                raise ValueError(f"{name}: expected ordered column names")
        c["nlp"] = NLP | keys(c.get("nlp", {}), NLP, "nlp")
        for k, v in c["nlp"].items():
            number(v, 1, 200000 if k.endswith("limit") else 32768, k, True)
        c["seed"] = number(c.get("seed", cfg["seed"]), 0, 2**31 - 1, "component seed", True)
        if c.get("objective") is not None:
            c["objective"] = objective_config(c["objective"], [model], {"enabled": False})
        if "ranking_loss" in c:
            from .ltr02.objectives import validate

            validate(c["ranking_loss"], model)
            if c.get("objective") is not None:
                raise ValueError("ranking_loss and pointwise objective cannot be combined")
        score = keys(c.get("score", {}), ["score", "contact_gain"], "score")
        if score not in ({}, {"score": "saved"}):
            if (
                score.get("score") != "contact"
                or not c.get("objective")
                or model not in {"cat_multi", "lgb_multi", "logistic"}
            ):
                raise ValueError(
                    f"{name}: contact score requires a pointwise classifier with probabilities"
                )
            number(score.get("contact_gain"), 0, 100, "contact_gain")
        c["score"] = score
        if "ltr03" in c:
            from .ltr03.protocol import validate_adapter

            validate_adapter(c, params.get(name))
            if c["ltr03"] != "residual":
                continue
        if "exclude_columns" in c and (
            c["exclude_columns"] != ["location_id"] or model != "cat_multi"
        ):
            raise ValueError("Expected classifier location_id ablation")
        if "raw_rank_labels" in c and (c["raw_rank_labels"] is not True or model != "lgb_xendcg"):
            raise ValueError("Expected original XENDCG labels")
        cap = "max_iter" if model == "logistic" else "iterations"
        from .catboost_device import DEVICE_FIELDS, device_options

        allowed = DEVICE_FIELDS if model.startswith("cat_") else set()
        values = keys(params.get(name), [*PARAMS[model], cap, *allowed], f"final_fit.{name}")
        device = {k: values[k] for k in allowed if k in values}
        if device:
            values.update(device_options(device))
        number(values.get(cap), 1, 1000, cap, True)
        for k, v in values.items():
            if k != cap and k not in allowed:
                number(
                    v,
                    0,
                    1e6,
                    k,
                    type(PARAMS[model][k]) is int,
                    k in {"learning_rate", "tol", "C"} or type(PARAMS[model][k]) is int,
                )
    from .ensemble import Method, compact_spec

    candidates = cfg.get("candidates")
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError("Expected candidates")
    for name, spec in candidates.items():
        check_id(name)
        keys(spec, ["order", "weights", "method", "source", "numerical_layout", "families"], name)
        spec["order"] = sequence(spec.get("order"), "order", components)
        Method(**keys(spec.get("method"), ["name", "parameter"], "method"))
        cfg["candidates"][name] = compact_spec(spec)
    return cfg


def check_id(name):
    if (
        not isinstance(name, str)
        or not ID.fullmatch(name)
        or name in {"search_id", "item_id", "score", "target"}
    ):
        raise ValueError(f"Invalid component or candidate name: {name!r}")


def check_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid SHA-256 in prepared data manifest")
    return value
