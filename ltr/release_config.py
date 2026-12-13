"""Configuration and immutable temporal windows for Both E5-base."""

import re
from pathlib import Path

import yaml

WINDOWS = {
    "A": ([0], [2], "train"),
    "B": ([0, 1], [3], "train"),
    "control": ([0, 1, 2], [4], "train"),
    "final": ([0, 1, 2, 3, 4], [8, 9, 10, 11, 12], "test"),
}
DEFAULT = Path("configs/release/features-01-both-base.yaml")
NLP = {"batch_size": 4096, "word_limit": 60000, "char_limit": 80000}
CANDIDATE = "features-01"
COMPONENTS = {"cat-classifier-base": "cat_multi", "yeti-base": "cat_yeti"}


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return result


def load_release(path):
    from .catboost_device import DEVICE_FIELDS, device_options
    from .feature_pipeline import FeaturePipeline

    data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    if set(data) != {
        "raw",
        "parquet",
        "threads",
        "seed",
        "memory_limit_gb",
        "batch_rows",
        "feature_cache",
        "components",
        "candidates",
        "final_fit",
    }:
        raise ValueError("Unexpected release fields")
    if not all(isinstance(data[k], str) and data[k] for k in ("raw", "parquet")):
        raise ValueError("Specify raw and parquet directories")
    if (
        type(data["threads"]) is not int
        or not 1 <= data["threads"] <= 6
        or type(data["memory_limit_gb"]) not in (int, float)
        or not 1 <= data["memory_limit_gb"] <= 24
        or type(data["batch_rows"]) is not int
        or not 1 <= data["batch_rows"] <= 1_000_000
        or type(data["feature_cache"]) is not bool
        or data["seed"] != 42
    ):
        raise ValueError("Invalid resource limits or seed")
    if set(data["components"]) != set(COMPONENTS) or set(data["final_fit"]["parameters"]) != set(
        COMPONENTS
    ):
        raise ValueError("Expected the two Both E5-base components")
    for name, kind in COMPONENTS.items():
        comp = data["components"][name]
        order = (
            ["F0", "F1", "F5", "F7"] + (["F2", "F3"] if kind == "cat_multi" else []) + ["F6_BASE"]
        )
        if (
            set(comp)
            != {"model", "features", "columns", "objective", "nlp", "seed", "score", "source"}
            or comp["model"] != kind
            or comp["features"] != order
            or comp["objective"] is not None
            or comp["seed"] != 42
            or comp["score"] != {}
            or comp["nlp"] != NLP
        ):
            raise ValueError(f"{name}: incompatible feature or score definition")
        pipe = FeaturePipeline(
            comp | {"cache": {"directory": data["parquet"], "features": False}},
            {"data_sha256": None},
            {"fold": "schema", "fraction": 1},
        )
        if comp["columns"] != pipe.columns:
            raise ValueError(f"{name}: incompatible feature order")
        p = data["final_fit"]["parameters"][name]
        if set(p) != {
            "iterations",
            "depth",
            "learning_rate",
            "l2_leaf_reg",
            "random_strength",
            *DEVICE_FIELDS,
        }:
            raise ValueError(f"{name}: incompatible parameter schema")
        if device_options({k: p[k] for k in DEVICE_FIELDS}) != {
            "task_type": "GPU",
            "devices": "0",
            "gpu_ram_part": 0.70,
        }:
            raise ValueError(f"{name}: expected frozen GPU settings")
        if (
            type(p["iterations"]) is not int
            or not 1 <= p["iterations"] <= 1000
            or type(p["depth"]) is not int
            or not 1 <= p["depth"] <= 16
            or not all(0 <= p[k] < 1e6 for k in ("learning_rate", "l2_leaf_reg", "random_strength"))
            or p["learning_rate"] == 0
        ):
            raise ValueError(f"{name}: invalid CatBoost parameters")
    if set(data["candidates"]) != {CANDIDATE}:
        raise ValueError("Expected only Both E5-base")
    spec = data["candidates"][CANDIDATE]
    if (
        set(spec) != {"order", "weights", "method", "numerical_layout", "source"}
        or spec["order"] != list(COMPONENTS)
        or spec["weights"] != [0.5, 0.5]
        or spec["method"] != {"name": "rrf", "parameter": 10}
        or spec["numerical_layout"] != {"size": 9, "slots": [0, 2]}
    ):
        raise ValueError("Incompatible Both E5-base fusion")
    return data


def needs_text(features):
    return "F5" in features or "F6_BASE" in features


def check_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid SHA-256 in prepared data manifest")
    return value
