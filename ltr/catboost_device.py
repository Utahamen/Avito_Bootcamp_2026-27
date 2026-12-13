"""CatBoost execution settings and verification."""

import math
import re

DEVICE_FIELDS = {"task_type", "devices", "gpu_ram_part"}


def device_options(raw):
    if not isinstance(raw, dict) or set(raw) - DEVICE_FIELDS:
        raise ValueError("Invalid CatBoost device settings")
    task = raw.get("task_type", "CPU")
    if task not in ("CPU", "GPU"):
        raise ValueError("CatBoost task_type must be CPU or GPU")
    if task == "CPU":
        if set(raw) - {"task_type"}:
            raise ValueError("devices and gpu_ram_part require GPU")
        return {"task_type": "CPU"}
    devices = raw.get("devices", "0")
    part = raw.get("gpu_ram_part", 0.70)
    if not isinstance(devices, str) or re.fullmatch(r"[0-9]+", devices) is None:
        raise ValueError("Specify a single GPU ordinal as a quoted string")
    if type(part) not in (int, float) or not 0 < part <= 1:
        raise ValueError("gpu_ram_part must be in (0, 1]")
    return {"task_type": "GPU", "devices": devices, "gpu_ram_part": float(part)}


def matching_parameters(actual, expected):
    return all(
        k in actual
        and (
            actual[k] == v
            if isinstance(v, str)
            else type(actual[k]) in (int, float)
            and math.isclose(actual[k], v, rel_tol=1e-6, abs_tol=1e-12)
        )
        for k, v in expected.items()
    )


def fitted_parameters(model):
    actual = model.get_all_params()
    result = {
        k: actual[k]
        for k in (
            "task_type",
            "depth",
            "learning_rate",
            "l2_leaf_reg",
            "random_strength",
            "iterations",
            "loss_function",
        )
    }
    for k in ("devices", "gpu_ram_part"):
        if k in model.get_params():
            result[k] = model.get_params()[k]
    return result
