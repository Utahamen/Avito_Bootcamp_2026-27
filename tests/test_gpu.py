import optuna
import pytest

from ltr.catboost_device import device_options, matching_parameters
from ltr.gpu_cli import CASES, verify_cpu_fold
from ltr.optuna_protocol import baseline, fold_parameters, model_specs
from ltr.optuna_study import descriptor, open_study


def test_gpu_options_and_string_safe_effective_parameters():
    assert device_options({}) == {"task_type": "CPU"}
    expected = {"task_type": "GPU", "devices": "0", "gpu_ram_part": 0.7}
    assert device_options({"task_type": "GPU"}) == expected
    assert matching_parameters(expected | {"l2_leaf_reg": 1e-20}, expected | {"l2_leaf_reg": 0})
    assert not matching_parameters(expected | {"task_type": "CPU"}, expected)
    assert not matching_parameters(expected | {"devices": 0}, expected)
    for invalid in (
        {"devices": "0"},
        {"task_type": "CUDA"},
        {"task_type": "GPU", "devices": 0},
        {"task_type": "GPU", "gpu_ram_part": 1.5},
    ):
        with pytest.raises(ValueError):
            device_options(invalid)


def test_gpu_identity_rejects_reuse_of_cpu_study():
    storage = optuna.storages.InMemoryStorage()
    cfg = {"seed": 42, "threads": 4, "memory_limit_gb": 24, "startup_trials": 3}
    cpu = descriptor({}, cfg, "cat_yeti", "screening", {})
    gpu = descriptor(
        {}, cfg | {"device": device_options({"task_type": "GPU"})}, "cat_yeti", "screening", {}
    )
    assert cpu["device"] == {"task_type": "CPU"}
    assert cpu["study_config_sha256"] != gpu["study_config_sha256"]
    open_study(storage, "fixed", cpu, create=True)
    with pytest.raises(ValueError, match="Incompatible study"):
        open_study(storage, "fixed", gpu, create=True)


def test_benchmark_rejects_changed_validation_cohort(tmp_path, monkeypatch):
    from ltr import gpu_cli
    from ltr.experiment_config import FOLDS

    spec = model_specs("configs/release/release-01.yaml")["cat_yeti"]
    cpu = {
        "runner_key": "test",
        "runner_experiment": "fixture",
        "run_id": "sample",
        "parameters": fold_parameters("cat_yeti", baseline("cat_yeti"))["A"],
        "cohort_sha256": "a",
        "train_sha256": "b",
        "train_searches": 2,
        "validation_searches": 3,
    }
    result = {
        "status": "FINISHED",
        "run_id": "sample",
        "feature_columns": spec["columns"],
        "effective_model_parameters": cpu["parameters"],
    }
    job = {
        "config": {"nlp": spec["nlp"], "threads": 4, "seed": 42},
        "runtime": {"screen": {"folds": FOLDS}},
        "combination": {"fold": "A", "fraction": 0.30},
    }
    monkeypatch.setattr(gpu_cli, "read", lambda path: result if path.name == "result.json" else job)
    assert verify_cpu_fold(tmp_path, cpu, cpu, spec).name == "test"
    with pytest.raises(ValueError, match="comparable cohort"):
        verify_cpu_fold(tmp_path, cpu | {"cohort_sha256": "changed"}, cpu, spec)


def test_fixed_trial_parameters():
    assert fold_parameters("cat_multi", CASES["classifier-trial-4"][2])["A"]["iterations"] == 300
    assert fold_parameters("cat_yeti", CASES["yeti-trial-3"][2])["B"]["iterations"] == 40
