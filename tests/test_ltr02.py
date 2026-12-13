import json
import os

import joblib
import numpy as np
import polars as pl
import pytest
from catboost import CatBoostRanker, Pool
from catboost.utils import eval_metric
from scipy.special import logsumexp

from ltr.ensemble import align, apply_spec, blend
from ltr.ltr02.objectives import normalized_target
from ltr.ltr02.protocol import definition, experiments, make_jobs, settings
from ltr.ltr02.report import BASE, candidate_specs
from ltr.screen_models import ModelData, fit


def test_qsm_target_weights_match_native_metric():
    labels = np.array([3, 1, 0, 1, 0, 0, 0])
    scores = np.array([2, 0.1, 0.3, 0, 1, 4, 0])
    normalized = normalized_target(labels, [3, 2, 2])
    gain = 3 + 1 / np.log2(3)
    np.testing.assert_allclose(normalized, [3 / gain, 1 / gain, 0, 1, 0, 0, 0])
    assert np.count_nonzero(normalized[5:]) == 0
    for target in (labels, normalized):
        expected = sum(
            -y @ (x - logsumexp(x))
            for x, y in zip(np.split(scores, [3, 5]), np.split(target, [3, 5]), strict=True)
        )
        actual = eval_metric(target, scores, "QuerySoftMax", group_id=[0, 0, 0, 1, 1, 2, 2])[0]
        assert actual == pytest.approx(expected / target.sum(), abs=1e-8)
    many = np.array([3] * 12)
    assert normalized_target(many, [12])[0] == pytest.approx(
        1 / np.sum(1 / np.log2(np.arange(2, 12)))
    )


def model_data():
    rows = 60
    return pl.DataFrame(
        {
            "search_id": [f"s{i // 6}" for i in range(rows)],
            "item_id": [str(i) for i in range(rows)],
            "category": [i % 4 for i in range(rows)],
            "location_id": [i % 5 for i in range(rows)],
            "pctr": [(i % 37) / 37 for i in range(rows)],
            "target": [0, 1, 3, 0, 1, 0] * 10,
        }
    )


def test_pairlogit_automatic_pairs_match_explicit_within_group():
    d = ModelData("cat_yeti", model_data(), columns=["pctr"])
    y = d.y["train"]
    ids = np.repeat(np.arange(10), 6)
    pairs = [
        (i, j) for i in range(len(y)) for j in range(len(y)) if ids[i] == ids[j] and y[i] > y[j]
    ]
    options = {
        "iterations": 6,
        "depth": 3,
        "learning_rate": 0.1,
        "random_seed": 42,
        "verbose": False,
        "thread_count": 4,
        "loss_function": "PairLogit",
        "allow_writing_files": False,
    }
    explicit = Pool(d.x["train"], y, group_id=ids, pairs=pairs)
    a = CatBoostRanker(**options).fit(explicit)
    b = fit(d, 6, 4, 42, hyperparameters={"depth": 3}, ranking_loss="pairlogit")
    np.testing.assert_allclose(a.predict(d.x["train"]), b.predict(d.x["train"]), atol=1e-10)


def test_job_matrix_keeps_sampling_seed_and_feature_order(tmp_path, monkeypatch):
    cfg, release = settings()
    from ltr.ltr02 import protocol

    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    for name in experiments("seed", [], cfg):
        jobs = list(make_jobs("seed", name, cfg, release, tmp_path / "train.parquet", {}))
        assert len(jobs) == 2
        for _, row, conf, rt, _, spec, _ in jobs:
            assert rt["screen"]["seed"] == 42 and row["model_seed"] in (123, 2026)
            assert conf["features"] == spec["features"] and row["fraction"] == 1
            assert spec["columns"] == definition(name, cfg, release)[0]["columns"]
    for variant in experiments("screening", [], cfg):
        jobs = list(make_jobs("screening", variant, cfg, release, tmp_path / "train.parquet", {}))
        assert [(row["fraction"], conf["ranking_loss"]) for _, row, conf, *_ in jobs] == [
            (0.3, variant)
        ] * 2


def test_seed_family_equal_mass_and_release_application():
    cfg, _ = settings()
    names = set(BASE) | set(experiments("seed", [], cfg))
    specs = candidate_specs(names, cfg)
    nested = specs["both-seeds"]
    assert sum(
        w
        for n, w in zip(nested["order"], nested["weights"], strict=True)
        if n.startswith("classifier")
    ) == pytest.approx(0.5)
    keys = pl.DataFrame({"search_id": ["a", "a", "a"], "item_id": ["1", "2", "3"]})
    frames = {
        n: keys.with_columns(pl.Series("score", s))
        for n, s in zip(
            sorted(names),
            [
                [1.0, 2.0, 3.0],
                [11.0, -2.0, -3.0],
                [0.0, 2.0, 4.0],
                [4.0, 5.0, 6.0],
                [-2.0, 0.0, 1.0],
                [2.0, 1.0, 0.0],
            ],
            strict=True,
        )
    }
    f = align(frames, target=False)
    grouped = {
        k: keys.with_columns(pl.Series("score", blend(f, specs[k + "-seeds"])))
        for k in ("classifier", "yeti")
    }
    independent = apply_spec(
        {
            "order": ["classifier", "yeti"],
            "weights": [0.5, 0.5],
            "method": {"name": "rrf", "parameter": 10},
        },
        grouped,
    )
    actual = apply_spec(nested, frames)
    np.testing.assert_array_equal(actual["score"], independent["score"])


def test_runner_skips_completed_job(tmp_path, monkeypatch):
    from ltr.experiment import run_combination

    result = {"status": "FINISHED", "run_id": "synthetic"}
    (tmp_path / "result.json").write_text(json.dumps(result))
    monkeypatch.setattr(
        "subprocess.run", lambda *a, **k: pytest.fail("completed job launched again")
    )
    assert run_combination(tmp_path, {}, None, {}, {}, {}, resume=True) == result


@pytest.mark.skipif(os.environ.get("LTR02_TEST_GPU") != "1", reason="Enable with LTR02_TEST_GPU=1")
@pytest.mark.parametrize(
    "kind", ["qsm-raw", "qsm-idcg", "pairlogit", "classifier-s123", "yeti-s2026"]
)
def test_gpu_objective_seed_and_reload(tmp_path, kind):
    from ltr.catboost_device import fitted_parameters, matching_parameters
    from ltr.ltr02.objectives import LOSSES
    from ltr.optuna_protocol import fold_parameters
    from ltr.screen_models import predict

    frame = model_data()
    cfg, release = settings()
    spec, params, device, seed, loss = definition(kind, cfg, release)
    d = ModelData(spec["model"], frame, columns=["pctr", "category", "location_id"])
    requested = fold_parameters(spec["model"], params)["A"].copy()
    requested.pop("iterations")
    actual = fit(d, 3, 4, seed, hyperparameters=requested | device, ranking_loss=loss)
    expected = (
        LOSSES[loss] if loss else {"cat_multi": "MultiClass", "cat_yeti": "YetiRank"}[spec["model"]]
    )
    assert matching_parameters(
        fitted_parameters(actual), requested | device | {"loss_function": expected}
    )
    assert actual.random_seed_ == seed and actual.get_cat_feature_indices() == [1, 2]
    assert np.array_equal(d.y["train"], frame["target"].to_numpy())
    path = tmp_path / "model.joblib"
    joblib.dump(actual, path)
    np.testing.assert_array_equal(
        predict(actual, d, "train"), predict(joblib.load(path), d, "train")
    )


def test_release_nested_ranker_seeds_fit_and_restore(tmp_path):
    import yaml
    from test_release import cli, synthetic_release

    config, _ = synthetic_release(tmp_path)
    base = yaml.safe_load(config.read_text(encoding="utf-8"))
    ranker = {"model": "cat_yeti", "features": ["F0"], "ranking_loss": "qsm-idcg"}
    base["components"] = {
        "qsm-a": ranker | {"seed": 123},
        "qsm-b": ranker | {"seed": 2026},
        "classifier": {"model": "cat_multi", "features": ["F0"]},
    }
    base["final_fit"]["parameters"] = {k: {"iterations": 2} for k in base["components"]}
    base["candidates"] = {
        "nested": {
            "order": ["qsm-a", "qsm-b", "classifier"],
            "weights": [0.25, 0.25, 0.5],
            "method": {"name": "rrf", "parameter": 10},
            "families": {
                "rankers": {"order": ["qsm-a", "qsm-b"], "method": {"name": "rrf", "parameter": 10}}
            },
        }
    }
    base["fingerprint_scope"] = "recursive"
    config.write_text(yaml.safe_dump(base), encoding="utf-8")
    out = tmp_path / "release"
    cli(config, out, "fit", "nested")
    files = list((out / "final/components").glob("*/fit.json"))
    assert len(files) == 3
    fits = [json.loads(p.read_bytes()) for p in files]
    qsm = [f for f in fits if f["component"]["model"] == "cat_yeti"]
    assert {f["estimator_parameters"]["model"]["random_seed"] for f in qsm} == {123, 2026}
    assert all(f["estimator_parameters"]["model"]["loss_function"] == "QuerySoftMax" for f in qsm)
    before = {f: f.read_bytes() for f in files}
    cli(config, out, "fit", "nested")
    assert all(p.read_bytes() == b for p, b in before.items())
    cli(config, out, "infer", "nested")
    assert (out / "final/candidates/nested-scores.parquet").exists()


def test_synthetic_runner_logs_objective_and_resumes(tmp_path):
    import yaml
    from test_release import synthetic_release

    from ltr.experiment import fingerprint, run_combination, runtime
    from ltr.experiment_config import load
    from ltr.runtime import digest

    synthetic_release(tmp_path)
    config_path = tmp_path / "runner.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "id": "ltr02-smoke",
                "title": "Synthetic ranking",
                "hypothesis": "Worker applies model seed",
                "models": {"cat_yeti": {"params": {"iterations": 2}}},
                "features": ["F0"],
                "folds": ["A"],
                "fractions": [1.0],
                "threads": 4,
                "cache": {"directory": str(tmp_path / "parquet")},
                "resources": {"memory_limit_gb": 24},
            }
        ),
        encoding="utf-8",
    )
    config, matrix = load(config_path)
    config["ranking_loss"] = "qsm-idcg"
    row = matrix[0] | {"model_seed": 2026}
    rt = runtime(config) | {"optuna_protocol": True, "output": str(tmp_path / "tracking")}
    ident = {
        "data_sha256": "synthetic",
        "git_commit": "synthetic",
        "code_sha256": "synthetic",
        "config_sha256": fingerprint(config),
    }
    folder = tmp_path / "worker"
    result = run_combination(folder, row, None, ident, config, rt, resume=True)
    assert result["status"] == "FINISHED" and result["params"]["seed"] == 42
    assert result["effective_model_parameters"]["random_seed"] == 2026
    assert result["effective_model_parameters"]["loss_function"] == "QuerySoftMax"
    assert result["prediction_sha256"] == digest(folder / "predictions.parquet")
    labels = pl.read_parquet(folder / "predictions.parquet")["target"]
    assert sorted(labels.unique()) == [0, 1, 3]
    assert run_combination(folder, row, None, ident, config, rt, resume=True) == result
