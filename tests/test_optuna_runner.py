import numpy as np
import optuna
import polars as pl
import pytest
from optuna.trial import TrialState

from ltr import optuna_study
from ltr.optuna_protocol import FoldFailed, aggregate, baseline, fold_parameters, runner_yaml
from ltr.optuna_study import open_study, run_trials


def test_objective_weights_and_baseline():
    a = {
        "status": "FINISHED",
        "ndcg": 0.1,
        "contact_ndcg": None,
        "no_contact_ndcg": 0.1,
        "positive_searches": 2,
        "contact_searches": 0,
        "fit_seconds": 4,
        "peak_bytes": 100,
    }
    b = a | {
        "ndcg": 0.4,
        "contact_ndcg": 0.9,
        "no_contact_ndcg": 0.3,
        "positive_searches": 4,
        "contact_searches": 2,
        "fit_seconds": 6,
        "peak_bytes": 80,
    }
    assert aggregate({"A": a, "B": b}) == pytest.approx(
        {
            "ndcg": 0.3,
            "contact_ndcg": 0.9,
            "no_contact_ndcg": 0.2,
            "positive_searches": 6,
            "contact_searches": 2,
            "fit_seconds": 10,
            "peak_bytes": 100,
        }
    )
    with pytest.raises(FoldFailed):
        aggregate({"A": a})
    assert fold_parameters("cat_yeti", baseline("cat_yeti"))["B"]["l2_leaf_reg"] == 0
    assert fold_parameters("cat_multi", baseline("cat_multi"))["A"]["iterations"] == 200
    cfg = runner_yaml(
        {"seed": 42, "threads": 4, "memory_limit_gb": 24},
        "cat_multi",
        {"features": ["F0"], "nlp": {}},
        baseline("cat_multi"),
        "screening",
        "data/processed/train.parquet",
    )
    assert cfg["save"] == {"predictions": True, "weights": False}
    assert cfg["fractions"] == [0.30]


def test_sqlite_resume_reuses_success_and_rejects_identity_change(tmp_path, monkeypatch):
    cfg = {"seed": 42, "startup_trials": 2}
    identity = {"data": "example", "model": "cat_yeti"}
    storage = f"sqlite:///{(tmp_path / 'test.sqlite3').as_posix()}"
    study = open_study(storage, "resume", identity, create=True)
    spec = {"kind": "baseline", "parameters": baseline("cat_yeti")}
    folds_ran, cached, statuses = [], {}, []
    failed_once = False

    def fake_fit(cfg, spec, identity, model, params, phase, folder, deadline, on_fold):
        nonlocal failed_once
        folds = {}
        for f in ("A", "B"):
            key = (tuple(params.items()), f)
            if key not in cached:
                folds_ran.append(key)
                if f == "B" and params != baseline(model) and not failed_once:
                    failed_once = True
                    on_fold(f, {"status": "FAILED"})
                    raise FoldFailed("fixture training failure")
                cached[key] = {
                    "status": "FINISHED",
                    "run_id": f"fixture-{len(folds_ran)}",
                    "ndcg": 0.2,
                    "contact_ndcg": 0.2,
                    "no_contact_ndcg": 0.2,
                    "positive_searches": 3,
                    "contact_searches": 1,
                    "fit_seconds": 1,
                    "peak_bytes": 100,
                    "cohort_sha256": f,
                    "train_sha256": f,
                }
            folds[f] = dict(cached[key])
            on_fold(f, folds[f])
        return folds

    monkeypatch.setattr(optuna_study, "fit_folds", fake_fit)

    def invoke(study, resume, cap=2):
        run_trials(
            study,
            [spec],
            cap,
            cfg,
            {},
            {},
            "screening",
            "cat_yeti",
            tmp_path,
            float("inf"),
            resume,
            lambda trial, status, *_: statuses.append((trial.number, status)),
        )

    invoke(study, False)
    first, failure = study.trials
    assert (first.state, failure.state) == (TrialState.COMPLETE, TrialState.FAIL)
    assert failure.user_attrs["folds"]["A"]["status"] == "FINISHED"
    with pytest.raises(ValueError, match="--resume"):
        invoke(study, False)
    restored = open_study(storage, "resume", identity, create=False)
    invoke(restored, True)
    replay = restored.trials[-1]
    assert replay.user_attrs["retry_of"] == failure.number
    assert replay.params == failure.params
    assert replay.state == TrialState.COMPLETE
    assert replay.user_attrs["folds"]["A"]["run_id"] == failure.user_attrs["folds"]["A"]["run_id"]
    assert len(folds_ran) == 5
    assert len(statuses) == 3
    invoke(restored, True, 3)
    assert len(optuna_study.latest_trials(restored)) == 3
    with pytest.raises(ValueError, match="Incompatible study"):
        open_study(storage, "resume", identity | {"data": "changed"}, create=True)


def test_interrupted_slot_requeues_without_new_logical_slot():
    study = optuna.create_study()
    trial = study.ask()
    trial.set_user_attr("slot", 0)
    trial.set_user_attr("request", {"kind": "baseline", "parameters": baseline("cat_yeti")})
    optuna_study.recover(study)
    latest = optuna_study.latest_trials(study)
    assert set(latest) == {0}
    assert latest[0].state == TrialState.WAITING
    assert latest[0].user_attrs["retry_of"] == trial.number
    assert study.trials[0].state == TrialState.FAIL


def test_promotion_freezes_unique_challengers_and_excludes_baseline():
    from ltr.optuna_study import fixed_plan

    parent = optuna.create_study(direction="maximize")
    parent.set_user_attr("protocol", {"model": "cat_yeti"})
    base = baseline("cat_yeti")
    for kind, params, value in [
        ("baseline", base, 0.30),
        ("candidate", base | {"depth": 7}, 0.31),
        ("candidate", base | {"depth": 7}, 0.29),
        ("candidate", base | {"depth": 5}, 0.28),
    ]:
        parent.add_trial(
            optuna.trial.create_trial(
                value=value, user_attrs={"kind": kind, "effective_parameters": params}
            )
        )
    stage = optuna.create_study()
    cfg = {"promotion_candidates": 5}
    plan = fixed_plan(stage, parent, "cat_yeti", "promotion", cfg)
    assert [row["parameters"]["depth"] for row in plan] == [6, 7, 5]
    parent.add_trial(
        optuna.trial.create_trial(
            value=0.40,
            user_attrs={"kind": "candidate", "effective_parameters": base | {"depth": 4}},
        )
    )
    assert fixed_plan(stage, parent, "cat_yeti", "promotion", cfg) == plan


@pytest.mark.parametrize("model", ["cat_multi", "cat_yeti"])
def test_actual_native_baseline_matches_explicit_parameters(model):
    from ltr.screen_models import ModelData, fit, predict

    frame = pl.DataFrame(
        {
            "search_id": [f"q{i // 4}" for i in range(32)],
            "price": [float(i % 7) for i in range(32)],
            "target": [0, 3, 0, 1] * 8,
        }
    )
    data = ModelData(model, frame, columns=["price"], valid=frame)
    historical = fit(data, 4, 4, 42)
    options = fold_parameters(model, baseline(model))["A"]
    options.pop("iterations")
    explicit = fit(data, 4, 4, 42, hyperparameters=options)
    np.testing.assert_allclose(
        predict(historical, data, "valid"), predict(explicit, data, "valid"), atol=1e-12, rtol=0
    )
