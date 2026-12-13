import json
import sqlite3

import polars as pl
import pytest

from ltr.ens03.sources import by_trial, check_study, train_info
from ltr.ensemble import align, blend
from ltr.metrics import per_search
from ltr.screen_report import paired


def test_screening_identity_lookup_rejects_missing_or_ambiguous():
    complete = {"trial": 12, "status": "COMPLETE", "effective_parameters": {"depth": 7}}
    report = {
        "study": "screening",
        "trials": [
            {"trial": 1, "status": "COMPLETE"},
            {"trial": 12, "status": "FAIL"},
            complete,
        ],
    }
    assert by_trial(report, 12) == complete
    with pytest.raises(ValueError, match="screening trial 5"):
        by_trial(report, 5)
    with pytest.raises(ValueError, match="screening trial 12"):
        by_trial(report | {"trials": [complete, complete]}, 12)


def test_optuna_sqlite_lineage_rejects_metadata_mismatch(tmp_path):
    path = tmp_path / "study.sqlite3"
    trial = {
        "trial": 2,
        "effective_parameters": {"depth": 6},
        "mlflow_run": "trial",
        "folds": {"A": {"run_id": "a"}},
        "request": {"source_trial": 5},
    }
    with sqlite3.connect(path) as db:
        db.executescript("""
          CREATE TABLE studies (study_id INTEGER, study_name TEXT);
          CREATE TABLE trials (trial_id INTEGER, study_id INTEGER, number INTEGER, state TEXT);
          CREATE TABLE trial_user_attributes (trial_id INTEGER, key TEXT, value_json TEXT);
          INSERT INTO studies VALUES (1,'confirm');
          INSERT INTO trials VALUES (11,1,2,'COMPLETE');
        """)
        db.executemany(
            "INSERT INTO trial_user_attributes VALUES (11,?,?)",
            [(k, json.dumps(v)) for k, v in trial.items() if k != "trial"],
        )
    saved = path.read_bytes()
    check_study(path, "confirm", trial)
    with pytest.raises(ValueError, match="SQLite trial"):
        check_study(path, "confirm", trial | {"request": {"source_trial": 12}})
    assert saved == path.read_bytes()


def test_training_cohort_hash_uses_only_requested_days(tmp_path):
    path = tmp_path / "train.parquet"
    frame = pl.DataFrame({"search_id": ["q3", "q1", "q1", "q2"], "day": [4, 0, 0, 1]})
    frame.write_parquet(path)
    a = train_info(path, [0, 1])
    frame.reverse().write_parquet(path)
    assert a == train_info(path, [0, 1])
    assert (a["rows"], a["searches"]) == (3, 2)
    assert a["search_sha256"] != train_info(path, [0])["search_sha256"]


def test_control_rrf_rejects_label_mismatch_and_keeps_real_scope():
    frame = pl.DataFrame(
        {"search_id": ["q", "q"], "item_id": ["b", "a"], "target": [0, 3], "score": [0.1, 0.9]}
    )
    with pytest.raises(ValueError, match="target differs"):
        align({"cpu": frame, "gpu": frame.with_columns((3 - pl.col("target")).alias("target"))})
    aligned = align({"cpu": frame, "gpu": frame.reverse()})
    score = blend(
        aligned,
        {
            "order": ["cpu", "gpu"],
            "weights": [0.5, 0.5],
            "method": {"name": "rrf", "parameter": 10},
        },
    )
    groups = per_search(aligned.with_columns(pl.Series("score", score)))
    assert groups["ndcg"].to_list() == [1.0]
    assert paired([groups], [groups], 42, 100) == {"delta": 0.0, "low": 0.0, "high": 0.0}
