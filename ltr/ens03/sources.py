"""Read-only admission of historical CPU and promoted GPU predictions."""

import json
import sqlite3
from contextlib import chdir, closing
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import polars as pl

from ..catboost_device import matching_parameters
from ..data import KEY
from ..ensemble import canonical
from ..experiment import fingerprint
from ..feature_pipeline import keys_digest
from ..metrics import per_search
from ..optuna_protocol import fold_parameters
from ..release_config import WINDOWS
from ..release_recovery import HistoricalControl
from ..release_worker import frame_for
from ..runtime import digest
from ..screen import ordered_ids

DEVICE = {"task_type": "GPU", "devices": "0", "gpu_ram_part": 0.7}
REQUESTS = {
    "cat-classifier": (
        12,
        {
            "depth": 7,
            "learning_rate": 0.04168479878881253,
            "l2_leaf_reg": 2.463144789589723,
            "random_strength": 2.0975260312386657,
            "iterations_B": 600,
        },
    ),
    "yeti": (
        5,
        {
            "depth": 6,
            "learning_rate": 0.1946001132176902,
            "l2_leaf_reg": 5.2090024167387865,
            "random_strength": 2.9013957465193734,
            "iterations": 240,
        },
    ),
}


def read(path):
    return json.loads(path.read_bytes())


def check(condition, label):
    if not condition:
        raise ValueError(f"Incompatible or missing provenance: {label}")


def mlflow_record(root, rid, expected=None):
    with closing(
        sqlite3.connect((root / "artifacts/mlflow.db").as_uri() + "?mode=ro", uri=True)
    ) as db:
        row = db.execute(
            "SELECT status, artifact_uri FROM runs WHERE run_uuid=?", (rid,)
        ).fetchone()
        params = dict(db.execute("SELECT key,value FROM params WHERE run_uuid=?", (rid,)))
    check(row is not None and row[0] == "FINISHED", f"MLflow {rid}")
    check(all(params.get(k) == str(v) for k, v in (expected or {}).items()), f"MLflow params {rid}")
    uri = urlparse(row[1])
    check(uri.scheme == "file" and not uri.netloc, f"MLflow artifact URI {rid}")
    path = Path(url2pathname(uri.path)).resolve()
    check(path.is_relative_to(root / "artifacts"), f"MLflow path {rid}")
    return path


def by_trial(report, number):
    rows = [r for r in report["trials"] if r["trial"] == number and r["status"] == "COMPLETE"]
    check(len(rows) == 1, f"{report['study']} trial {number}")
    return rows[0]


def check_study(storage, study, trial):
    with closing(sqlite3.connect(storage.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """
            SELECT t.state, a.key, a.value_json FROM trial_user_attributes a
            JOIN trials t ON a.trial_id=t.trial_id JOIN studies s ON t.study_id=s.study_id
            WHERE s.study_name=? AND t.number=?
        """,
            (study, trial["trial"]),
        ).fetchall()
    attrs = {k: json.loads(v) for state, k, v in rows if state == "COMPLETE"}
    check(
        all(
            k in attrs and attrs[k] == trial[k]
            for k in ("effective_parameters", "mlflow_run", "folds")
        )
        and attrs.get("request") == trial.get("request"),
        f"SQLite trial {study}/{trial['trial']}",
    )


def gpu_lineage(root, name, spec, data_hash, raw_hash, release_sha, folds):
    bank = root / "artifacts/gpu-opt-01"
    stage = bank / "exp-gpu-01"
    model = spec["model"]
    screening_no, params = REQUESTS[name]
    lineage, parent = {}, None
    for phase, fraction in (("screening", 0.3), ("promotion", 0.5), ("confirm", 1.0)):
        report = read(stage / phase / model / "results.json")
        check(report["study"] == f"exp-gpu-01:{model}:{phase}", f"{model} study name")
        protocol = report["protocol"]
        expected = {
            "data_sha256": data_hash,
            "raw_sha256": raw_hash,
            "release_config_sha256": release_sha,
            "definition": fingerprint(spec),
            "device": DEVICE,
            "model": model,
            "phase": phase,
            "seed": 42,
            "threads": 4,
            "folds": folds,
            "fraction": fraction,
            "smoke_caps": None,
        }
        check(all(protocol.get(k) == v for k, v in expected.items()), f"{model}/{phase} protocol")
        if parent is None:
            trial = by_trial(report, screening_no)
        else:
            study, number = parent
            matches = [
                r
                for r in report["trials"]
                if r["status"] == "COMPLETE"
                and r.get("request", {}).get("source_study") == study
                and r.get("request", {}).get("source_trial") == number
            ]
            check(len(matches) == 1, f"{model}/{phase} parent trial")
            trial = matches[0]
        check(trial["effective_parameters"] == params, f"{model}/{phase} parameters")
        check_study(bank / "studies.sqlite3", report["study"], trial)
        mlflow_record(
            root, trial["mlflow_run"], {"study": report["study"], "trial": trial["trial"]}
        )
        lineage[phase] = {
            "study": report["study"],
            "trial": trial["trial"],
            "mlflow_run": trial["mlflow_run"],
        }
        parent = report["study"], trial["trial"]
    ctl = stage / "control" / model
    plan = read(ctl / "control-plan.json")
    frozen = [r for r in plan["finalists"] if r["trial"] == trial["trial"]]
    record = read(ctl / f"trial-{trial['trial']}.json")
    check(
        plan["study"] == parent[0]
        and len(frozen) == 1
        and record["status"] == "FINISHED"
        and all(record[k] == v for k, v in frozen[0].items())
        and record["ab_ndcg"] == trial["value"]
        and record["parameters"] == params,
        f"{model}/control frozen finalist",
    )
    mlflow_record(root, record["mlflow_run"], {"ab_study": parent[0], "ab_trial": parent[1]})
    lineage["control"] = {"confirm_trial": parent[1], "mlflow_run": record["mlflow_run"]}
    return lineage, trial["folds"] | record["folds"], protocol["code_sha256"]


def find_cpu_runner(root, rid):
    matches = [
        p.parent
        for p in (root / "artifacts/experiments").glob("*/*/result.json")
        if read(p).get("run_id") == rid
    ]
    check(len(matches) == 1, f"CPU runner {rid}")
    return matches[0]


def verify_runner(
    root,
    directory,
    source,
    spec,
    window,
    fold,
    truth,
    train,
    identity,
    *,
    anchor=None,
    gpu_params=None,
    code=None,
):
    row, job = read(directory / "result.json"), read(directory / "job.json")
    rid = source["run_id"]
    conf = job["config"]
    fit = row["params"]
    check(
        row["status"] == "FINISHED"
        and row["run_id"] == rid
        and row["fold"] == fold
        and row["model"] == spec["model"]
        and row["fraction"] == 1
        and job["combination"]["parameters"] == row["parameters"] == source["parameters"]
        and row["identity"] == job["identity"]
        and all(row["identity"].get(k) == v for k, v in identity.items())
        and fingerprint(conf) == row["identity"]["config_sha256"]
        and job["runtime"]["screen"]["folds"][fold] == window
        and "smoke" not in job["runtime"]
        and conf["seed"] == 42
        and not conf["early_stopping"]["enabled"]
        and row["feature_columns"] == spec["columns"]
        and conf["features"] == spec["features"]
        and conf["nlp"] == spec["nlp"]
        and conf.get("objective") is None
        and fit["train_days"] == window["train_days"]
        and fit["validation_day"] == window["validation_day"]
        and fit["train_searches"] == train["searches"]
        and fit["train_rows"] == train["rows"]
        and fit["valid_searches"] == truth["search_id"].n_unique()
        and fit["valid_rows"] == len(truth),
        f"{spec['model']}/{fold} runner definition and cohorts",
    )
    archive = mlflow_record(
        root,
        rid,
        {
            "fold": fold,
            "fraction": 1.0,
            "data_sha256": identity["data_sha256"],
            "train_days": window["train_days"],
            "config_sha256": row["identity"]["config_sha256"],
        },
    )
    check(read(archive / "result.json") == row, f"{rid} MLflow result artifact")
    if gpu_params is not None:
        expected = fold_parameters(spec["model"], gpu_params)["B" if fold == "control" else fold]
        expected_loss = "MultiClass" if spec["model"] == "cat_multi" else "YetiRank"
        actual = row["effective_model_parameters"]
        check(
            row["identity"]["code_sha256"] == code
            and conf["device"] == DEVICE
            and row["parameters"] == expected
            and matching_parameters(actual, expected | DEVICE | {"loss_function": expected_loss})
            and row["train_searches_sha256"] == source["train_sha256"] == train["search_sha256"],
            f"{rid} GPU fit and train hash",
        )
    else:
        check(
            conf.get("device", {"task_type": "CPU"}) == {"task_type": "CPU"}, f"{rid} CPU backend"
        )
    path = directory / "predictions.parquet"
    sha = digest(path)
    if anchor is not None:
        check(
            anchor["run_id"] == rid and sha == anchor["artifact_sha256"],
            f"{rid} prediction SHA-256",
        )
    pred = canonical(pl.read_parquet(path, columns=[*KEY, "target", "score"]), rid, target=True)
    check(pred.select(*KEY, "target").equals(truth), f"{rid} candidate keys and labels")
    groups = per_search(pred)
    saved = pl.read_parquet(directory / "groups.parquet")
    check(
        groups.select("search_id", "contact").equals(saved.select("search_id", "contact"))
        and np.allclose(groups["ndcg"], saved["ndcg"], rtol=0, atol=1e-14)
        and np.isclose(groups["ndcg"].mean(), row["metrics"]["ndcg"], rtol=0, atol=1e-14),
        f"{rid} per-search metric",
    )
    if gpu_params is not None:
        check(
            keys_digest(groups, ["search_id", "contact"])
            == row["cohort_sha256"]
            == source["cohort_sha256"],
            f"{rid} cohort hash",
        )
    return pred, {
        "run_id": rid,
        "prediction_sha256": sha,
        "prediction_checksum": "archived-ensemble" if anchor else "new-snapshot",
        "runner_result_sha256": digest(directory / "result.json"),
        "train": train,
        "parameters": row["parameters"],
        "feature_order_sha256": fingerprint(spec["columns"]),
    }


def train_info(data, days):
    frame = pl.scan_parquet(data).filter(pl.col("day").is_in(days)).select("search_id").collect()
    ordered = ordered_ids(frame, 42, "volume")
    return {
        "days": days,
        "rows": len(frame),
        "searches": len(ordered),
        "search_sha256": keys_digest(pl.DataFrame({"search_id": ordered}), ["search_id"]),
    }


def cpu_control(cpu, historical, verified, spec, release_path, data, truth):
    plan = read(verified / "control/plan.json")
    release = read(verified / "control/candidates/pairs-ab.json")
    check(
        plan["config"] == spec
        and plan["config_sha256"] == release["config_sha256"] == digest(release_path)
        and plan["train_hashes"] == release["train_hashes"] == data[1]
        and release["status"] == "FINISHED"
        and plan["windows"] == release["windows"] == list(WINDOWS["control"][:2])
        and digest(verified / "control/candidates/pairs-ab-groups.parquet") == release["sha256"],
        "verified RELEASE-02 plan and aggregate",
    )
    with chdir(cpu):
        bridge = HistoricalControl(historical, plan, data)
    train = frame_for(data[0], [0, 1, 2], labeled=True)
    selected = keys_digest(train, train.columns)
    train_rows = len(train)
    del train
    records, scores = {}, {}
    for name in REQUESTS:
        run = bridge.use(spec, plan, verified / "control", name)
        anchored = release["components"][name]
        check(
            all(run[k] == anchored[k] for k in ("fit", "prediction", "provenance"))
            and run["fit"]["selected_rows_sha256"] == selected
            and run["fit"]["rows"] == train_rows,
            f"{name} historical component and train cohort",
        )
        path = run["directory"] / (run["job"]["prediction_name"] + ".parquet")
        pred = canonical(pl.read_parquet(path), name, target=True)
        check(pred.select(*KEY, "target").equals(truth), f"{name} historical labels")
        scores[name] = pred
        records[name] = {
            "prediction_sha256": run["prediction"]["sha256"],
            "model_sha256": run["fit"]["sha256"],
            "prediction_checksum": "historical-model-and-verified-release",
            "selected_train_rows_sha256": selected,
            "train_rows": train_rows,
            "feature_order_sha256": fingerprint(run["fit"]["columns"]),
            "git_commit": run["provenance"]["git_commit"],
        }
    return scores, records
