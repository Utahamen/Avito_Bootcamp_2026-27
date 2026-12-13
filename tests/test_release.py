import csv
import gzip
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

from ltr.data import SCHEMA
from ltr.ensemble import KEY, align, blend
from ltr.metrics import per_search, summarize
from ltr.models import model_matrix
from ltr.regression import assert_score_match, require_sha
from ltr.release_config import CANDIDATE, DEFAULT, load_release
from ltr.release_submission import validate_submission
from ltr.release_worker import batches, content_key, state_for
from ltr.runtime import digest


def test_frozen_configuration_and_exact_rrf():
    cfg = load_release(DEFAULT)
    assert digest(DEFAULT) == "074b81557d0b5e95635f298a92a6bdfc84882f5ba7ba8c99c8894476db39bc85"
    names = cfg["candidates"][CANDIDATE]["order"]
    assert [len(cfg["components"][n]["columns"]) for n in names] == [239, 158]
    keys = pl.DataFrame({"search_id": ["a", "a", "a", "b"], "item_id": ["1", "2", "3", "1"]})
    scores = align(
        {
            k: keys.with_columns(pl.Series("score", x)).reverse()
            for k, x in zip(names, ([1.0, 2.0, 2.0, 0.0], [3.0, 1.0, 1.0, 5.0]), strict=True)
        },
        target=False,
    )
    ranks1 = np.array([3.0, 1.5, 1.5, 1.0])
    ranks2 = np.array([1.0, 2.5, 2.5, 1.0])
    full = np.zeros((9, len(keys)))
    full[0] = 1 / (10 + ranks1)
    full[2] = 1 / (10 + ranks2)
    weights = np.zeros(9)
    weights[[0, 2]] = 0.5
    np.testing.assert_array_equal(blend(scores, cfg["candidates"][CANDIDATE]), weights @ full)
    matrix, _ = model_matrix(pl.DataFrame({"category": [16777216, 16777217]}), ["category"])
    assert matrix["category"].tolist() == ["16777216", "16777217"]
    assert [len(f) for f in batches(keys, 2)] == [3, 1]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "nan", "infinite", "extra", "order"])
def test_submission_rejects_incompatible_predictions(bad):
    score = pl.DataFrame(
        {"search_id": ["01", "01"], "item_id": ["002", "010"], "score": [0.0, 1.0]}
    )
    keys = score.drop("score")
    broken = {
        "missing": score.head(1),
        "duplicate": pl.concat([score, score.head(1)]),
        "nan": score.with_columns(pl.lit(float("nan")).alias("score")),
        "infinite": score.with_columns(pl.lit(float("inf")).alias("score")),
        "extra": score.with_columns(pl.lit(1).alias("extra")),
        "order": score.reverse(),
    }[bad]
    with pytest.raises(ValueError):
        validate_submission(broken, keys, keys, ordered=True)


def test_reference_does_not_accept_numerical_or_hash_changes(tmp_path):
    p = tmp_path / "model.test"
    p.write_bytes(b"synthetic model")
    sha = digest(p)
    require_sha(p, sha)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        require_sha(p, sha)
    a = pl.DataFrame({"search_id": ["s"], "item_id": ["a"], "score": [0.1]})
    assert_score_match(a, a)
    with pytest.raises(ValueError, match="Float64"):
        assert_score_match(a, a.with_columns(pl.lit(np.nextafter(0.1, 1.0)).alias("score")))


@pytest.mark.parametrize("update_manifest", [False, True])
def test_state_hash_is_verified_before_deserialization(tmp_path, monkeypatch, update_manifest):
    import joblib

    fit = {"train_sha256": "synthetic", "train_days": [0], "code_sha256": "test", "libraries": {}}
    identity = fit | {"nlp": None}
    folder = tmp_path / "state" / content_key(identity)
    folder.mkdir(parents=True)
    file = folder / "state.joblib"
    joblib.dump({"expected": True}, file)
    expected_sha = digest(file)
    joblib.dump({"unexpected": True}, file)
    (folder / "state.json").write_text(
        json.dumps(
            {"identity": identity, "sha256": digest(file) if update_manifest else expected_sha}
        ),
        encoding="utf-8",
    )

    def fail_if_called(*args, **kwargs):
        pytest.fail("joblib.load was called before the expected state digest was verified")

    monkeypatch.setattr(joblib, "load", fail_if_called)
    message = "SHA-256 differs from the training state" if update_manifest else "provenance check"
    with pytest.raises(ValueError, match=message):
        state_for(
            {"fit_identity": fit, "shared": str(tmp_path)},
            SimpleNamespace(core=[], extra=[]),
            expected_sha=expected_sha,
        )


def run_cli(root, *args, reference_pin=None):
    entry = ["-m", "ltr"]
    if reference_pin is not None:
        entry = [
            "-c",
            (
                "import sys; from pathlib import Path; import ltr.regression as reference; "
                "reference.REFERENCE = Path(sys.argv.pop(1)); from ltr.__main__ import main; main()"
            ),
            str(reference_pin),
        ]
    log = subprocess.run(
        [
            sys.executable,
            *entry,
            *args,
            "--raw",
            str(root / "raw"),
            "--parquet",
            str(root / "cache"),
            "--config",
            str(root / "release.yaml"),
            "--embedding-cache",
            str(root / "embeddings"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert log.returncode == 0, log.stdout + log.stderr
    return log


def check_combined_validation(out, stdout):
    from mlflow import MlflowClient

    assert "A+B" in json.loads(stdout.splitlines()[-1])
    validation = json.loads((out / "validation.json").read_bytes())
    assert validation["searches"] == 6
    assert set(validation["metrics"]) == {"A", "B", "A+B"}
    groups = []
    for fold in ("A", "B"):
        forecasts = {}
        for file in (out / fold / "components").glob("*/predict-*.parquet"):
            forecasts[file.parent.name] = pl.read_parquet(file)
        frozen = load_release(DEFAULT)["candidates"][CANDIDATE]
        result = json.loads((out / fold / "candidates" / f"{CANDIDATE}.json").read_bytes())
        by_digest = {
            digest(f): f.parent.name
            for f in (out / fold / "components").glob("*/predict-*.parquet")
        }
        aligned = align(
            {
                name: forecasts[by_digest[result["components"][name]["prediction"]["sha256"]]]
                for name in frozen["order"]
            }
        )
        groups.append(
            per_search(
                aligned.select(*KEY, "target").with_columns(
                    pl.Series("score", blend(aligned, frozen))
                )
            )
        )
        assert validation["metrics"][fold] == summarize(groups[-1])
    expected = summarize(pl.concat(groups))
    assert validation["metrics"]["A+B"] == expected
    client = MlflowClient(tracking_uri=f"sqlite:///{(out / 'tracking/mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name("both-e5-base")
    (run,) = client.search_runs(
        [experiment.experiment_id], "attributes.run_name = 'validation-A-B'"
    )
    assert run.info.status == "FINISHED"
    assert run.data.metrics["A_B_ndcg"] == expected["ndcg"]
    assert run.data.metrics["A_B_contact_ndcg"] == expected["contact_ndcg"]
    assert "A+B_ndcg" not in run.data.metrics


def check_repeated_regression(tmp_path, reference, row_count, search_count):
    folder = reference / "submissions" / CANDIDATE
    pin = {
        "tag": "synthetic",
        "fit_code_sha256": json.loads((reference / "plan.json").read_bytes())["code_sha256"],
        "plan_sha256": digest(reference / "plan.json"),
        "candidate_sha256": digest(reference / "candidates" / f"{CANDIDATE}.json"),
        "manifest_sha256": digest(folder / "manifest.json"),
        "csv_sha256": digest(folder / "submission.csv"),
        "top10_sha256": digest(folder / "submission-top10.txt"),
        "rows": row_count,
        "searches": search_count,
        "top10_positions": row_count,
    }
    pin_path = tmp_path / "reference.json"
    pin_path.write_text(json.dumps(pin), encoding="utf-8")
    out = tmp_path / "regression"
    root = out / "final"
    args = ("regression", "--reference", str(reference), "--infer", "--out", str(out))
    run_cli(tmp_path, *args, reference_pin=pin_path)
    predictions = list((root / "components").glob("*/predict-*.parquet"))
    features = list((root / "feature_store/core").glob("*/core.parquet"))
    assert len(predictions) == 2 and features
    for p in [*predictions, *features]:
        os.utime(p, (946684800, 946684800))
    previous = {p: p.stat().st_mtime_ns for p in [*predictions, *features]}
    run_cli(tmp_path, *args, reference_pin=pin_path)
    # Only the prediction workers replace these Parquet files. Check both ran with a warm cache.
    assert all(p.stat().st_mtime_ns > previous[p] for p in predictions)
    assert all(p.stat().st_mtime_ns == previous[p] for p in features)
    result = json.loads((root / "regression.json").read_bytes())
    assert result["mode"] == "fixed-model-inference"
    assert result["numeric_scores_equal"] and result["ranking_equal"]
    assert result["csv_byte_identical"] and result["txt_byte_identical"]


@pytest.mark.skipif(
    os.environ.get("LTR_TEST_LOCAL_ENCODER") != "1", reason="GPU and local E5 assets required"
)
def test_cli_synthetic_fit_restore_infer_and_package(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    sample = []
    for split, days in (("train", range(5)), ("test", range(8, 13))):
        labeled = split == "train"
        fields = [*SCHEMA, *(["target"] if labeled else [])]
        with gzip.open(raw / f"{split}.csv.gz", "wt", encoding="utf-8", newline="") as file:
            csv_out = csv.DictWriter(file, fieldnames=fields)
            csv_out.writeheader()
            for day in days:
                for q in range(3):
                    for i in [3, 0, 2, 1]:
                        row = dict.fromkeys(SCHEMA, 1)
                        row.update(
                            search_id=f"{day:02d}{q:03d}",
                            item_id=f"{i:04d}",
                            day=day,
                            pctr=(i + 1) / 10,
                            category=16777216 + i % 2,
                            location_id=16777219,
                            price=100 + i,
                            query="test product",
                            title=f"product {i}",
                        )
                        if labeled:
                            row["target"] = [0, 1, 3, 0][i]
                        else:
                            sample.append({k: row[k] for k in KEY})
                        csv_out.writerow(row)
    samples = pl.DataFrame(sample).reverse()
    samples.with_columns(pl.lit(0).alias("score")).write_csv(raw / "sample_submission.csv")
    cfg = load_release(DEFAULT)
    for p in cfg["final_fit"]["parameters"].values():
        p["iterations"] = 3
    cfg["batch_rows"] = 12
    (tmp_path / "release.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    # Fixture for the external packer interface. The full reference replay uses the organizer script.
    (raw / "pack_submission.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "Path(sys.argv[sys.argv.index('--output')+1]).write_bytes(b'BOOTCAMP-TOP10-1\\nfixture\\n')\n"
    )
    out = tmp_path / "run"
    run_cli(tmp_path, "prepare")
    log = run_cli(tmp_path, "validate", "--out", str(out))
    check_combined_validation(out, log.stdout)
    run_cli(tmp_path, "validate", "--fold", "control", "--out", str(out))
    assert json.loads((out / "validation.json").read_bytes())["searches"] == 3
    run_cli(tmp_path, "fit", "--out", str(out))
    fits = list((out / "final/components").glob("*/fit.json"))
    assert len(fits) == 2
    before = {p: digest(p) for p in fits}
    run_cli(tmp_path, "fit", "--out", str(out))
    assert all(digest(p) == sha for p, sha in before.items())
    # Inference needs persisted transform state and test data only.
    train_paths = [raw / "train.csv.gz", tmp_path / "cache/train.parquet"]
    moved = {p: p.rename(p.with_suffix(".backup")) for p in train_paths}
    for action in ("infer", "submission", "verify", "pack"):
        run_cli(tmp_path, action, "--out", str(out))
    folder = out / "final/submissions" / CANDIDATE
    assert (folder / "submission-top10.txt").read_bytes().startswith(b"BOOTCAMP-TOP10-1\n")
    csv_frame = pl.read_csv(
        folder / "submission.csv", schema_overrides=dict.fromkeys(KEY, pl.String)
    )
    assert csv_frame.select(KEY).equals(samples)
    for original, backup in moved.items():
        backup.rename(original)
    check_repeated_regression(
        tmp_path, out / "final", len(samples), samples["search_id"].n_unique()
    )
