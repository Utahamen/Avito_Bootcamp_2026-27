from argparse import Namespace

import polars as pl
import pytest

from ltr import release
from ltr.release_recovery import cat_adapter_unchanged
from ltr.release_worker import read_json
from ltr.runtime import digest


def test_partial_control_writes_only_complete_ensemble_and_preserves_artifacts(
    tmp_path, monkeypatch
):
    cfg = {
        "parquet": str(tmp_path),
        "candidates": {
            "single": {"order": ["a"], "weights": [1.0], "method": {"name": "raw"}},
            "incomplete": {"order": ["a", "b"], "weights": [0.4, 0.6], "method": {"name": "raw"}},
            "nothing": {"order": ["c"], "weights": [1.0], "method": {"name": "raw"}},
        },
    }
    root = tmp_path / "control"
    root.mkdir()
    artifact = root / "scores.parquet"
    frame = pl.DataFrame(
        {"search_id": ["q", "q"], "item_id": ["01", "02"], "target": [1, 0], "score": [3.0, 0.0]}
    )
    frame.write_parquet(artifact)
    plan = {
        "config_sha256": "cfg",
        "train_hashes": {},
        "windows": [[0, 1, 2], [4]],
        "git": {},
        "libraries": {},
    }

    def fake_job(cfg, plan, mode, name, root, data):
        return root, {"component": {"model": name}, "fit_identity": {}}

    def fake_worker(directory, job, action):
        assert job["component"]["model"] in {"b", "c"}
        raise ValueError(f"{job['component']['model']} simulated")

    monkeypatch.setattr(release, "component_job", fake_job)
    monkeypatch.setattr(release, "worker", fake_worker)
    monkeypatch.setattr(
        release,
        "existing_predictions",
        lambda _, job: (
            {
                "directory": root,
                "job": job | {"prediction_name": "scores"},
                "fit": {"cached": True},
                "prediction": {"sha256": digest(artifact)},
            }
            if job["component"]["model"] == "a"
            else None
        ),
    )
    args = Namespace(candidate=None, reuse_from=None, reuse_only=False, continue_on_error=True)
    before = artifact.read_bytes()
    assert release.run_control(args, cfg, plan, root, lambda: 0) == 1
    assert artifact.read_bytes() == before
    overall = read_json(root / "status.json")
    assert overall["status"] == "PARTIAL"
    assert overall["candidates"] == {
        "single": "FINISHED",
        "incomplete": "PARTIAL",
        "nothing": "FAILED",
    }
    row = read_json(root / "candidates/incomplete.json")
    assert row["missing_components"] == ["b"] and row["metrics"] is None
    assert not (root / "candidates/incomplete-groups.parquet").exists()
    assert read_json(root / "candidates/single.json")["metrics"]["ndcg"] == 1
    args.candidate = ["single"]
    assert release.run_control(args, cfg, plan, root, lambda: 0) == 0
    assert read_json(root / "status.json")["status"] == "PARTIAL"


def test_recovery_rejects_wrong_checksum(tmp_path):
    fit_id = {"model": "cat"}
    model = tmp_path / "model.joblib"
    model.write_bytes(b"fixture bytes")
    release.write_json(tmp_path / "fit.json", {"identity": fit_id, "sha256": digest(model)})
    job = {
        "fit_identity": fit_id,
        "prediction_name": "scores",
        "prediction_identity": {"days": [4]},
    }
    pred = tmp_path / "scores.parquet"
    pred.write_bytes(b"unread content")
    release.write_json(
        tmp_path / "scores.json",
        {
            "identity": job["prediction_identity"] | {"model_sha256": digest(model)},
            "sha256": digest(pred),
        },
    )
    assert release.existing_predictions(tmp_path, job)
    pred.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="provenance"):
        release.existing_predictions(tmp_path, job)


def test_cat_proof_rejects_adapter_or_common_mutation():
    old = b"def fit(x):\n if x == 'cat': return 2\n prep = 1\n return prep\n"
    new = b"def fit(x):\n if x == 'cat': return 2\n return 3\n"
    assert cat_adapter_unchanged(old, new)
    assert not cat_adapter_unchanged(old, new.replace(b"return 2", b"return 4"))
    assert not cat_adapter_unchanged(old, new + b"\nSEED=123\n")
