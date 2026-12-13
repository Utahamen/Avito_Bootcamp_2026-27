import os

import joblib
import numpy as np
import polars as pl
import pytest

from ltr.ltr03.models import base_score, residual_labels
from ltr.ltr03.protocol import job_specs, settings


def test_residual_clips_finite_pctr_and_restores_original_labels():
    d = pl.DataFrame(
        {"pctr": [-0.2, 0.4, 1.3, None, float("inf"), float("nan")], "target": [0, 1, 3, 3, 1, 0]}
    )
    np.testing.assert_allclose(base_score(d), [0, 0.4, 1, 0, 0, 0])
    np.testing.assert_allclose(residual_labels(d) + base_score(d), d["target"].to_numpy())
    assert d["target"].to_list() == [0, 1, 3, 3, 1, 0]


def test_screening_is_eight_fixed_jobs():
    cfg, release = settings()
    jobs = list(job_specs("screening", [], cfg, release))
    assert len(jobs) == 8
    for spec, rt, row in jobs:
        assert len(spec["columns"]) == 239 and row["fraction"] == 0.3
        assert rt["screen"]["seed"] == 42 and spec["seed"] == 42
    with pytest.raises(ValueError):
        list(job_specs("promotion", ["ranknet", "listnet", "lambdarank"], cfg, release))


def test_pairs_and_direction():
    torch = pytest.importorskip("torch")
    from ltr.ltr03.losses import pairs, ranking_loss

    target = np.array([[3, 1, 0, 0], [1, 1, 0, 3]], dtype=np.float32)
    edges, owners = pairs(target, [3, 2], 20, np.random.default_rng(42))
    assert set(owners) == {0} and edges.shape == (2, 3)
    assert np.all(target[owners, edges[0]] > target[owners, edges[1]])
    assert np.all(edges < 3)
    t = torch.tensor(target)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    args = (t, mask, torch.tensor(edges), torch.tensor(owners))
    assert ranking_loss("ranknet", t, *args) < ranking_loss("ranknet", -t, *args)
    limited = pairs(target, [3, 2], 1, np.random.default_rng(42))
    assert len(limited[1]) == 1
    np.testing.assert_array_equal(
        limited[0], pairs(target, [3, 2], 1, np.random.default_rng(42))[0]
    )


def test_swap_weight_matches_independent_swaps():
    torch = pytest.importorskip("torch")
    from ltr.ltr03.losses import swap_weights

    y = np.array([0, 3, 1, 0, 3, 1, 0, 1, 0, 3, 1, 0, 1], dtype=np.float32)
    s = np.array([2, 4, 2, 1, 7, 9, 3, 2, 0, 5, 0, -1, -2], dtype=np.float32)
    order = np.argsort(-s, kind="stable")
    discounts = np.log2(np.arange(2, 12))
    idcg = np.sum(np.sort(y)[::-1][:10] / discounts)
    original = np.sum(y[order[:10]] / discounts) / idcg
    pairs = [(i, j) for i in range(len(y)) for j in range(len(y))]
    expected = []
    for i, j in pairs:
        changed = order.copy()
        p, q = np.flatnonzero(changed == i)[0], np.flatnonzero(changed == j)[0]
        changed[p], changed[q] = changed[q], changed[p]
        expected.append(abs(original - np.sum(y[changed[:10]] / discounts) / idcg))
    s = torch.tensor(s[None, :], requires_grad=True)
    t = torch.tensor(y[None, :])
    a, b = torch.tensor(pairs).T
    values = swap_weights(s, t, torch.ones_like(t, dtype=torch.bool), torch.zeros_like(a), a, b)
    np.testing.assert_allclose(values.numpy(), expected, atol=2e-7)
    assert not values.requires_grad


def test_listnet_padding_and_zero_groups():
    torch = pytest.importorskip("torch")
    from ltr.ltr03.losses import ranking_loss

    s = torch.tensor([[1.0, -2.0, 1e8], [100.0, 1.0, -1.0]], requires_grad=True)
    t = torch.tensor([[3.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    m = torch.tensor([[True, True, False], [True, True, True]])
    value = ranking_loss("listnet", s, t, m)
    expected = -(t[0, :2].softmax(0) * s[0, :2].log_softmax(0)).sum()
    assert torch.allclose(value, expected)
    value.backward()
    assert torch.isfinite(s.grad).all()
    assert s.grad[0, 2] == 0 and torch.count_nonzero(s.grad[1]) == 0


def test_preprocess_train_only_and_full_query_batches():
    pytest.importorskip("torch")
    from ltr.ltr03.neural import Preprocess, query_batches

    train = pl.DataFrame({"pctr": [0.1, 0.3, None, float("inf")], "category": [1, 2, 2, None]})
    valid = pl.DataFrame({"pctr": [10.0, float("nan")], "category": [123, 2]})
    pre = Preprocess(train, ["pctr", "category"])
    n, c = pre.transform(valid)
    assert pre.mean[0] == pytest.approx(0.2)
    assert c[:, 0].tolist() == [0, 2] and n[:, 1].tolist() == [0, 1]
    assert np.isfinite(n).all()
    assert list(query_batches([2, 5, 1], [0, 1, 2], 3, 4)) == [[0], [1], [2]]


@pytest.mark.skipif(os.environ.get("LTR03_TEST_GPU") != "1", reason="Enable with LTR03_TEST_GPU=1")
@pytest.mark.parametrize("kind", ["residual", "ranknet", "lambdarank", "listnet"])
def test_gpu_fit_and_prediction_restore(tmp_path, kind):
    pytest.importorskip("torch")
    from ltr.ltr03.models import fit_model, score

    t = pl.DataFrame(
        {
            "search_id": [f"s{i // 4}" for i in range(32)],
            "pctr": np.arange(32) / 32,
            "category": [1, 1, 2, 3] * 8,
            "target": [0, 1, 3, 0] * 8,
        }
    )
    cfg, _ = settings()
    params = (
        cfg["residual"] | {"iterations": 3} if kind == "residual" else cfg["neural"] | {"epochs": 1}
    )
    cols = ["category", "pctr"]
    model, effective = fit_model(kind, t, cols, params, 4, 42)
    assert effective["task_type"] == "GPU"
    pred = score(kind, model, t, cols)
    f = tmp_path / "model.joblib"
    joblib.dump(model, f)
    np.testing.assert_allclose(pred, score(kind, joblib.load(f), t.drop("target"), cols), atol=1e-7)


@pytest.mark.parametrize("kind", ["residual", "listnet"])
def test_release_worker_on_synthetic_train_and_control(tmp_path, kind):
    import yaml
    from test_release import cli, synthetic_release

    if kind == "listnet" and os.environ.get("LTR03_TEST_GPU") != "1":
        pytest.skip("CUDA required")
    path, _ = synthetic_release(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    study, _ = settings()
    cfg["components"] = {"candidate": {"model": "cat_reg", "ltr03": kind, "features": ["F0"]}}
    cfg["candidates"] = {
        "candidate": {"order": ["candidate"], "weights": [1.0], "method": {"name": "raw"}}
    }
    cfg["final_fit"]["parameters"] = {
        "candidate": ({"iterations": 3} if kind == "residual" else study["neural"] | {"epochs": 1})
    }
    cfg["fingerprint_scope"] = "recursive"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cli(path, tmp_path / "release", "control", "candidate")
    scores = list((tmp_path / "release/control/components").glob("*/predict-*.parquet"))
    assert len(scores) == 1
    p = pl.read_parquet(scores[0])
    assert p["score"].is_finite().all() and set(p["target"]) == {0, 1, 3}


def test_final_reuses_verified_components_and_rejects_tampering(tmp_path, monkeypatch):
    from pathlib import Path

    import ltr.ltr03.final as release
    from ltr.ensemble import align, blend
    from ltr.experiment_worker import write_json
    from ltr.release_config import WINDOWS
    from ltr.release_worker import content_key
    from ltr.runtime import digest

    root = tmp_path / "prior-final"
    (root / "candidates").mkdir(parents=True)
    (root / "submissions/features-01").mkdir(parents=True)
    cfg, baseline = settings()
    actual = Path(cfg["release"])
    config_sha = digest(actual)
    train = {"parquet_sha256": "train", "raw_sha256": "raw-train"}
    test = {"parquet_sha256": "test", "raw_sha256": "raw-test"}
    plan = {
        "config": baseline,
        "config_sha256": config_sha,
        "train_hashes": train,
        "code_sha256": "old-code",
        "libraries": {},
    }
    write_json(root / "plan.json", plan)
    spec = baseline["candidates"]["features-01"]
    frames = {}
    components = {}
    weights_file = None
    for i, name in enumerate(spec["order"]):
        c = baseline["components"][name] | {"parameters": baseline["final_fit"]["parameters"][name]}
        ident = {
            "train_days": WINDOWS["final"][0],
            "train_sha256": "train",
            "raw_train_sha256": "raw-train",
            "threads": baseline["threads"],
            "model": {k: v for k, v in c.items() if k not in {"score", "source"}},
            "code_sha256": "old-code",
            "libraries": {},
        }
        folder = root / "components" / content_key(ident)
        folder.mkdir(parents=True)
        weights_file = folder / "model.joblib"
        weights_file.write_bytes(b"synthetic model")
        fit = {"identity": ident, "sha256": digest(weights_file)}
        write_json(folder / "fit.json", fit)
        pid = {
            "days": WINDOWS["final"][1],
            "data_sha256": "test",
            "raw_sha256": "raw-test",
            "score": c["score"],
        }
        k = "predict-" + content_key(pid)[:24]
        f = folder / (k + ".parquet")
        data = pl.DataFrame(
            {"search_id": ["q"] * 3, "item_id": ["1", "2", "3"], "score": [0.0, float(i), 2.0]}
        )
        data.write_parquet(f)
        pred = {"identity": pid | {"model_sha256": fit["sha256"]}, "sha256": digest(f)}
        write_json(folder / (k + ".json"), pred)
        frames[name] = data
        components[name] = {"definition": c, "fit_identity": ident, "fit": fit, "prediction": pred}
    aligned = align(frames, target=False)
    score_path = root / "candidates/features-01-scores.parquet"
    keys = aligned.select("search_id", "item_id")
    keys.with_columns(pl.Series("score", blend(aligned, spec))).write_parquet(score_path)
    sha = digest(score_path)
    test_path = tmp_path / "test.parquet"
    keys.write_parquet(test_path)
    write_json(
        root / "candidates/features-01.json",
        {
            "config_sha256": config_sha,
            "specification": spec,
            "train_hashes": train,
            "mode": "final",
            "windows": list(WINDOWS["final"][:2]),
            "sha256": sha,
            "components": components,
        },
    )
    write_json(
        root / "submissions/features-01/manifest.json",
        {
            "submission_top10_sha256": "packed-test",
            "lineage": {
                "test_hashes": test,
                "config_sha256": config_sha,
                "ensemble_score_sha256": sha,
            },
        },
    )
    monkeypatch.setattr(
        release,
        "settings",
        lambda: (
            cfg | {"final_baseline": str(root), "baseline_submission_sha256": "packed-test"},
            baseline,
        ),
    )
    requested = {
        "components": {a: baseline["components"][n] for a, n in release.ORIGINAL.items()},
        "final_fit": {
            "parameters": {
                a: baseline["final_fit"]["parameters"][n] for a, n in release.ORIGINAL.items()
            }
        },
    }
    reused = release.verified_reuse(requested, list(release.ORIGINAL), train, (test_path, test))
    assert set(reused) == set(release.ORIGINAL)
    assert all(r["directory"].is_relative_to(root) for r in reused.values())
    weights_file.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="provenance"):
        release.verified_reuse({}, [], train, (test_path, test))
