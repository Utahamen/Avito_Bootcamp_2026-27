import numpy as np
import polars as pl
import pytest

from ltr.ensemble import align, apply_spec, blend
from ltr.ltr02.report import BASE
from ltr.ltr04.fusion import ARCHIVED, CANDIDATES, TransformCache, grid
from ltr.ltr04.protocol import definition, job_specs, settings
from ltr.screen_models import ModelData, fit, predict


def test_planned_feature_sets_and_raw_labels():
    cfg, release = settings()
    jobs = list(job_specs("screening", [], cfg, release))
    assert [(r["candidate"], r["feature_count"]) for _, _, r in jobs[::2]] == [
        ("xendcg-wide", 239),
        ("xendcg-compact", 158),
        ("classifier-no-location", 238),
    ]
    assert len(jobs) == 6 and all(r["fraction"] == 0.3 for _, _, r in jobs)
    base = release["components"]["cat-classifier-base"]["columns"]
    no_location, _ = definition("classifier-no-location", cfg, release)
    assert no_location["columns"] == [c for c in base if c != "location_id"]
    assert ModelData(
        "cat_multi",
        pl.DataFrame({"category": [1], "pctr": [0.1], "search_id": ["a"]}),
        columns=["category", "pctr"],
    ).categories == ["category"]
    for conf, rt, row in jobs:
        assert rt["screen"]["seed"] == 42
        assert conf.get("raw_rank_labels", False) == row["candidate"].startswith("xendcg")


def test_ranker_keeps_original_labels_and_rejects_split_searches():
    n = 72
    data = pl.DataFrame(
        {
            "search_id": [f"s{i // 6}" for i in range(n)],
            "category": [i % 3 for i in range(n)],
            "pctr": np.arange(n) / n,
            "target": [0, 1, 3, 0, 1, 0] * 12,
        }
    )
    cols = ["category", "pctr"]
    new = ModelData("lgb_xendcg", data, columns=cols, raw_rank_labels=True)
    old = ModelData("lgb_xendcg", data, columns=cols)
    assert new.y["train"].tolist() == data["target"].to_list()
    assert old.y["train"].max() == 2 and new.groups["train"].tolist() == [6] * 12
    actual = fit(new, 5, 4, 42, hyperparameters={"objective_seed": 42, "min_child_samples": 1})
    assert (
        actual.booster_.params["objective"] == "rank_xendcg"
        and actual.booster_.params["device_type"] == "cpu"
    )
    assert np.isfinite(predict(actual, new, "train")).all()
    with pytest.raises(ValueError, match="contiguous"):
        ModelData("lgb_xendcg", data[[0, 6, 1]], columns=cols, raw_rank_labels=True)


def test_cached_fusion_and_release_use_identical_scores_and_ties():
    cfg, _ = settings()
    leaves = [*BASE, *ARCHIVED, "classifier-s123", "classifier-s2026", *CANDIDATES[:2]]
    names = set(leaves)
    specs = grid(names, cfg, with_new=True)
    assert 30 <= len(specs) <= 50
    frame = pl.DataFrame(
        {"search_id": ["b", "a", "a", "a", "b"], "item_id": ["2", "1", "2", "3", "1"]}
    )
    rng = np.random.default_rng(42)
    inputs = {
        k: frame.with_columns(pl.Series("score", rng.integers(0, 4, len(frame)))) for k in leaves
    }
    aligned = align(inputs, target=False)
    cache = TransformCache(aligned)
    for spec in specs.values():
        release = apply_spec(spec, {k: inputs[k] for k in spec["order"]})
        np.testing.assert_array_equal(blend(aligned, spec, transforms=cache), release["score"])
        assert release["score"].is_finite().all()
    assert cache.values and cache.rank_frame is not None
    with pytest.raises(ValueError, match="three equally weighted"):
        blend(
            aligned, {"order": list(BASE), "weights": [0.5, 0.5], "method": {"name": "median_rank"}}
        )


def test_synthetic_xendcg_control_release_roundtrip(tmp_path):
    import yaml
    from test_release import cli, synthetic_release

    from ltr.release_worker import frame_for
    from ltr.runtime import digest

    path, _ = synthetic_release(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["components"] = {
        "xendcg": {"model": "lgb_xendcg", "features": ["F0"], "raw_rank_labels": True}
    }
    cfg["final_fit"]["parameters"] = {
        "xendcg": {"iterations": 5, "objective_seed": 42, "min_child_samples": 1}
    }
    cfg["candidates"] = {
        "xendcg": {"order": ["xendcg"], "weights": [1.0], "method": {"name": "raw"}}
    }
    cfg["threads"] = 4
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "release"
    cli(path, out, "control", "xendcg")
    parquet = tmp_path / "parquet/train.parquet"
    train = frame_for(parquet, [0, 1, 2], labeled=True, include_text=False)
    val = frame_for(parquet, [4], labeled=True, include_text=False)
    prepared = ModelData("lgb_xendcg", train, raw_rank_labels=True, valid=val)
    model = fit(prepared, 5, 4, 42, hyperparameters={"objective_seed": 42, "min_child_samples": 1})
    p = next((out / "control/components").glob("*/predict-*.parquet"))
    forecasts = pl.read_parquet(p)
    np.testing.assert_array_equal(forecasts["score"], predict(model, prepared, "valid"))
    assert forecasts["target"].equals(val["target"])
    sha = digest(p)
    cli(path, out, "control", "xendcg")
    assert digest(p) == sha
