import polars as pl
import pytest

from ltr import drift_ranking
from ltr.experiment_worker import write_json
from ltr.relative import f1
from ltr.release_config import load_release
from ltr.release_recovery import review_code_unchanged
from ltr.robust import MODELS, fold_means, selected_jobs
from ltr.robust_features import RELATIVE_PCTR, VARIANTS, manifests
from ltr.runtime import digest


def test_ablation_inventory_and_order():
    release = load_release("configs/release/release-01.yaml")
    components = {name: release["components"][name] for name in MODELS}
    plans = manifests(components, VARIANTS)
    assert len(plans) == 8
    for model, spec in components.items():
        columns = spec["columns"]
        assert plans[model, "baseline"]["kept"] == columns
        assert {c for c in plans[model, "relative-pctr"]["kept"] if "pctr" in c} == RELATIVE_PCTR
        no_pctr = plans[model, "no-pctr"]
        assert not any("pctr" in c for c in no_pctr["kept"])
        assert "f7_bm25_times_pctr" in no_pctr["removed"]
        personal = plans[model, "no-personal"]
        assert "user_history_present" in personal["removed"]
        assert "price_vs_user_logcat_median_7d" in personal["removed"]
        assert "pctr" in personal["kept"]
        for variant in VARIANTS:
            plan = plans[model, variant]
            assert plan["kept"] == [column for column in columns if column not in plan["removed"]]
    removed = plans["cat-classifier", "no-pctr"]["removed"]
    assert {
        "f2_logit_logit_pctr",
        "f2_inter_pctr_log_price",
        "f3_price_pctr_price_affinity",
        "f3_intensity_pctr_item_interest_24",
    } <= set(removed)
    assert "f2_inter_pctr_history" in plans["cat-classifier", "no-personal"]["removed"]
    assert manifests({"model": {"columns": ["price"]}}, VARIANTS) == {
        ("model", "baseline"): {"kept": ["price"], "removed": []}
    }
    assert selected_jobs(plans, "confirm", ["yeti/relative-pctr"]) == [
        ("yeti", "baseline"),
        ("yeti", "relative-pctr"),
    ]
    with pytest.raises(ValueError, match="registered ablation"):
        selected_jobs(plans, "control", ["yeti/baseline"])


def test_relative_projection_invariant_to_positive_affine_pctr_shift():
    frames = pl.DataFrame(
        {
            "search_id": ["q"] * 3,
            "category": [1] * 3,
            "location_id": [1] * 3,
            "price": [4.0, 8.0, 2.0],
            "item_age_days": [1.0, 3.0, 9.0],
            "pctr": [0.125, 0.25, 0.5],
        }
    )
    base = f1(frames)
    shifted = f1(frames.with_columns((0.5 * pl.col("pctr") + 0.25).alias("pctr")))
    names = sorted(RELATIVE_PCTR)
    assert base.select(names).equals(shifted.select(names))
    assert not base["f1_pctr_mean"].equals(shifted["f1_pctr_mean"])


def test_fold_means_equal_weight_and_baseline():
    rows = [
        {
            "model": "yeti",
            "variant": variant,
            "fold": fold,
            "ndcg": metric,
            "contact_ndcg": None,
            "no_contact_ndcg": metric,
        }
        for fold, baseline in (("A", 0.2), ("B", 0.4))
        for variant, metric in (("baseline", baseline), ("relative-pctr", baseline + 0.03))
    ]
    assert fold_means(rows)[0]["delta_vs_baseline"] == pytest.approx(0.03)
    assert fold_means(rows)[0]["ndcg"] == pytest.approx(0.33)
    assert fold_means(rows)[0]["contact_ndcg"] is None


def test_control_bridge_aligns_scores_and_rejects_mismatched_labels(tmp_path, monkeypatch):
    cfg = {"components": {"cat-classifier": {"model": "cat_multi", "columns": ["price"]}}}
    config_file = tmp_path / "config.yaml"
    config_file.write_text("fixture", encoding="utf-8")
    root, historic = tmp_path / "verified", tmp_path / "historical"
    root.mkdir()
    historic.mkdir()
    hashes = {"raw_sha256": "a", "parquet_sha256": "b"}
    write_json(
        root / "plan.json",
        {
            "mode": "control",
            "windows": [[0, 1, 2], [4]],
            "config": cfg,
            "config_sha256": digest(config_file),
            "train_hashes": hashes,
        },
    )
    data = (tmp_path / "dataset", hashes)
    score = pl.DataFrame({"search_id": ["s1"], "item_id": ["i1"], "target": [3], "score": [0.5]})
    old_path = historic / "prediction.parquet"
    score.write_parquet(old_path)
    job = {"component": cfg["components"]["cat-classifier"], "prediction_name": "prediction"}
    monkeypatch.setattr(drift_ranking, "component_job", lambda *args: (root, job))
    monkeypatch.setattr(drift_ranking, "existing_predictions", lambda *args: None)

    class Bridge:
        def __init__(self, path, plan, prepared):
            assert path == historic and prepared == data

        def use(self, config, plan, current, name):
            assert config == cfg and current == root and name == "cat-classifier"
            return {
                "directory": historic,
                "job": job,
                "fit": {"columns": ["price"], "sha256": "fit"},
                "prediction": {"sha256": digest(old_path)},
                "provenance": {"mode": "verified-historical-read-only"},
            }

    monkeypatch.setattr(drift_ranking, "HistoricalControl", Bridge)
    opts = {"config_path": config_file, "historical_root": historic}
    frames, missing, provenance = drift_ranking.saved_control(
        cfg, root, score, {"cat-classifier"}, data, **opts
    )
    assert not missing and frames["cat-classifier"].equals(score)
    assert provenance[0]["mode"] == "verified-historical-read-only"
    score.with_columns(pl.lit(1).alias("target")).write_parquet(old_path)
    frames, missing, _ = drift_ranking.saved_control(
        cfg, root, score, {"cat-classifier"}, data, **opts
    )
    assert "cat-classifier" not in frames and "cat-classifier" in missing
    config_file.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="source data differ"):
        drift_ranking.saved_control(cfg, root, score, {"cat-classifier"}, data, **opts)


def test_recovery_proof_accepts_only_review_guide_body_change():
    previous = b"def guide(): return 'old'\ndef snapshot(): return 'a'\n"
    assert review_code_unchanged(previous, previous.replace(b"'old'", b"'new'"))
    assert not review_code_unchanged(previous, previous.replace(b"'a'", b"'b'"))
    assert not review_code_unchanged(previous, previous.replace(b"guide()", b"guide(extra)"))
