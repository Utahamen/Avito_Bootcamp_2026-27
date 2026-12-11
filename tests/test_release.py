import base64
import csv
import gzip
import json
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from ltr.data import SCHEMA
from ltr.ensemble import apply_spec, compact_spec
from ltr.ensemble_cli import run as ensemble_run
from ltr.release_submission import pack_submission, validate_submission
from ltr.runtime import digest
from ltr.screen import SearchMetric
from ltr.screen_models import ModelData


def test_metric_rejects_unsorted_interleaved_and_duplicate_keys():
    data = pl.DataFrame(
        {"search_id": ["a", "a", "b"], "item_id": ["01", "10", "01"], "target": [1, 3, 1]}
    )
    assert np.isfinite(SearchMetric(data).values([1.0, 1.0, 0.0])).all()
    for permutation in ([1, 0, 2], [0, 2, 1], [0, 0, 2]):
        with pytest.raises(ValueError, match="sorted unique"):
            SearchMetric(data[permutation])


def test_categories_above_float32_integer_boundary():
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a"],
            "category": [16777216, 16777217],
            "location_id": [16777217, 16777219],
        }
    )
    for name in ("cat_multi", "lgb_reg", "logistic"):
        data = ModelData(name, frame, columns=["category", "location_id"]).x["train"]
        assert [int(x) for x in data["category"]] == [16777216, 16777217]
        assert [int(x) for x in data["location_id"]] == [16777217, 16777219]


def test_short_spec_equivalent_without_zero_score_frame():
    scores = pl.DataFrame(
        {"search_id": ["01"] * 3, "item_id": ["10", "02", "01"], "score": [1.0, 1.0, 0.0]}
    )
    spec = {
        "order": ["a", "unused", "b"],
        "weights": [0.4, 0, 0.6],
        "method": {"name": "rrf", "parameter": 10},
    }
    compact = compact_spec(spec)
    a = apply_spec(spec, {"a": scores, "b": scores.reverse()})
    assert a.equals(apply_spec(compact, {"a": scores, "b": scores}))
    assert compact["weights"] == [0.4, 0.6]


def test_export_requires_confirmation_above_limit(tmp_path, capsys):
    from argparse import Namespace

    source = tmp_path / "result.json"
    source.write_text(
        json.dumps(
            {
                "config": {"max_active": 1},
                "choices": {
                    "w_mean": {
                        "spec": {
                            "order": ["a", "b", "zero"],
                            "weights": [0.5, 0.5, 0],
                            "method": {"name": "raw"},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "spec.json"
    args = Namespace(
        ensemble_command="export", source=tmp_path, out=out, choice="w_mean", allow_over_limit=False
    )
    with pytest.raises(ValueError, match="allow-over-limit"):
        ensemble_run(args)
    assert not out.exists()
    args.allow_over_limit = True
    ensemble_run(args)
    assert json.loads(out.read_text())["order"] == ["a", "b"]
    assert "Warning" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["missing", "duplicate", "nan", "infinite", "extra", "order"])
def test_submission_rejects_incompatible_predictions(bad):
    score = pl.DataFrame(
        {"search_id": ["01", "01"], "item_id": ["002", "010"], "score": [0.0, 1.0]}
    )
    keys = score.drop("score")
    broken = {
        "missing": score.head(1),
        "duplicate": pl.concat([score.head(1), score.head(1)]),
        "nan": score.with_columns(pl.lit(float("nan")).alias("score")),
        "infinite": score.with_columns(pl.lit(float("inf")).alias("score")),
        "extra": score.with_columns(pl.lit(1).alias("extra")),
        "order": score.reverse(),
    }[bad]
    with pytest.raises(ValueError):
        validate_submission(broken, keys, keys, ordered=True)


def synthetic_release(root):
    from ltr.data import prepare

    raw, cache = root / "raw", root / "parquet"
    raw.mkdir()
    tests = []
    for split, days in (("train", range(5)), ("test", range(8, 13))):
        labeled = split == "train"
        cols = [*SCHEMA, *(["target"] if labeled else [])]
        with gzip.open(raw / f"{split}.csv.gz", "wt", encoding="utf-8", newline="") as file:
            csv_out = csv.DictWriter(file, fieldnames=cols)
            csv_out.writeheader()
            for day in days:
                for query in range(3):
                    for i in [3, 0, 2, 1]:
                        row = dict.fromkeys(SCHEMA, 1)
                        row.update(
                            search_id=f"{day:02d}{query:03d}",
                            item_id=f"{i:04d}",
                            day=day,
                            pctr=(i + 1) / 10,
                            category=16777216 + (i % 2),
                            location_id=16777219,
                            price=100 + i,
                            query="test product",
                            title=f"product {i}",
                        )
                        if labeled:
                            row["target"] = [0, 1, 3, 0][i]
                        else:
                            tests.append({k: row[k] for k in ("search_id", "item_id")})
                        csv_out.writerow(row)
    prepare({"raw": str(raw), "cache": str(cache)})
    pl.DataFrame(tests).reverse().with_columns(pl.lit(0).alias("score")).write_csv(
        raw / "sample_submission.csv"
    )
    shutil.copyfile("data/raw/pack_submission.py", raw / "pack_submission.py")
    component = {"model": "lgb_reg", "features": ["F0", "F1", "F5", "F7", "F3"], "score": {}}
    config = {
        "raw": str(raw),
        "parquet": str(cache),
        "threads": 2,
        "batch_rows": 3,
        "components": {
            "a": component,
            "alias": component,
            "b": {"model": "cat_multi", "features": ["F0"]},
            "inactive": {"model": "cat_reg", "features": ["F0"]},
        },
        "candidates": {
            "active": {
                "order": ["a", "b", "inactive"],
                "weights": [0.5, 0.5, 0],
                "method": {"name": "rank"},
            },
            "solo": {"order": ["alias"], "weights": [1.0], "method": {"name": "raw"}},
        },
        "final_fit": {
            "policy": "Synthetic fixture",
            "parameters": {
                "a": {"iterations": 2},
                "alias": {"iterations": 2},
                "b": {"iterations": 2},
                "inactive": {"iterations": 2},
            },
        },
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path, raw


def cli(config, out, action, candidate=None, *, extra=()):
    launcher = [
        sys.executable,
        "-c",
        "from ltr.experiment import main; raise SystemExit(main())",
        "release",
        action,
        "--config",
        str(config),
        "--out",
        str(out),
    ]
    if candidate is not None:
        launcher.extend(["--candidate", candidate])
    launcher.extend(extra)
    result = subprocess.run(
        launcher, capture_output=True, encoding="utf-8", errors="replace", check=False
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    return result.stdout


def test_release_full_cycle_and_resume(tmp_path):
    cfg, raw = synthetic_release(tmp_path)
    out = tmp_path / "release"
    cli(cfg, out, "control")
    control = list((out / "control/components").glob("*/fit.json"))
    assert len(control) == 2 and all(
        json.loads(p.read_bytes())["identity"]["train_days"] == [0, 1, 2] for p in control
    )
    assert all(json.loads(p.read_bytes())["rows"] == 36 for p in control)
    assert "active" in cli(cfg, out, "compare")
    cli(cfg, out, "fit", "active")
    fits = list((out / "final/components").glob("*/fit.json"))
    assert len(fits) == 2
    before = {p: p.read_bytes() for p in fits}
    cli(cfg, out, "fit", "solo")
    assert len(list((out / "final/components").glob("*/fit.json"))) == 2
    assert all(p.read_bytes() == b for p, b in before.items())
    # Inference works without either source or prepared training file present.
    train_source = raw / "train.csv.gz"
    train_cached = tmp_path / "parquet/train.parquet"
    train_source.rename(train_source.with_suffix(".offline"))
    train_cached.rename(train_cached.with_suffix(".offline"))
    cli(cfg, out, "infer", "active")
    forecasts = list((out / "final/components").glob("*/predict-*.json"))
    first = {p: p.read_bytes() for p in forecasts}
    cli(cfg, out, "infer", "active")
    assert len(first) == 2 and all(p.read_bytes() == b for p, b in first.items())
    cli(cfg, out, "infer", "active", extra=["--recompute"])
    assert all(
        json.loads(p.read_bytes())["sha256"] == json.loads(b)["sha256"] for p, b in first.items()
    )
    assert all(p.read_bytes() == b for p, b in before.items())
    for action in ("submission", "verify", "pack"):
        cli(cfg, out, action, "active")
    folder = out / "final/submissions/active"
    meta = json.loads((folder / "manifest.json").read_text())
    assert meta["rows"] == 60
    assert meta["submission_csv_sha256"] == digest(folder / "submission.csv")
    assert meta["submission_top10_sha256"] == digest(folder / "submission-top10.txt")
    scored = pl.read_csv(
        folder / "submission.csv", schema_overrides={"search_id": pl.String, "item_id": pl.String}
    )
    sample = pl.read_csv(
        raw / "sample_submission.csv",
        schema_overrides={"search_id": pl.String, "item_id": pl.String},
    )
    assert scored.select("search_id", "item_id").equals(sample.select("search_id", "item_id"))
    smoke = {
        "synthetic": True,
        "train_days": [0, 1, 2, 3, 4],
        "inference_days": [8, 9, 10, 11, 12],
        "components": len(fits),
        "control_components": len(control),
        "control_metrics": json.loads((out / "control/candidates/active.json").read_bytes())[
            "metrics"
        ],
        "rows": meta["rows"],
        "fit_reused": True,
        "repeat_inference_reused": True,
        "recompute_without_train": True,
        "peak_bytes": max(json.loads(p.read_bytes())["peak_bytes"] for p in [*fits, *forecasts]),
        "submission_csv_sha256": meta["submission_csv_sha256"],
        "submission_top10_sha256": meta["submission_top10_sha256"],
    }
    (tmp_path / "smoke-summary.json").write_text(json.dumps(smoke), encoding="utf-8")


def test_original_packer_resolves_lexicographic_ties(tmp_path):
    rows = [("001", "10", 0), ("001", "02", 0), ("001", "01", 0)]
    keys = pl.DataFrame(rows, schema=["search_id", "item_id", "score"], orient="row")
    keys.write_csv(tmp_path / "scores.csv")
    with gzip.open(tmp_path / "test.csv.gz", "wb") as file:
        file.write(keys.drop("score").write_csv().encode())
    target = tmp_path / "packed.txt"
    pack_submission(
        Path("data/raw/pack_submission.py"),
        tmp_path / "scores.csv",
        tmp_path / "test.csv.gz",
        target,
    )
    lines = target.read_text().splitlines()
    assert zlib.decompress(base64.b64decode(lines[2])) == bytes([0, 1, 2])
