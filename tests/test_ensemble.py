import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from ltr.ensemble import Method, align, apply_spec, transform, weights_array
from ltr.ensemble_cli import evaluate
from ltr.ensemble_io import Registry
from ltr.ensemble_search import search
from ltr.metrics import per_search
from ltr.screen import SearchMetric


def component():
    return pl.DataFrame(
        {
            "search_id": ["a", "a", "a", "b"],
            "item_id": ["01", "02", "10", "03"],
            "score": [4.0, 2.0, 2.0, 5.0],
            "target": [3, 1, 0, 1],
        }
    )


@pytest.mark.parametrize("kind", ["missing", "duplicate", "target", "nan", "inf", "null", "id"])
def test_strict_alignment(kind):
    frame = component()
    other = {
        "missing": frame.head(3),
        "duplicate": pl.concat([frame, frame.head(1)]),
        "target": frame.with_columns(pl.lit(0).alias("target")),
        "nan": frame.with_columns(pl.lit(float("nan")).alias("score")),
        "inf": frame.with_columns(pl.lit(float("inf")).alias("score")),
        "null": frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("score")),
        "id": frame.with_columns(pl.col("item_id").cast(pl.Int64)),
    }[kind]
    with pytest.raises(ValueError):
        align({"x": frame, "y": other})


def test_wrong_fold_fails_before_reading_predictions(tmp_path):
    registry = object.__new__(Registry)
    registry.index = {"id": ({"fold": "B"}, tmp_path / "result.json")}
    registry.client = SimpleNamespace(
        get_run=lambda _: SimpleNamespace(info=SimpleNamespace(status="FINISHED"))
    )
    with pytest.raises(ValueError, match="fold A"):
        registry.metadata("id", "A")


@pytest.mark.parametrize(
    ("method", "values"),
    [
        (Method("raw"), [4, 2, 2, 5]),
        (Method("minmax"), [1, 0, 0, 0]),
        (Method("zscore", 1), [1, -1 / np.sqrt(2), -1 / np.sqrt(2), 0]),
        (Method("rank"), [1, 0.25, 0.25, 0]),
        (Method("rrf", 5), [1 / 6, 1 / 7.5, 1 / 7.5, 1 / 6]),
        (Method("discounted", 2), [1, 0, 0, 1]),
    ],
)
def test_methods_ties_and_singleton(method, values):
    frame = component()
    aligned = align({"x": frame, "y": frame.reverse().with_columns(pl.lit(7.0).alias("score"))})
    result = transform(aligned, ["x", "y"], method)
    assert result[0] == pytest.approx(values)
    assert np.unique(result[1, :3]).size == 1


def test_weights_and_serializable_inference():
    for w in ([0.7, 0.5], [1, -0.01], [float("inf"), 1]):
        with pytest.raises(ValueError):
            weights_array(w, 2)
    frame = component().drop("target")
    pct = frame.rename({"score": "pctr"})
    spec = json.loads(
        json.dumps(
            {
                "order": ["one", "two"],
                "weights": [0.4, 0.6],
                "method": Method("minmax").serial(),
                "components": {
                    "one": {"runs": {"A": {"score_definition": {"score": "saved"}}}},
                    "two": {"runs": {"A": {"score_definition": {"score": "pctr"}}}},
                },
            }
        )
    )
    scores = apply_spec(spec, {"one": frame.reverse(), "two": pct})
    assert scores["item_id"].to_list() == ["01", "02", "10", "03"]
    assert scores["score"].to_list() == [1, 0, 0, 0]


def test_top10_ties_match_official_metric():
    frame = pl.DataFrame(
        {
            "search_id": ["x"] * 12,
            "item_id": [str(x) for x in range(1, 13)],
            "score": [0.1] * 12,
            "target": [0] * 8 + [3, 1, 3, 0],
        }
    )
    frame = align({"x": frame})
    official = per_search(frame.rename({"x": "score"}))
    assert SearchMetric(frame).values(frame["x"].to_numpy()) == pytest.approx(
        official["ndcg"].to_numpy()
    )


def test_optimization_budget_and_reproducibility():
    objective = lambda w: float(w[0] + 2 * w[2] - abs(w[0] - 0.2))
    args = (objective, 4, "extended", 70, 2, 42, [0.3, 1, 3])
    first, n = search(*args)
    second, m = search(*args)
    assert n == m and 1 < n <= 70
    assert np.array_equal(first.weights, second.weights)
    assert np.count_nonzero(first.weights) <= 2


def test_direction_ignores_other_fold_for_selection(tmp_path):
    f = component()
    g = f.with_columns((-pl.col("score")).alias("score"))
    a = align({"x": f, "y": g})
    b = align({"x": g, "y": f})
    cfg = {
        "components": {"x": {}, "y": {}},
        "methods": [{"name": "rank"}],
        "baseline": "x",
        "weights": None,
        "directions": ["A", "B"],
        "strategy": "pair",
        "budget": 12,
        "max_active": 2,
        "seed": 42,
        "alphas": [1],
    }
    results = []
    for i, heldout in enumerate([a, b]):
        out = tmp_path / str(i)
        out.mkdir()
        doc = {"timing": {}, "choices": {}}
        evaluate(cfg, {"A": a, "B": heldout}, {}, doc, out, True)
        results.append(doc["choices"])
    assert results[0]["w_A"]["spec"] == results[1]["w_A"]["spec"]
    assert results[0]["w_B"]["spec"] != results[1]["w_B"]["spec"]
