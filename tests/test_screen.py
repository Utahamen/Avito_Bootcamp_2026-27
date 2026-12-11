import itertools

import numpy as np
import polars as pl
import pytest

from ltr.features import BASE
from ltr.metrics import per_search
from ltr.screen import SearchMetric, ordered_ids, select_ids
from ltr.screen_models import MODELS, ModelData, fit, inner_history, iteration_counts, predict
from ltr.screen_report import paired


def examples(prefix):
    keys = [f"{prefix}{i:03d}" for i in range(32) for _ in range(6)]
    items = ["1", "10", "2", "3", "4", "5"] * 32
    rng = np.random.default_rng(42)
    features = {k: rng.uniform(0, 10, len(keys)) for k in BASE}
    features.update(
        category=rng.integers(2, 4, len(keys)), location_id=rng.integers(9, 12, len(keys))
    )
    target = np.tile([0, 1, 0, 3, 0, 0], 32)
    target[:12] = 0
    return pl.DataFrame({"search_id": keys, "item_id": items, "target": target, **features})


def test_order_independent_nested_selection_and_exact_scores():
    data = examples("a")
    order = ordered_ids(data, 42, "volume")
    assert order == ordered_ids(data.reverse(), 42, "volume")
    assert order != ordered_ids(data, 43, "volume")
    samples = [select_ids(data, order[: int(len(order) * f)]) for f in (0.30, 0.50, 0.75, 1.0)]
    for small, big in itertools.pairwise(samples):
        assert set(small["search_id"]) < set(big["search_id"])
        assert small.height == small["search_id"].n_unique() * 6
    scores = np.arange(data.height) % 4
    got = SearchMetric(data).groups(scores)
    ref = per_search(data.with_columns(pl.Series("score", scores)))
    assert got["ndcg"].to_list() == pytest.approx(ref["ndcg"].to_list())
    assert paired([got, got], [ref, ref], 42, 51)["delta"] == pytest.approx(0, abs=1e-14)
    with pytest.raises(ValueError):
        paired([got], [ref.reverse()], 42, 51)


@pytest.mark.parametrize("name", MODELS)
def test_adapters_predict_and_observe_iterations(name):
    train, inner = examples("a"), examples("b")
    metric = SearchMetric(inner)
    data = ModelData(name, train, inner=inner)
    patience = 0 if name == "logistic" else 3
    model = fit(data, 8, 2, 42, patience, metric)
    stored, best, converged = iteration_counts(name, model)
    assert 1 <= stored <= 8
    if patience:
        curve = inner_history(name, model)
        assert len(curve) == stored and 1 <= best <= stored
    else:
        assert isinstance(converged, bool)
    scores = predict(model, data, "inner", stored if patience else None)
    assert 0 <= metric.mean(scores) <= 1
