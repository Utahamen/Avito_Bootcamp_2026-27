import numpy as np
import pandas as pd
import pytest

from benchmark.benchmark import Metric, xgb_categories


def test_new_validation_values_do_not_change_train_dictionary():
    train = pd.Series([50, 10, 50])
    valid = pd.Series([20, 50])
    a, b = xgb_categories(train, valid)
    altered, _ = xgb_categories(train, pd.Series([0, 5, 7]))
    assert a.categories.tolist() == [10, 50]
    assert a.equals(altered)
    assert b.isna().tolist() == [True, False]
    assert b.codes[1] == a.codes[0]
    old, _ = xgb_categories(train, valid, legacy=True)
    assert old.categories.tolist() == [10, 20, 50]


def test_benchmark_requires_canonical_order():
    d = pd.DataFrame({"search_id": ["a", "a"], "item_id": ["2", "10"], "target": [0, 1]})
    with pytest.raises(ValueError, match="sorted"):
        Metric(d)
    m = Metric(d.sort_values("item_id"))
    assert m.calc(np.ones(2))["ndcg"] == 1
    assert m.calc(np.ones(2))["contact_ndcg"] is None
    with pytest.raises(ValueError, match="predictions"):
        m.calc([np.inf, 0])
