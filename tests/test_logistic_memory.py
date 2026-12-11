import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ltr.logistic_preprocess import ColumnMedianImputer, LogisticDesign


def reference(numeric, categorical):
    return ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                numeric,
            ),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value=-1),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                categorical,
            ),
        ]
    )


def test_median_preserves_fit_indicators_and_empty_column(tmp_path):
    import joblib

    train = pd.DataFrame(
        {
            "first": np.array([np.nan, 2, 4, 8], np.float32),
            "empty": np.full(4, np.nan, np.float32),
            "last": np.array([1, 3, np.nan, np.nan], np.float32),
            "full": np.arange(4, dtype=np.float32),
        }
    )
    test = train.iloc[:2].copy()
    test.loc[0, "empty"] = 7
    test.loc[0, "full"] = np.nan
    old = SimpleImputer(strategy="median", add_indicator=True).fit(train)
    new = ColumnMedianImputer().fit(train)
    np.testing.assert_equal(new.statistics_, old.statistics_)
    np.testing.assert_equal(new.transform(test), old.transform(test))
    assert new.get_feature_names_out().tolist() == old.get_feature_names_out().tolist()
    joblib.dump(new, tmp_path / "imputer.joblib")
    del train, new
    loaded = joblib.load(tmp_path / "imputer.joblib")
    np.testing.assert_equal(loaded.transform(test), old.transform(test))


@pytest.mark.parametrize("wide", [False, True])
def test_design_order_dtype_format_and_predictions(wide, tmp_path):
    import joblib

    rng = np.random.default_rng(42)
    n = 121
    frame = pd.DataFrame(
        {
            "num2": rng.standard_normal(n).astype(np.float32),
            "num1": rng.standard_normal(n).astype(np.float32),
            "empty": np.full(n, np.nan, np.float32),
            "catA": np.arange(n) if wide else np.arange(n) % 2,
            "catB": np.arange(n) % 3,
        }
    )
    frame.loc[2::5, "num1"] = np.nan
    numeric = ["num1", "empty", "num2"]
    categories = ["catA", "catB"]
    y = np.resize([0, 1, 3], n)
    test = frame.iloc[::-3].copy()
    test.loc[test.index[0], "catA"] = 999
    test.loc[test.index[0], "empty"] = 123
    old = make_pipeline(
        reference(numeric, categories), LogisticRegression(max_iter=1000, random_state=42)
    )
    prep = LogisticDesign(numeric, categories, batch_rows=7, scale_width=2)
    new = make_pipeline(prep, LogisticRegression(max_iter=1000, random_state=42))
    old.fit(frame, y)
    new.fit(frame, y)
    a = old[0].transform(test)
    b = new[0].transform(test)
    assert sparse.issparse(a) == sparse.issparse(b) == wide
    assert a.dtype == b.dtype == np.float64
    if wide:
        assert b.indices.dtype == np.int32
        a, b = a.toarray(), b.toarray()
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-7)
    assert old[0].get_feature_names_out().tolist() == new[0].get_feature_names_out().tolist()
    expected = old.predict_proba(test)
    np.testing.assert_allclose(new.predict_proba(test), expected, rtol=0, atol=2e-6)
    joblib.dump(new, tmp_path / "model.joblib")
    del new, old, frame
    restored = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(restored.predict_proba(test), expected, rtol=0, atol=2e-6)
