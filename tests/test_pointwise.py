import numpy as np
import polars as pl
import pytest

from ltr.contact_search import scores_for
from ltr.experiment_config import objective_config
from ltr.pointwise import (
    binary_components,
    fit_pointwise,
    idcg,
    training_inputs,
    undo_label_weights,
)
from ltr.screen_models import ModelData


def sample():
    return pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b", "b", "c"],
            "item_id": ["1", "2", "1", "2", "3", "1"],
            "target": [1, 3, 0, 1, 3, 0],
            "pctr": [0.1, 0.4, 0.3, 0.2, 0.1, 0.4],
        }
    )


def spec(**kwargs):
    return objective_config(kwargs, ["cat_multi"], {"enabled": False})


def test_idcg_official_gain_and_selection():
    frame = sample()
    expected = 3 + 1 / np.log2(3)
    assert idcg(frame).tolist() == pytest.approx([expected] * 5 + [0])
    _, weights, keep = training_inputs(frame, spec(idcg="weight"), 42)
    assert keep.tolist() == [True] * 5 + [False]
    assert weights.tolist() == pytest.approx([1 / expected] * 5 + [0])
    objective = objective_config({"idcg": "target"}, ["cat_reg"], {"enabled": False})
    y, _, _ = training_inputs(frame, objective, 42)
    assert y[1] == pytest.approx(3 / expected)


def test_sampling_is_fixed_and_includes_every_action():
    f = sample()
    cfg = spec(negative_fraction=0.1)
    _, w, k = training_inputs(f, cfg, 42)
    _, _, kr = training_inputs(f.reverse(), cfg, 42)
    assert k.tolist() == kr[::-1].tolist()
    assert k[f["target"].to_numpy() > 0].all()
    assert w[f["target"].to_numpy() == 0].tolist() == [10, 10]


def test_binary_label_semantics_and_undo_weighting():
    y = np.array([0, 1, 3])
    independent = binary_components(y, "independent_binary")
    conditional = binary_components(y, "conditional_binary")
    assert independent["open_only"][0].tolist() == [False, True, False]
    assert conditional["action"][0].tolist() == [False, True, True]
    assert conditional["contact_given_action"][1].tolist() == [False, True, True]
    assert undo_label_weights([[0.5, 0.5]], [1, 3])[0, 1] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        spec(strategy="conditional_binary", class_weights={"3": 3})


@pytest.mark.parametrize("name", ["cat_multi", "lgb_multi", "logistic"])
@pytest.mark.parametrize("strategy", ["multiclass", "independent_binary", "conditional_binary"])
def test_components_infer_without_labels(name, strategy):
    f = sample()
    data = ModelData(name, f, columns=["pctr"], valid=f.drop("target"))
    settings = objective_config({"strategy": strategy}, [name], {"enabled": False})
    model, counts, _ = fit_pointwise(data, f, 4, 2, 42, settings, {})
    result, p = model.predict(data.x["valid"])
    assert np.isfinite(result).all() and np.allclose(result, p["p1"] + 3 * p["p3"])
    assert len(counts) == (1 if strategy == "multiclass" else 2)
    if strategy == "conditional_binary":
        assert np.allclose(p["p3"], p["p_action"] * p["p_contact_given_action"])


def test_saved_probabilities_required():
    f = sample()
    with pytest.raises(ValueError, match="final score"):
        scores_for(f.with_columns(pl.lit(0.5).alias("score")), [1])
    totals = scores_for(f.with_columns(pl.lit(0.3).alias("p1"), pl.lit(0.4).alias("p3")), [1, 3])
    assert totals[0] == totals[1] and totals[0][1] == 2
