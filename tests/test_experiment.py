from pathlib import Path

import pytest

from ltr.experiment import parser, ranking
from ltr.experiment_config import load


def test_help_on_all_commands():
    for command in ("list", "run", "status", "compare", "report", "journal", "best"):
        with pytest.raises(SystemExit) as exc:
            parser().parse_args([command, "--help"])
        assert exc.value.code == 0


def test_finalist_matrix_matches_screening():
    _, matrix = load(Path("configs/experiments/f0-finalists.yaml"))
    actual = {(r["model"], r["fold"]): next(iter(r["parameters"].values())) for r in matrix}
    assert len(actual) == 10
    assert actual["cat_multi", "A"] == 200 and actual["cat_multi", "B"] == 400
    assert actual["cat_reg", "A"] == 281 and actual["cat_reg", "B"] == 160
    assert actual["logistic", "A"] == 1000


@pytest.mark.parametrize("extra", ["folds: [control]", "threads: 12", "extra: true", "models: {}"])
def test_invalid_config(tmp_path, extra):
    path = tmp_path / "cfg.yaml"
    path.write_text("id: sample\ntitle: T\nhypothesis: H\nmodels: {cat_yeti: {}}\n" + extra)
    with pytest.raises(ValueError):
        load(path)


def test_matrix_and_weighted_ranking(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        "id: t\ntitle: T\nhypothesis: H\nfractions: [0.3,1]\n"
        "models: {cat_yeti: {params: {depth: [4,6]}, by_fold: {B: {iterations: 75}}}}"
    )
    _, matrix = load(p)
    assert len(matrix) == 8
    assert sum(r["parameters"]["iterations"] == 75 for r in matrix) == 4
    with pytest.raises(ValueError):
        p.write_text(p.read_text().replace("depth", "typo"))
        load(p)
    base = {
        "experiment": "t",
        "model": "cat_yeti",
        "fraction": 1.0,
        "variant": 1,
        "identity": {"config_sha256": "a"},
        "status": "FINISHED",
    }
    rows = [
        base | {"fold": f, "metrics": {"ndcg": s, "positive_searches": n}}
        for f, s, n in [("A", 0.3, 10), ("B", 0.2, 30)]
    ]
    assert ranking(rows)[0]["ndcg"] == pytest.approx(0.225)
