import math
import random

import polars as pl
import pytest

from ltr.metrics import paired_interval, per_search, summarize


def frame(rows):
    return pl.DataFrame(rows, schema=["search_id", "item_id", "target", "score"], orient="row")


def test_linear_gain_lexicographic_tie_macro_and_zero_group():
    d = frame([("a", "2", 3, 1), ("b", "x", 1, 1), ("a", "10", 1, 1), ("c", "1", 0, 3)])
    g = per_search(d)
    w = 1 / math.log2(3)
    a = (1 + 3 * w) / (3 + w)
    assert g["search_id"].to_list() == ["a", "b"]
    assert summarize(g) == pytest.approx(
        {"ndcg": (a + 1) / 2, "contact_ndcg": a, "no_contact_ndcg": 1}
    )
    assert summarize(per_search(d.reverse())) == pytest.approx(summarize(g))
    assert summarize(per_search(d.with_columns(pl.col("target").alias("score"))))["ndcg"] == 1


def test_cutoff_at_ten():
    d = frame([("a", str(i), int(i == 10), -i) for i in range(11)])
    assert per_search(d)["ndcg"][0] == 0
    assert per_search(d.slice(1))["ndcg"][0] == pytest.approx(1 / math.log2(11))


def test_randomized_reference():
    rng = random.Random(42)
    rows, expected = [], {}
    for j in range(75):
        group = [
            (str(j), str(i), rng.choice([0, 0, 1, 3]), rng.randrange(4))
            for i in range(rng.randint(1, 100))
        ]
        rows.extend(group)

        def dcg(index, group=group):
            ordered = sorted(group, key=lambda z: (-z[index], z[1]))
            return sum(z[2] / math.log2(i + 2) for i, z in enumerate(ordered[:10]))

        if dcg(2):
            expected[str(j)] = dcg(3) / dcg(2)
    rng.shuffle(rows)
    g = per_search(frame(rows))
    assert dict(g.select("search_id", "ndcg").rows()) == pytest.approx(expected)
    assert paired_interval(g, g, draws=20) == {"delta": 0, "low": 0, "high": 0}
    with pytest.raises(ValueError):
        paired_interval(g, g.reverse())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None])
def test_bad_scores(bad):
    with pytest.raises(ValueError):
        per_search(frame([("a", "1", 1, bad), ("a", "2", 1, 1.0)]))


def test_invalid_candidates_and_empty_denominator():
    d = frame([("a", "x", 0, 0)])
    with pytest.raises(ValueError, match="no searches"):
        summarize(per_search(d))
    with pytest.raises(ValueError, match="Duplicate"):
        per_search(pl.concat([d, d]))
    for row in [("a", "", 1, 0), ("", "1", 1, 0), ("a", "x", 2, 0)]:
        with pytest.raises(ValueError):
            per_search(frame([row]))
