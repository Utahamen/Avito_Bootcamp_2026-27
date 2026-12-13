"""Fold-fitted lemma coverage and product-name matching for Russian listings."""

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import polars as pl

from .text_features import tokenise

COLUMNS = [
    "nlp_lemma_coverage",
    "nlp_idf_coverage",
    "nlp_rarest_match",
    "nlp_translit_coverage",
    "nlp_model_compact_match",
    "nlp_numeric_relative_gap",
    "nlp_reordered",
]
TRANSLIT = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "_", "y", "_", "e", "yu", "ya"],
            strict=True,
        )
    )
)


@lru_cache(maxsize=1)
def analyzer():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=100000)
def lemma(token):
    return analyzer().parse(token)[0].normal_form if re.fullmatch("[а-я]+", token) else token


@lru_cache(maxsize=50000)
def representation(text):
    norm, words, _ = tokenise(text)
    lemmas = tuple(lemma(t) for t in words)
    latin = frozenset(t.translate(TRANSLIT).replace("_", "") for t in words)
    compact = re.sub(r"[^a-zа-я0-9]", "", norm)
    models = re.findall(r"[a-zа-я]+[- .]?[0-9]+[a-zа-я0-9]*", norm)
    numbers = tuple(
        float(n.replace(",", "."))
        for n in re.findall(r"(?<!\d)\d{1,12}(?:[.,]\d{1,5})?(?!\d)", norm)
    )
    return lemmas, latin, compact, models, numbers


class LexicalExtra:
    def __init__(self, train):
        titles = train["title"].drop_nulls().unique()
        self.df = Counter()
        self.documents = 0
        for t in titles:
            words = set(representation(t)[0])
            if words:
                self.df.update(words)
                self.documents += 1

    def features(self, query, title):
        q, qlat, _, models, nums = representation(query or "")
        t, tlat, compact, _, values = representation(title or "")
        qs, ts = set(q), set(t)
        idf = {w: 1 + math.log((1 + self.documents) / (1 + self.df[w])) for w in qs}
        weights = [idf[w] for w in sorted(qs & ts)]
        gap = min((abs(x - y) / max(1, abs(x)) for x in nums for y in values), default=-1.0)
        return (
            len(qs & ts) / max(1, len(qs)),
            sum(weights) / max(1.0, sum(idf.values())),
            max(weights, default=0) / max(idf.values(), default=1),
            len(qlat & tlat) / max(1, len(qlat)),
            any(re.sub(r"[- .]", "", m) in compact for m in models),
            gap,
            bool(q and q != t and sorted(q) == sorted(t)),
        )

    def transform(self, frame):
        result = np.empty((len(frame), len(COLUMNS)), dtype=np.float32)
        for i, (q, t) in enumerate(frame.select("query", "title").iter_rows()):
            result[i] = self.features(q, t)
        return frame.hstack(pl.DataFrame(result, schema=COLUMNS, orient="row"))
