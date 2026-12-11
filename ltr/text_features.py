"""Fit corpus statistics on train and transform aligned query/title pairs."""

import re
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np
import polars as pl
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize as l2_normalize

TOKEN = re.compile(r"[^\W_]+(?:[-./+][^\W_]+)*", re.UNICODE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
FUZZ = ("ratio", "partial_ratio", "token_sort_ratio", "token_set_ratio")
LEXICAL = (
    "query_chars",
    "title_chars",
    "query_tokens",
    "title_tokens",
    "query_unique",
    "title_unique",
    "token_overlap",
    "jaccard",
    "query_coverage",
    "title_coverage",
    "exact_match",
    "query_in_title",
    "first_token_match",
    "number_coverage",
    "number_mismatch",
    "alnum_match",
    "query_missing",
    "title_missing",
    *FUZZ,
)
F5 = [f"f5_{x}" for x in (*LEXICAL, "bm25", "word_tfidf", "char_tfidf")]


def tokens(text):
    return TOKEN.findall(text)


def tokenise(text):
    raw = " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())
    norm = raw.replace("ё", "е")
    return norm, tokens(norm), tokens(raw)


def lexical(q, t):
    qtext, qt, qr = q
    ttext, tt, tr = t
    qs, ts = set(qt), set(tt)
    common = len(qs & ts)
    qn, tn = set(NUMBER.findall(qtext)), set(NUMBER.findall(ttext))
    alnum = lambda x: any(c.isalpha() for c in x) and any(c.isdigit() for c in x)
    return (
        len(qtext),
        len(ttext),
        len(qt),
        len(tt),
        len(qs),
        len(ts),
        common,
        common / max(1, len(qs | ts)),
        common / max(1, len(qs)),
        common / max(1, len(ts)),
        bool(qtext and qtext == ttext),
        bool(qtext and qtext in ttext),
        bool(qt and tt and qt[0] == tt[0]),
        len(qn & tn) / max(1, len(qn)),
        bool(qn ^ tn),
        any(alnum(x) for x in set(qr) & set(tr)),
        not qtext,
        not ttext,
        *(getattr(fuzz, k)(qtext, ttext) / 100 if qtext and ttext else 0 for k in FUZZ),
    )


class SparseSimilarity:
    """Count document frequencies, then build only bounded batch-sized sparse matrices."""

    def __init__(self, corpus, analyzer, limit):
        kwargs = (
            {"analyzer": "word", "ngram_range": (1, 2), "tokenizer": tokens, "token_pattern": None}
            if analyzer == "word"
            else {"analyzer": "char", "ngram_range": (3, 5)}
        )
        analyze = CountVectorizer(lowercase=False, **kwargs).build_analyzer()
        df = Counter()
        for text in corpus:
            df.update(set(analyze(text)))
        selected = sorted(df, key=lambda x: (-df[x], x))[:limit]
        self.vectorizer = None
        if selected:
            self.vectorizer = CountVectorizer(
                lowercase=False,
                vocabulary={t: i for i, t in enumerate(selected)},
                dtype=np.float32,
                **kwargs,
            )
            self.idf = np.asarray(
                [np.log((1 + len(corpus)) / (1 + df[t])) + 1 for t in selected], dtype=np.float32
            )

    def cosine(self, queries, titles):
        if self.vectorizer is None:
            return np.zeros(len(queries), dtype=np.float32)
        unique = list(dict.fromkeys([*queries, *titles]))
        ix = {t: i for i, t in enumerate(unique)}
        counts = self.vectorizer.transform(unique)
        counts.data *= self.idf[counts.indices]
        vec = l2_normalize(counts, copy=False)
        q, t = ([ix[x] for x in side] for side in (queries, titles))
        return np.asarray(vec[q].multiply(vec[t]).sum(axis=1)).ravel().clip(0, 1)


class TextFeatures:
    def __init__(self, train, settings):
        self.batch = settings["batch_size"]
        self.parse = lru_cache(maxsize=32768)(tokenise)
        titles = {self.parse(t)[0] for t in train["title"].unique()}
        titles.discard("")
        titles = sorted(titles)
        corpus = sorted(set(titles) | {self.parse(q)[0] for q in train["query"].unique()} - {""})
        df = Counter()
        lengths = 0
        for title in titles:
            tt = tokens(title)
            df.update(set(tt))
            lengths += len(tt)
        n = len(titles)
        self.avgdl = lengths / n if n else 0
        self.idf = {t: float(np.log1p((n - v + 0.5) / (v + 0.5))) for t, v in df.items()}
        self.word = SparseSimilarity(corpus, "word", settings["word_limit"])
        self.char = SparseSimilarity(corpus, "char", settings["char_limit"])

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "parse"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.parse = lru_cache(maxsize=32768)(tokenise)

    def bm25(self, query, title):
        if not self.avgdl or not query or not title:
            return 0.0
        counts = Counter(title)
        scaling = 1.5 * (0.25 + 0.75 * len(title) / self.avgdl)
        return sum(
            self.idf.get(t, 0) * counts[t] * 2.5 / (counts[t] + scaling)
            for t in sorted(set(query))
            if counts[t]
        )

    def transform(self, frame):
        result = np.empty((frame.height, len(F5)), dtype=np.float32)
        for offset in range(0, frame.height, self.batch):
            part = frame.slice(offset, self.batch)
            qs = [self.parse(x) for x in part["query"]]
            ts = [self.parse(x) for x in part["title"]]
            slab = result[offset : offset + part.height]
            slab[:, : len(LEXICAL)] = [lexical(q, t) for q, t in zip(qs, ts, strict=True)]
            slab[:, len(LEXICAL)] = [self.bm25(q[1], t[1]) for q, t in zip(qs, ts, strict=True)]
            qtext, ttext = ([x[0] for x in side] for side in (qs, ts))
            slab[:, -2] = self.word.cosine(qtext, ttext)
            slab[:, -1] = self.char.cosine(qtext, ttext)
        return frame.hstack(pl.DataFrame(result, schema=F5, orient="row"))
