"""Search-disjoint, balanced domain classifiers."""

from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .drift_stats import CATEGORICAL, family, feature_views

EXCLUDED = {"search_id", "item_id", "user_id", "day", "target", "query", "title"}
GROUPS = {
    "listing": {"listing", "categorical"},
    "without_personal": {"listing", "categorical", "text", "within_search"},
    "with_personal": {"listing", "categorical", "text", "within_search", "personal"},
}


def split_searches(frame, fraction, seed):
    ids = (
        frame.select("search_id")
        .unique()
        .with_columns(pl.col("search_id").hash(seed).alias("_hash"))
        .sort("_hash", "search_id")
        .select("search_id")
    )
    if len(ids) < 2:
        raise ValueError("Domain split needs at least two searches per day")
    holdout = ids.head(min(len(ids) - 1, max(1, round(len(ids) * fraction))))
    return tuple(
        frame.join(holdout, on="search_id", how=how, maintain_order="left")
        for how in ("anti", "semi")
    )


def domain_frame(a, b):
    if set(a["search_id"]).intersection(b["search_id"]):
        raise ValueError("A search belongs to both domains")
    return pl.concat(
        [a.with_columns(pl.lit(0).alias("_domain")), b.with_columns(pl.lit(1).alias("_domain"))]
    )


def domain_weights(frame):
    inverse = 1 / pl.len().over("search_id")
    return (
        frame.select((inverse / inverse.sum().over("_domain") * len(frame) / 2).alias("weight"))
        .to_series()
        .to_numpy()
    )


def features_for(columns, group):
    return [c for c in columns if c not in EXCLUDED | {"_domain"} and family(c) in GROUPS[group]]


def design(frame, columns):
    cats = [c for c in CATEGORICAL if c in columns]
    return frame.select(
        [
            pl.col(c).cast(pl.String).fill_null("__missing__").alias(c)
            if c in cats
            else pl.when(pl.col(c).is_finite()).then(pl.col(c)).cast(pl.Float32).alias(c)
            for c in columns
        ]
    ).to_pandas(), cats


def fit_model(name, x, y, weights, cats, cfg):
    if name == "CatBoostClassifier":
        model = CatBoostClassifier(
            iterations=cfg["iterations"],
            depth=5,
            learning_rate=0.1,
            random_seed=cfg["seed"],
            thread_count=cfg["threads"],
            verbose=False,
            allow_writing_files=False,
            cat_features=cats,
        )
        return model.fit(x, y, sample_weight=weights)

    numeric = [c for c in x if c not in cats]
    encode = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    StandardScaler(),
                ),
                numeric,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cats),
        ],
        sparse_threshold=1.0,
    )
    model = make_pipeline(
        encode, LogisticRegression(max_iter=cfg["logistic_max_iter"], random_state=cfg["seed"])
    )
    return model.fit(x, y, logisticregression__sample_weight=weights)


def permute_groups(frame, rng):
    """Shuffle whole, equal-sized searches jointly across domain labels."""
    positions = (
        pd.DataFrame({"search": frame["search_id"].to_list()}).groupby("search", sort=False).indices
    )
    by_size = {}
    for indices in positions.values():
        by_size.setdefault(len(indices), []).append(indices)
    order = np.arange(len(frame))
    for group in by_size.values():
        for dest, source in zip(group, rng.permutation(len(group)), strict=True):
            order[dest] = group[source]
    return order


def permutation(model, x, frame, base, cfg):
    y = frame["_domain"].to_numpy()
    weights = domain_weights(frame)
    rng = np.random.default_rng(cfg["seed"])
    for block in dict.fromkeys(map(family, x.columns)):
        columns = [c for c in x if family(c) == block]
        deltas = []
        for _ in range(cfg["permutations"]):
            order = permute_groups(frame, rng)
            changed = x.copy()
            changed[columns] = x[columns].iloc[order].to_numpy()
            score = model.predict_proba(changed)[:, 1]
            deltas.append(base - roc_auc_score(y, score, sample_weight=weights))
        yield {
            "family": block,
            "importance": float(np.mean(deltas)),
            "std": float(np.std(deltas)),
            "repeats": len(deltas),
        }


def adversarial(days, cfg, identity):
    rows, importance = [], []
    for left, right in cfg["pairs"]:
        a, av = split_searches(days[left], cfg["holdout"], cfg["seed"])
        b, bv = split_searches(days[right], cfg["holdout"], cfg["seed"])
        if set(days[left]["search_id"]).intersection(days[right]["search_id"]):
            raise ValueError("Temporal domains overlap by search_id")
        views = feature_views(
            a,
            {"left_holdout": av, "right_train": b, "right_holdout": bv},
            cfg,
            identity,
            f"domain-{left}-{right}",
        )
        fit = domain_frame(views["train"], views["right_train"])
        valid = domain_frame(views["left_holdout"], views["right_holdout"])
        fit_weight, valid_weight = map(domain_weights, (fit, valid))
        for group in GROUPS:
            columns = features_for(fit.columns, group)
            x, cats = design(fit, columns)
            vx, _ = design(valid, columns)
            for name in ("LogisticRegression", "CatBoostClassifier"):
                start = perf_counter()
                model = fit_model(name, x, fit["_domain"].to_numpy(), fit_weight, cats, cfg)
                fit_time = perf_counter() - start
                prob = model.predict_proba(vx)[:, 1]
                auc = roc_auc_score(valid["_domain"], prob, sample_weight=valid_weight)
                query = (
                    valid.select("search_id", "_domain")
                    .with_columns(pl.Series("_prob", prob))
                    .group_by("search_id")
                    .agg(pl.col("_domain").first(), pl.col("_prob").mean())
                )
                common = {"reference": left, "other": right, "group": group, "model": name}
                counts = {
                    f"{scope}_{name}": frame.filter(pl.col("_domain") == domain)[
                        "search_id"
                    ].n_unique()
                    for scope, frame in (("train", fit), ("holdout", valid))
                    for name, domain in (("reference", 0), ("other", 1))
                }
                iterations = (
                    int(model[-1].n_iter_.max())
                    if name == "LogisticRegression"
                    else model.tree_count_
                )
                rows.append(
                    common
                    | counts
                    | {
                        "auc_row_query_weighted": auc,
                        "auc_search": roc_auc_score(query["_domain"], query["_prob"]),
                        "fit_rows": len(fit),
                        "holdout_rows": len(valid),
                        "fit_seconds": fit_time,
                        "iterations": iterations,
                    }
                )
                importance.extend(common | item for item in permutation(model, vx, valid, auc, cfg))
                del model
    return rows, importance
