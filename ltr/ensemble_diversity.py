"""Query-level diversity diagnostics for candidate models."""

from itertools import combinations

import numpy as np
from scipy.stats import pearsonr

from .ensemble import ranks
from .screen import SearchMetric


def diversity(frame, names):
    metric = SearchMetric(frame)
    score = frame.select(names).to_numpy().T
    rank = ranks(frame, names).to_numpy().T
    counts = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy().astype(int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    group = np.repeat(np.arange(len(counts)), counts)
    pos = np.maximum.reduceat(frame["target"].to_numpy(), starts) > 0
    values = [metric.values(x) for x in score]
    order = np.arange(frame.height)
    before_top = order - np.repeat(starts, counts) < 10
    tops = []
    for scores in score:
        indices = np.lexsort((order, -scores, group))[before_top]
        mask = np.zeros(len(order), dtype=bool)
        mask[indices] = True
        tops.append(mask)
    out = []
    for a, b in combinations(range(len(names)), 2):
        x, y = rank[a] - (counts[group] + 1) / 2, rank[b] - (counts[group] + 1) / 2
        cov = np.add.reduceat(x * y, starts)
        divisor = np.sqrt(np.add.reduceat(x * x, starts) * np.add.reduceat(y * y, starts))
        defined = divisor > 0
        corr = np.divide(cov, divisor, out=np.zeros_like(cov), where=defined)
        pos_def = defined & pos
        delta = values[a] - values[b]
        v, w = values[a], values[b]
        corr_ndcg = (
            float(pearsonr(v, w).statistic) if len(v) > 1 and v.std() > 0 and w.std() > 0 else None
        )
        intersection = np.add.reduceat(tops[a] & tops[b], starts, dtype=int)
        union = np.add.reduceat(tops[a] | tops[b], starts, dtype=int)
        out.append(
            {
                "first": names[a],
                "second": names[b],
                "spearman": float(corr[defined].mean()) if defined.any() else None,
                "spearman_excluded": int((~defined).sum()),
                "spearman_positive": float(corr[pos_def].mean()) if pos_def.any() else None,
                "spearman_positive_excluded": int((pos & ~defined).sum()),
                "top10_jaccard": float((intersection / union).mean()),
                "ndcg_correlation": corr_ndcg,
                "ndcg_correlation_excluded": len(v) if corr_ndcg is None else 0,
                "win": float((delta > 1e-12).mean()),
                "loss": float((delta < -1e-12).mean()),
                "tie": float((np.abs(delta) <= 1e-12).mean()),
            }
        )
    return out, {
        "oracle_ndcg": float(np.max(values, axis=0).mean()),
        "positive_queries": int(pos.sum()),
    }
