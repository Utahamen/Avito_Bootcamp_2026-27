"""Ranking losses defined only within complete queries."""

import numpy as np
import torch
from torch.nn import functional as F


def pairs(labels, lengths, cap, rng):
    """Sample uniformly from the Cartesian products of ordered relevance tiers."""
    edges, group_ids = [], []
    for group, size in enumerate(lengths):
        row = labels[group, :size]
        tiers = [np.flatnonzero(row == value) for value in (0, 1, 3)]
        blocks = [(tiers[high], tiers[low]) for high, low in ((1, 0), (2, 0), (2, 1))]
        counts = [len(winners) * len(losers) for winners, losers in blocks]
        total = sum(counts)
        chosen = rng.choice(total, cap, replace=False) if total > cap else np.arange(total)
        start = 0
        for (winners, losers), count in zip(blocks, counts, strict=True):
            offsets = chosen[(chosen >= start) & (chosen < start + count)] - start
            if len(offsets):
                edges.append(
                    np.stack([winners[offsets // len(losers)], losers[offsets % len(losers)]])
                )
                group_ids.append(np.full(len(offsets), group))
            start += count
    if not edges:
        return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(edges, axis=1), np.concatenate(group_ids)


def swap_weights(scores, target, mask, groups, winners, losers):
    """Detached absolute change in official linear-gain NDCG@10."""
    with torch.no_grad():
        width = scores.shape[1]
        positions = torch.arange(width, device=scores.device)
        discount = torch.where(positions < 10, 1 / torch.log2(positions + 2.0), 0.0)
        order = scores.masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True)
        discounts = torch.zeros_like(scores).scatter_(1, order, discount.expand_as(scores))
        ideal = target.masked_fill(~mask, 0).sort(dim=1, descending=True).values @ discount
        change = (target[groups, winners] - target[groups, losers]) * (
            discounts[groups, winners] - discounts[groups, losers]
        )
        denominator = ideal[groups]
        return torch.where(denominator > 0, change.abs() / denominator.clamp_min(1e-12), 0)


def ranking_loss(name, scores, target, mask, edge=None, groups=None):
    if name == "listnet":
        keep = (target.masked_fill(~mask, 0) > 0).any(dim=1)
        if not keep.any():
            return scores.sum() * 0
        weights = target.masked_fill(~mask, -torch.inf).softmax(dim=1)
        log_probs = scores.masked_fill(~mask, -torch.inf).log_softmax(dim=1).masked_fill(~mask, 0)
        return -(weights[keep] * log_probs[keep]).sum(dim=1).mean()
    if name not in ("ranknet", "lambdarank"):
        raise ValueError(f"Unknown loss: {name}")
    winners, losers = edge
    if not groups.numel():
        return scores.sum() * 0
    values = F.softplus(scores[groups, losers] - scores[groups, winners])
    if name == "lambdarank":
        values = values * swap_weights(scores, target, mask, groups, winners, losers)
    # Every comparable query has equal mass before the optional LambdaRank weights.
    n = len(scores)
    counts = torch.bincount(groups, minlength=n)
    totals = scores.new_zeros(n).scatter_add(0, groups, values)
    return (totals / counts.clamp_min(1))[counts > 0].mean()
