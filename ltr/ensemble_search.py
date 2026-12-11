"""Budgeted, fold-local ensemble search."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .ensemble import weights_array


@dataclass
class Choice:
    value: float
    weights: np.ndarray

    def key(self):
        return (
            round(self.value, 14),
            -int(np.count_nonzero(self.weights)),
            tuple(self.weights.tolist()),
        )


def search(objective, n, strategy, budget, max_active, seed, alphas):
    rng = np.random.default_rng(seed)
    memo = {}
    best = None

    def evaluate(w):
        nonlocal best
        if np.count_nonzero(w) > max_active:
            return None
        w = weights_array(w, n)
        key = tuple(w.round(12))
        if key in memo:
            return memo[key]
        if len(memo) >= budget:
            return None
        choice = Choice(objective(w), w.copy())
        memo[key] = choice
        if best is None or choice.key() > best.key():
            best = choice
        return choice

    eye = np.eye(n)
    equal = np.zeros(n)
    equal[:max_active] = 1 / max_active
    evaluate(equal)
    if strategy == "equal":
        return best, len(memo)
    for row in eye:
        evaluate(row)
    if strategy in {"pair", "extended"} and max_active >= 2:
        pairs = list(combinations(range(n), 2))
        pair_limit = max(n + 1, budget - 18) if strategy == "pair" else max(n + 1, budget // 3)
        winners = {}
        for frac in [0.5, *[i / 10 for i in range(1, 10) if i != 5]]:
            for i, j in pairs:
                if len(memo) >= pair_limit:
                    break
                c = evaluate(frac * eye[i] + (1 - frac) * eye[j])
                if c and ((i, j) not in winners or c.key() > winners[i, j].key()):
                    winners[i, j] = c
            if len(memo) >= pair_limit:
                break
        for (i, j), c in sorted(winners.items(), key=lambda x: x[1].key(), reverse=True)[:3]:
            for delta in (-0.08, -0.04, -0.02, 0.02, 0.04, 0.08):
                frac = c.weights[i] + delta
                if 0 < frac < 1 and (
                    strategy == "pair" or len(memo) < max(pair_limit, budget // 2)
                ):
                    evaluate(frac * eye[i] + (1 - frac) * eye[j])
    if strategy == "extended":
        counts = np.zeros(n)
        greedy_end = max(len(memo), budget // 2)
        while len(memo) < greedy_end and counts.sum() < n * 4:
            options = []
            for row in eye:
                c = evaluate((counts + row) / (counts.sum() + 1))
                if c:
                    options.append(c)
                if len(memo) >= greedy_end:
                    break
            if not options:
                break
            counts = max(options, key=Choice.key).weights * (counts.sum() + 1)
        for t in range(budget * 2):
            if len(memo) >= budget * 3 // 4:
                break
            size = int(rng.integers(1, max_active + 1))
            ids = rng.choice(n, size, replace=False)
            w = np.zeros(n)
            w[ids] = rng.dirichlet(np.full(size, alphas[t % len(alphas)]))
            evaluate(w)
        for step in (0.10, 0.05, 0.02, 0.01):
            origin = best.weights.copy()
            for i, j in combinations(range(n), 2):
                for a, b in [(i, j), (j, i)]:
                    if origin[a] > 0:
                        w = origin.copy()
                        amount = min(step, w[a])
                        w[a] -= amount
                        w[b] += amount
                        evaluate(w)
                if len(memo) >= budget:
                    break
    return best, len(memo)
