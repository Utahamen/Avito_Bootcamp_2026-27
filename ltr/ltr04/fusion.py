"""A small prespecified ensemble grid and an exact per-fold transform cache."""

import numpy as np

from ltr.ensemble import ranks, transform
from ltr.ltr02.report import BASE, RAW, RRF, score_spec
from ltr.ltr03.report import GPU, SEEDS, baseline_spec

ARCHIVED = ("residual", "lambdarank")
CANDIDATES = ("xendcg-wide", "xendcg-compact", "classifier-no-location")


class TransformCache:
    def __init__(self, frame):
        self.frame = frame
        self.rank_frame = None
        self.values = {}

    def __call__(self, names, method):
        missing = [n for n in names if (method, n) not in self.values]
        if missing:
            rank_frame = None
            if method.name in {"rank", "rrf", "discounted"}:
                if self.rank_frame is None:
                    self.rank_frame = ranks(
                        self.frame,
                        [
                            c
                            for c in self.frame.columns
                            if c not in {"search_id", "item_id", "target"}
                        ],
                    )
                rank_frame = self.rank_frame.select(missing)
            columns = transform(self.frame, missing, method, rank_frame)
            self.values.update({(method, n): a for n, a in zip(missing, columns, strict=True)})
        return np.stack([self.values[method, n] for n in names])


def grid(available, cfg, *, with_new=False):
    rrf = lambda k: {"name": "rrf", "parameter": k}
    methods = {f"rrf{k}": rrf(k) for k in cfg["rrf_k"]}
    methods.update(
        percentile={"name": "rank"},
        zscore={"name": "zscore"},
        zclip={"name": "zscore", "parameter": cfg["z_clip"]},
    )
    specs = {"both-base": baseline_spec()}
    specs.update(
        {
            f"both-{key}": score_spec(BASE, [0.5, 0.5], method)
            for key, method in methods.items()
            if key != "rrf10"
        }
    )
    for leaf in ARCHIVED:
        if leaf in available:
            specs[leaf] = score_spec([leaf], [1], RAW)
            for w in cfg["new_weights"]:
                specs[f"add-{int(w * 100)}-{leaf}"] = score_spec(
                    [*BASE, leaf], [(1 - w) / 2, (1 - w) / 2, w]
                )
    if set(ARCHIVED) <= available:
        leaves = [*BASE, *ARCHIVED]
        for i, weights in enumerate(cfg["joint_weights"], 1):
            for method in ("rrf5", "rrf10", "rrf20"):
                specs[f"joint-{i}-{method}"] = score_spec(leaves, weights, methods[method])
        for method in ("percentile", "zclip"):
            specs[f"joint-1-{method}"] = score_spec(
                leaves, cfg["joint_weights"][0], methods[method]
            )
        for add in (ARCHIVED, ("residual",), ("lambdarank",)):
            order = [*BASE, *add]
            specs[f"median-{'-'.join(add)}"] = score_spec(
                order, [1 / len(order)] * len(order), {"name": "median_rank"}
            )
    if set(GPU) <= available:
        specs["gpu-best-best"] = score_spec(
            GPU, [0.5, 0.5], numerical_layout={"size": 9, "slots": [0, 2]}
        )
        specs["gpu-classifier-e5-yeti"] = score_spec([GPU[0], BASE[1]], [0.5, 0.5])
        specs["e5-classifier-gpu-yeti"] = score_spec([BASE[0], GPU[1]], [0.5, 0.5])
    if set(SEEDS) <= available:
        leaves = [BASE[0], *SEEDS]
        family = {"classifier": {"order": leaves, "method": RAW}}
        specs["seed-classifier"] = score_spec(leaves, [1 / 3] * 3, RAW)
        for method in ("rrf10", "rrf20", "percentile", "zclip"):
            specs[f"seed-plus-yeti-{method}"] = score_spec(
                [*leaves, BASE[1]], [1 / 6] * 3 + [0.5], methods[method], families=family
            )
        if set(ARCHIVED) <= available:
            specs["seed-joint-rrf10"] = score_spec(
                [*leaves, BASE[1], *ARCHIVED], [0.4 / 3] * 3 + [0.4, 0.1, 0.1], families=family
            )
    if with_new:
        for leaf in CANDIDATES:
            if leaf not in available:
                continue
            specs[leaf] = score_spec([leaf], [1], RAW)
            if leaf == "classifier-no-location":
                specs["replace-no-location"] = score_spec([leaf, BASE[1]], [0.5, 0.5])
            else:
                for w in cfg["new_weights"]:
                    specs[f"add-{int(w * 100)}-{leaf}"] = score_spec(
                        [*BASE, leaf], [(1 - w) / 2, (1 - w) / 2, w], RRF
                    )
    return specs
