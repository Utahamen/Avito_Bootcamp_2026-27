"""Build and cache feature matrices without passing labels to feature code."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import polars as pl

from . import semantic
from .data import KEY
from .features import BASE
from .personal import ALIASES, BLOCKS, INPUTS, fit_priors, transform
from .relative import F1, F7, f1, f7
from .runtime import digest
from .text_features import F5, TextFeatures

GROUPS = {"F0": BASE, "F1": F1, "F5": F5, "F7": F7} | {
    g: [f"{g.lower()}_{x}" for x in cols] for g, cols in BLOCKS.items()
}


GROUPS["F6_BASE"] = semantic.COLUMNS


def keys_digest(frame, names):
    return hashlib.sha256(frame.select(names).hash_rows(seed=42).to_numpy().tobytes()).hexdigest()


class FeaturePipeline:
    def __init__(self, config, identity, row):
        self.groups = config["features"]
        self.settings = config["nlp"]
        self.directory = Path(config["cache"]["directory"]) / "features"
        self.cache = config["cache"]["features"]
        expanded = list(dict.fromkeys(b for g in self.groups for b in ALIASES.get(g, (g,))))
        self.columns = [col for g in expanded for col in GROUPS[g]]
        self.personal = [g for g in expanded if g in BLOCKS]
        self.core = [g for g in self.groups if g in {"F1", "F5", "F7"}]
        self.context = {
            "data": identity["data_sha256"],
            "code": ":".join(
                digest(Path(__file__).with_name(p)) for p in ("relative.py", "text_features.py")
            ),
            "fold": row["fold"],
            "fraction": row["fraction"],
            "seed": config["seed"],
            "nlp": self.settings,
            "groups": self.core,
        }
        self.events = []
        self.build_seconds = 0.0
        self.extra = ["F6_BASE"] if "F6_BASE" in self.groups else []
        self.encoder = None

    def transform_parts(self, train, **parts):
        """Use only the supplied training partition to fit TF-IDF and BM25."""
        started = perf_counter()
        output = self.core_parts(train, **parts)
        if self.personal:
            priors = (
                fit_priors(train.select("search_id", *INPUTS))
                if "F3_SMOOTH" in self.personal
                else None
            )
            for role, frame in output.items():
                output[role] = self.attach_personal(frame, priors)
        if self.extra:
            state = self.fit_extra(train)
            for role, frame in output.items():
                output[role] = self.attach_extra(frame, state)
            self.encoder = None
        self.build_seconds += perf_counter() - started
        return output

    def fit_extra(self, train):
        return {"encoder": self.get_encoder().spec} if self.extra else {}

    def get_encoder(self):
        if self.encoder is None:
            self.encoder = semantic.Encoder(
                "base", Path(os.environ.get("LTR_EMBEDDING_CACHE", "artifacts/embedding-cache"))
            )
            self.encoder.session.disable_fallback()
        return self.encoder

    def attach_extra(self, frame, state):
        if "encoder" in state:
            encoder = self.get_encoder()
            if encoder.spec != state["encoder"]:
                raise ValueError("Pinned encoder state differs")
            frame = semantic.attach(frame, encoder.scores(frame))
        return frame

    def attach_personal(self, frame, priors):
        if not self.personal:
            return frame
        block = transform(frame.select("search_id", *INPUTS), self.personal, priors)
        return frame.hstack(block.select(c for g in self.personal for c in GROUPS[g]))

    def build_core(self, frame, fitted):
        features = frame
        if "F1" in self.core:
            features = f1(features)
        if "F5" in self.core:
            features = fitted.transform(features)
        if "F7" in self.core:
            features = f7(features)
        return features.select(*KEY, *(c for g in self.core for c in GROUPS[g]))

    def core_parts(self, train, **parts):
        additions = [c for g in self.core for c in GROUPS[g]]
        if not additions:
            return {"train": train, **parts}
        ids = train.select("search_id").unique().sort("search_id")
        input_cols = [*KEY, "price", "pctr", "item_age_days", "category", "location_id"]
        if "F5" in self.groups:
            input_cols += ["query", "title"]
        context = self.context | {
            "fit_ids": keys_digest(ids, ["search_id"]),
            "fit_rows": keys_digest(train, input_cols),
        }
        fitted = None
        output = {}
        for role, frame in {"train": train, **parts}.items():
            context_key = context | {"transform_rows": keys_digest(frame, input_cols)}
            key = hashlib.sha256(json.dumps(context_key, sort_keys=True).encode()).hexdigest()
            path = self.directory / f"{key}.parquet"
            feature_data = None
            if self.cache and path.exists():
                feature_data = pl.read_parquet(path)
                if feature_data.columns != [*KEY, *additions] or not feature_data.select(
                    KEY
                ).equals(frame.select(KEY)):
                    raise ValueError(f"Feature cache keys or schema mismatch: {path}")
            self.events.append({"part": role, "key": key, "hit": feature_data is not None})
            if feature_data is None:
                if "F5" in self.core and fitted is None:
                    fitted = TextFeatures(train.select("query", "title"), self.settings)
                feature_data = self.build_core(frame.select(input_cols), fitted)
                if self.cache:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    tmp = self.directory / f"{key}.{uuid4().hex}.tmp"
                    try:
                        feature_data.write_parquet(tmp, compression="zstd")
                        tmp.replace(path)
                    finally:
                        tmp.unlink(missing_ok=True)
            output[role] = frame.hstack(feature_data.select(additions))
        return output
