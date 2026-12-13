"""Evaluate the same fixed sample of whole development searches with every encoder."""

import argparse
import time

from ltr.runtime import configure_values


def benchmark(name):
    _, peak = configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
    import mlflow
    import numpy as np
    import polars as pl

    from ltr.experiment_config import FOLDS, NLP
    from ltr.experiment_worker import write_json
    from ltr.feature_pipeline import FeaturePipeline, keys_digest
    from ltr.gpu_telemetry import NvidiaMonitor
    from ltr.metrics import summarize
    from ltr.screen import SearchMetric, load_fold, ordered_ids, select_ids
    from ltr.semantic import Encoder
    from ltr.tracking import setup as tracking

    from .run import OUT, STUDY, setup

    identity = setup()
    rt = {
        "cache": "data/processed",
        "screen": {"folds": FOLDS},
        "output": "artifacts",
        "experiment": "features-01-encoders",
    }
    tracking(rt)
    out = OUT / "encoders"
    out.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name=name) as run:
        train, valid = load_fold(rt, "B", text=True)
        ids = ordered_ids(train, 42, "volume")
        train = select_ids(train, ids[: int(len(ids) * 0.3)])
        pipe = FeaturePipeline(
            {
                "features": ["F0", "F1", "F5", "F7"],
                "seed": 42,
                "nlp": NLP,
                "cache": {"directory": "data/processed", "features": True},
            },
            identity,
            {"fold": "B", "fraction": 0.3},
        )
        parts = pipe.core_parts(train, valid=valid)
        frame = select_ids(
            parts["valid"],
            ordered_ids(valid, 42, "encoder-benchmark")[: STUDY["encoder_sample_searches"]],
        )
        del parts, train, valid
        metric = SearchMetric(frame)
        unique = {c: frame[c].drop_nulls().n_unique() for c in ("query", "title")}
        full = (
            pl.scan_parquet("data/processed/train.parquet")
            .filter(pl.col("day") <= 2)
            .select(pl.col("query", "title").drop_nulls().n_unique())
            .collect()
            .row(0, named=True)
        )
        monitor = NvidiaMonitor("0")
        monitor.start()
        try:
            init = time.perf_counter()
            encoder = Encoder(name, OUT / "benchmark-cache")
            # Verify batch invariance before scoring real text.
            a = encoder.batch_encode(["query: синяя рубашка", "passage: мужская рубашка"])
            b = np.concatenate(
                [
                    encoder.batch_encode([x])
                    for x in ("query: синяя рубашка", "passage: мужская рубашка")
                ]
            )
            error = float(np.abs(a - b).max())
            if error > 1e-4:
                raise ValueError(f"Unstable batch embeddings: {error}")
            init = time.perf_counter() - init
            existed = encoder.path.exists()
            tic = time.perf_counter()
            scores = encoder.scores(frame)
            elapsed = time.perf_counter() - tic
        finally:
            telemetry = monitor.stop()
        quality = {
            k: summarize(metric.groups(v))
            for k, v in {
                "cosine": scores,
                **{c: frame[c].to_numpy() for c in ("f5_bm25", "f5_word_tfidf", "f5_char_tfidf")},
            }.items()
        }
        record = {
            "model": name,
            "encoder": encoder.spec,
            "identity": identity,
            "run_id": run.info.run_id,
            "rows": len(frame),
            "query_count": frame["search_id"].n_unique(),
            "positive_searches": len(metric.ids),
            "cohort_sha256": keys_digest(frame, ["search_id", "item_id"]),
            "unique_queries": unique["query"],
            "unique_titles": unique["title"],
            "unique_share_queries": unique["query"] / len(frame),
            "unique_share_titles": unique["title"] / len(frame),
            "cache_preexisted": existed,
            "batch_max_abs_error": error,
            "quality": quality,
            "seconds": elapsed,
            "init_seconds": init,
            "unique_per_second": sum(unique.values()) / elapsed,
            "cache_bytes": encoder.path.stat().st_size,
            "estimated_seconds_train_days_0_2": elapsed * sum(full.values()) / sum(unique.values()),
            "peak_bytes": peak(),
            "gpu": telemetry,
        }
        mlflow.log_dict(record, "benchmark.json")
        mlflow.log_metrics(quality["cosine"] | {"seconds": elapsed, "peak_bytes": peak()})
        write_json(out / f"{name}.json", record)
        print(name, quality["cosine"], round(record["unique_per_second"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("encoder", choices=["small", "base"])
    benchmark(p.parse_args().encoder)
