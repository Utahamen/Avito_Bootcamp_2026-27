"""Short synthetic throughput check for all four candidates."""

import argparse
from time import perf_counter

from ltr.runtime import configure_values


def smoke(searches, peak):
    import mlflow
    import numpy as np
    import polars as pl

    from ltr.experiment_worker import write_json
    from ltr.gpu_telemetry import NvidiaMonitor
    from ltr.metrics import per_search, summarize
    from ltr.release import locked
    from ltr.tracking import setup

    from .models import CANDIDATES, fit_model, score
    from .protocol import ROOT, check_neural, settings

    check_neural()
    cfg, release = settings()
    cols = release["components"]["cat-classifier-base"]["columns"]
    rng = np.random.default_rng(42)
    size = 24
    count = searches * size
    target = np.tile([0] * 21 + [1, 1, 3], searches)
    data = {c: rng.normal(size=count).astype(np.float32) for c in cols}
    data.update(
        category=rng.integers(0, 20, count),
        location_id=rng.integers(0, 80, count),
        pctr=rng.uniform(size=count).astype(np.float32),
        search_id=[f"s{i // size:05d}" for i in range(count)],
        item_id=[f"i{i % size:02d}" for i in range(count)],
        target=target,
    )
    frame = pl.DataFrame(data)
    train = frame.head(int(searches * 0.75) * size)
    validation = frame.slice(len(train))
    setup({"output": "artifacts", "experiment": "search-ltr-03-smoke"})
    records = []
    with locked(ROOT / "gpu.lock"):
        for name in CANDIDATES:
            with mlflow.start_run(run_name=name) as run:
                params = (
                    cfg["residual"] | {"iterations": 12}
                    if name == "residual"
                    else cfg["neural"] | {"epochs": 2}
                )
                monitor = NvidiaMonitor("0")
                monitor.start()
                try:
                    model, fit = fit_model(name, train, cols, params, 4, 42)
                    tic = perf_counter()
                    values = score(name, model, validation, cols)
                    inference = perf_counter() - tic
                    timings = monitor.stop()
                except BaseException:
                    monitor.stop()
                    raise
                result = {
                    "candidate": name,
                    "run_id": run.info.run_id,
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "hyperparameters": params,
                    "inference_seconds": inference,
                    "effective": fit,
                    "gpu": timings,
                    "peak_bytes": peak(),
                    **summarize(
                        per_search(
                            validation.select("search_id", "item_id", "target").with_columns(
                                pl.Series("score", values)
                            )
                        )
                    ),
                }
                mlflow.log_params(params)
                mlflow.log_metrics(
                    {"fit_seconds": fit["fit_seconds"], "inference_seconds": inference}
                )
                mlflow.log_dict(result, "synthetic.json")
                records.append(result)
                print(
                    name,
                    f"fit {fit['fit_seconds']:.2f}s",
                    f"inference {inference:.2f}s",
                    flush=True,
                )
        write_json(ROOT / "smoke.json", {"runs": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--searches", type=int, default=512)
    args = parser.parse_args()
    if not 8 <= args.searches <= 1024:
        parser.error("Use 8–1024 synthetic searches")
    _, peak = configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
    smoke(args.searches, peak)
