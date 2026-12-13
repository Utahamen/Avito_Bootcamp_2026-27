"""Training versus validation exposure distributions on A and B, without labels."""

from ltr.runtime import configure_values


def main():
    configure_values({"threads": 4, "memory_bytes": 24_000_000_000})
    import polars as pl

    from ltr.experiment_config import FOLDS
    from ltr.experiment_worker import write_json
    from ltr.history_features import COVERAGE, FREQ, ExposureHistory, diagnostic
    from ltr.screen import ordered_ids, select_ids

    from .run import OUT

    source = pl.scan_parquet("data/processed/train.parquet").select(
        "day", "search_id", "item_id", "query", "category", "location_id"
    )
    report = []
    for fold, window in FOLDS.items():
        t = source.filter(pl.col("day").is_in(window["train_days"])).collect()
        v = source.filter(pl.col("day") == window["validation_day"]).collect()
        order = ordered_ids(t, 42, "volume")
        for frac in (0.3, 1.0):
            train = select_ids(t, order[: int(len(order) * frac)])
            h = ExposureHistory(train)
            for role, frame in (("train", train), ("validation", v)):
                measured = h.transform(frame, ["F4_FREQ", "F4_COVERAGE"])
                summary = diagnostic(measured)
                report.append(
                    {
                        "fold": fold,
                        "fraction": frac,
                        "role": role,
                        "rows": len(frame),
                        "searches": frame["search_id"].n_unique(),
                        "nonconstant": sum(v["unique"] > 1 for v in summary.values()),
                        "columns": len(FREQ + COVERAGE),
                        "statistics": summary,
                    }
                )
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    write_json(OUT / "reports/history-diagnostics.json", {"partitions": report})


if __name__ == "__main__":
    main()
