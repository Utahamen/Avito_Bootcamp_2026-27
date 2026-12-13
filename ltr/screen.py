"""Run one isolated fit and persist query-level screening observations."""

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

from .runtime import configure


def ordered_ids(frame, seed, purpose):
    """Fixed order independent of CSV/Parquet row order, labels and model."""
    ids = frame["search_id"].unique().to_list()

    def key(search_id):
        return hashlib.blake2b(
            f"{seed}/{purpose}/{search_id}".encode(), digest_size=16
        ).digest(), search_id

    return sorted(ids, key=key)


def select_ids(frame, ids):
    import polars as pl

    return frame.join(
        pl.DataFrame({"search_id": ids}, schema={"search_id": pl.String}),
        on="search_id",
        how="semi",
        maintain_order="left",
    )


def load_fold(cfg, fold, *, text=False):
    import polars as pl

    from .data import KEY
    from .features import BASE

    spec = cfg["screen"]["folds"][fold]
    days = spec["train_days"]
    valid_day = spec["validation_day"]
    if max(days) > valid_day - 2:
        raise ValueError("Insufficient temporal gap")
    data = pl.scan_parquet(Path(cfg["cache"]) / "train.parquet").select(
        *KEY, "day", "target", *BASE, *(["query", "title"] if text else [])
    )
    part = data.filter(pl.col("day").is_in([*days, valid_day])).sort(KEY).collect()
    train, valid = part.filter(pl.col("day").is_in(days)), part.filter(pl.col("day") == valid_day)
    if (
        train.is_empty()
        or valid.is_empty()
        or len(set(train["search_id"]).intersection(valid["search_id"]))
    ):
        raise ValueError("Empty partition or overlapping search IDs")
    return train, valid


class SearchMetric:
    """Cache eligible groups and discounts for repeated early stopping evaluations."""

    def __init__(self, frame):
        import numpy as np
        import polars as pl

        from .screen_models import group_sizes

        search, item = pl.col("search_id"), pl.col("item_id")
        if not frame.height or any(
            frame.schema.get(k) != pl.String for k in ("search_id", "item_id")
        ):
            raise ValueError("SearchMetric requires nonempty string search_id and item_id")
        invalid = frame.select(
            (
                search.is_null()
                | item.is_null()
                | (search == "")
                | (item == "")
                | (search < search.shift(1))
                | ((search == search.shift(1)) & (item <= item.shift(1)))
                | ~pl.col("target").is_in([0, 1, 3]).fill_null(False)
            ).any()
        ).item()
        if invalid:
            raise ValueError(
                "SearchMetric requires strictly sorted unique (search_id, item_id) and valid target"
            )
        counts = group_sizes(frame)
        self.n = frame.height
        starts = np.r_[0, np.cumsum(counts, dtype=np.int64)]
        target = frame["target"].to_numpy()
        best = np.maximum.reduceat(target, starts[:-1])
        self.eligible = np.repeat(best > 0, counts)
        self.ids = frame["search_id"].gather(starts[:-1][best > 0]).to_list()
        self.contact = best[best > 0] == 3
        counts = counts[best > 0]
        self.group = np.repeat(np.arange(len(counts)), counts)
        self.target = target[self.eligible]
        self.order = np.arange(len(self.target))
        rank = self.order - np.repeat(np.r_[0, np.cumsum(counts)[:-1]], counts)
        self.top = rank < 10
        self.discount = 1 / np.log2(2 + rank[self.top])
        self.ideal = self._dcg(self.target.astype(float))

    def _dcg(self, score):
        import numpy as np

        ordered = np.lexsort((self.order, -score, self.group))[self.top]
        return np.bincount(
            self.group[ordered],
            weights=self.target[ordered] * self.discount,
            minlength=len(self.ids),
        )

    def values(self, scores):
        import numpy as np

        scores = np.asarray(scores)
        if np.shape(scores) != (self.n,) or not np.isfinite(scores).all() or not self.ids:
            raise ValueError("Missing or invalid predictions or no eligible searches")
        return self._dcg(scores[self.eligible].astype(float)) / self.ideal

    def mean(self, scores):
        return float(self.values(scores).mean())

    def groups(self, scores):
        import polars as pl

        return pl.DataFrame(
            {"search_id": self.ids, "contact": self.contact, "ndcg": self.values(scores)}
        )


def train_run(
    args,
    cfg,
    train,
    valid,
    peak,
    mlflow,
    *,
    hyperparameters=None,
    save=None,
    pipeline=None,
    objective=None,
    ranking_loss=None,
    raw_rank_labels=False,
):
    import numpy as np

    from .metrics import summarize
    from .screen_models import ModelData, fit, inner_history, iteration_counts, predict

    name, phase = args.model, args.phase
    spec, threads = cfg["screen"], cfg["threads"]
    seed = spec["seed"]
    model_seed = getattr(args, "model_seed", seed)
    search_count = lambda frame: frame["search_id"].n_unique()
    start = time.perf_counter()
    prepare_seconds = 0.0
    inference_seconds = 0.0
    if args.fraction != 1:
        ids = ordered_ids(train, seed, "volume")
        train = select_ids(train, ids[: int(len(ids) * args.fraction)])
    params = {
        "phase": phase,
        "fold": args.fold,
        "fraction": args.fraction,
        "seed": seed,
        "features": "+".join(pipeline.groups) if pipeline else "F0",
        "model_id": name,
        "threads": threads,
        "train_rows": train.height,
        "train_searches": search_count(train),
        "train_contacts": int((train["target"] == 3).sum()),
        "valid_rows": valid.height,
        "valid_searches": search_count(valid),
        **cfg["screen"]["folds"][args.fold],
    }
    if hasattr(args, "model_seed"):
        params.update(model_seed=model_seed, ranking_loss=ranking_loss or "default")
    metric = SearchMetric(valid)
    result = {}
    trajectory = []
    native_curve = []
    train_seconds = 0.0
    chosen = args.iterations
    if name == "pctr":
        scores = valid["pctr"].to_numpy().astype(np.float32)
    else:

        def model_data(train_part, **parts):
            if pipeline is None:
                return ModelData(name, train_part, raw_rank_labels=raw_rank_labels, **parts)
            processed = pipeline.transform_parts(train_part, **parts)
            return ModelData(
                name, columns=pipeline.columns, raw_rank_labels=raw_rank_labels, **processed
            )

        def timed_fit(data, n, patience=0, stop_metric=None):
            nonlocal train_seconds
            tic = time.perf_counter()
            extra = {"ranking_loss": ranking_loss} if ranking_loss is not None else {}
            model = fit(
                data, n, threads, model_seed, patience, stop_metric, hyperparameters, **extra
            )
            elapsed = time.perf_counter() - tic
            train_seconds += elapsed
            return model, elapsed

        if phase == "duration" and name != "logistic":
            order = ordered_ids(train, seed, "inner")
            cut = max(1, int(len(order) * spec["inner_fraction"]))
            inner = select_ids(train, order[:cut])
            fit_set = select_ids(train, order[cut:])
            diagnostic = select_ids(fit_set, order[cut : 2 * cut])
            params.update(
                inner_rows=inner.height,
                inner_searches=search_count(inner),
                calibration_fit_rows=fit_set.height,
                calibration_fit_searches=search_count(fit_set),
                patience=spec["patience"],
                calibration_max_iterations=spec["max_iterations"],
                inner_seed=seed,
                stop_metric={
                    "cat_yeti": "native NDCG@10 Base",
                    "cat_multi": "native MultiClass",
                    "cat_reg": "native RMSE",
                    "xgb_ndcg": "native ndcg@10- linear",
                }.get(name, "official NDCG@10"),
            )
            mlflow.log_params(params)
            tic = time.perf_counter()
            data = model_data(fit_set, inner=inner, valid=valid, diagnostic=diagnostic)
            prepare_seconds += time.perf_counter() - tic
            stop = SearchMetric(inner)
            diagnostic_metric = SearchMetric(diagnostic)
            model, result["calibration_fit_seconds"] = timed_fit(
                data, spec["max_iterations"], spec["patience"], stop
            )
            stored, native_best, _ = iteration_counts(name, model)
            native_curve = [float(v) for v in inner_history(name, model)]
            print(
                f"Calibration finished at round {len(native_curve)}, best {native_best}", flush=True
            )
            result.update(
                calibration_stored_iterations=stored,
                early_stop_best=native_best,
                early_stop_observed_rounds=len(native_curve),
            )
            step = spec["curve_every"]
            checkpoints = set(range(step, min(200, stored) + 1, step))
            checkpoints.update(n for n in range(250, stored + 1, 50))
            checkpoints.update(
                n
                for n in (1, 80, native_best, stored, *spec.get("extra_checkpoints", []))
                if n and n <= stored
            )
            tic = time.perf_counter()
            for i in sorted(checkpoints):
                trajectory.append(
                    {
                        "iteration": i,
                        "inner_ndcg": stop.mean(predict(model, data, "inner", i)),
                        "fit_sample_ndcg": diagnostic_metric.mean(
                            predict(model, data, "diagnostic", i)
                        ),
                        "outer_ndcg": metric.mean(predict(model, data, "valid", i)),
                    }
                )
            inference_seconds += time.perf_counter() - tic
            chosen = max(trajectory, key=lambda x: (x["inner_ndcg"], -x["iteration"]))["iteration"]
            del model, data, fit_set, inner, diagnostic

        if chosen is None:
            chosen = spec["short_logistic"] if name == "logistic" else spec["short_boost"]
            if phase == "duration":
                chosen = spec["max_iterations"]
        params["requested_iterations"] = chosen
        mlflow.log_params(params)
        tic = time.perf_counter()
        data = model_data(train, valid=valid)
        prepare_seconds += time.perf_counter() - tic
        components = {}
        if objective is None:
            model, result["full_fit_seconds"] = timed_fit(data, chosen)
            actual, _, converged = iteration_counts(name, model)
            result.update(iterations=actual, converged=converged)
            tic = time.perf_counter()
            scores = predict(model, data, "valid")
        else:
            from .pointwise import fit_pointwise

            tic = time.perf_counter()
            model, counts, convergence = fit_pointwise(
                data, train, chosen, threads, seed, objective, hyperparameters
            )
            train_seconds = result["full_fit_seconds"] = time.perf_counter() - tic
            result.update(
                iterations=max(counts.values()),
                component_iterations=counts,
                component_convergence=convergence,
            )
            del data.x["train"]
            tic = time.perf_counter()
            scores, components = model.predict(data.x["valid"])
        inference_seconds += time.perf_counter() - tic
        if save is not None:
            save(model, valid, scores, components)
        if phase == "duration" and name == "logistic":
            trajectory.append(
                {
                    "iteration": actual,
                    "requested": chosen,
                    "outer_ndcg": metric.mean(scores),
                    "fit_seconds": result["full_fit_seconds"],
                }
            )
            del model
            for n in [10, 30, 70, 150, 300, 600]:
                if n >= actual:
                    break
                checkpoint, elapsed = timed_fit(data, n)
                count, _, _ = iteration_counts(name, checkpoint)
                trajectory.append(
                    {
                        "iteration": count,
                        "requested": n,
                        "outer_ndcg": metric.mean(predict(checkpoint, data, "valid")),
                        "fit_seconds": elapsed,
                    }
                )
                del checkpoint
            trajectory.sort(key=lambda x: x["iteration"])
    groups = metric.groups(scores)
    result.update(
        **summarize(groups),
        fit_seconds=train_seconds,
        elapsed_seconds=time.perf_counter() - start,
        peak_bytes=peak(),
        chosen_iterations=chosen,
        prepare_seconds=prepare_seconds,
        inference_seconds=inference_seconds,
    )
    if name == "pctr":
        mlflow.log_params(params)
    return params, result, groups, trajectory, native_curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/screen.yaml"))
    parser.add_argument("--phase", choices=["volume", "duration", "control"], required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--model", required=True)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    cfg, peak = configure(args.config)

    import mlflow
    from mlflow.entities import Metric

    from .screen_models import MODELS
    from .tracking import screen_params, setup

    setup(cfg)
    label = MODELS.get(args.model, args.model)
    run_name = f"{args.phase}/{args.fold}/{args.fraction:.2f}/{label}"
    args.directory.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(parent_run_id=args.parent, run_name=run_name) as run:
        mlflow.log_params(
            {"model": label, "phase": args.phase, "fold": args.fold, "fraction": args.fraction}
        )
        mlflow.log_params({f"initial_{k}": v for k, v in screen_params(label).items()})
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                train, valid = load_fold(cfg, args.fold)
                params, result, groups, trajectory, native_curve = train_run(
                    args, cfg, train, valid, peak, mlflow
                )
            output = {
                **params,
                **result,
                "run_id": run.info.run_id,
                "curve": trajectory,
                "native_curve": native_curve,
                "warnings": sorted({str(item.message) for item in captured}),
            }
            numeric = {k: v for k, v in result.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(numeric)
            timestamp = int(time.time() * 1000)
            mlflow.MlflowClient().log_batch(
                run.info.run_id,
                metrics=[
                    Metric("early_stop_inner_metric", value, timestamp, i)
                    for i, value in enumerate(native_curve, 1)
                ],
            )
            for entry in trajectory:
                for k, v in entry.items():
                    if k not in {"iteration", "requested"}:
                        mlflow.log_metric(f"curve_{k}", v, step=entry["iteration"])
            mlflow.log_dict(output, "result.json")
            groups.write_parquet(args.directory / "groups.parquet")
            tmp = args.directory / "result.tmp"
            tmp.write_text(json.dumps(output, indent=2), encoding="utf-8")
            tmp.replace(args.directory / "result.json")
            print(run_name, f"{result['ndcg']:.6f}", chosen_str(result), flush=True)
        except Exception as error:
            mlflow.set_tag("failure", str(error)[:2000])
            mlflow.log_metric("failed_peak_bytes", peak())
            raise


def chosen_str(result):
    return f"iterations={result['chosen_iterations']} peak={result['peak_bytes'] / 1e9:.2f} GB"


if __name__ == "__main__":
    main()
