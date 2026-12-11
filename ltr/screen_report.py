"""Freeze the development ranking and generate the screening results."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from .screen_models import MODELS


def read_run(root, stage, fold, model, fraction=1.0):
    path = root / stage / fold / f"{fraction:.2f}" / model
    row = json.loads((path / "result.json").read_text())
    groups = pl.read_parquet(path / "groups.parquet")
    return row, groups


def paired(first, second, seed, draws):
    """Resample the same search IDs for both models independently within each day."""
    rng = np.random.default_rng(seed)
    point, trials, count = 0.0, np.zeros(draws), 0
    for a, b in zip(first, second, strict=True):
        if not a["search_id"].equals(b["search_id"]):
            raise ValueError("Mismatched searches for the paired bootstrap")
        delta = a["ndcg"].to_numpy() - b["ndcg"].to_numpy()
        if not len(delta):
            raise ValueError("Cannot bootstrap an empty fold")
        point += delta.sum()
        count += len(delta)
        for start in range(0, draws, 64):
            size = min(64, draws - start)
            trials[start : start + size] += rng.choice(delta, (size, len(delta))).sum(axis=1)
    lo, hi = np.quantile(trials / count, [0.025, 0.975])
    return {"delta": float(point / count), "low": float(lo), "high": float(hi)}


def pooled(frames):
    n = sum(len(frame) for frame in frames)
    return sum(frame["ndcg"].sum() for frame in frames) / n


def volume_groups(root, name, fraction):
    return [read_run(root, "volume", day, name, fraction)[1] for day in ("A", "B")]


def chosen_groups(root, row):
    return [read_run(root, row["variant"], day, row["model_id"])[1] for day in ("A", "B")]


def selection(root, cfg):
    choices = []
    baseline = volume_groups(root, "pctr", 1)
    seed, draws = cfg["seed"], cfg["bootstrap_draws"]
    short_logits = cfg["short_logistic"]
    for name in MODELS:
        volumes = {str(f): pooled(volume_groups(root, name, f)) for f in cfg["fractions"]}
        duration = [read_run(root, "duration", day, name) for day in ("A", "B")]
        volume = [read_run(root, "volume", day, name) for day in ("A", "B")]
        long = [res[1] for res in duration]
        fixed = [res[1] for res in volume]
        winners, variant = (long, "duration") if pooled(long) > pooled(fixed) else (fixed, "volume")
        if variant == "volume":
            n = short_logits if name == "logistic" else cfg["short_boost"]
        elif name == "logistic":
            n = cfg["max_iterations"]
        else:
            n = round(np.median([res[0]["chosen_iterations"] for res in duration]))
        fit_by_day = {
            day: {
                "short_ndcg": short[0]["ndcg"],
                "long_ndcg": extended[0]["ndcg"],
                "long_iterations": extended[0]["iterations"],
                "converged": extended[0]["converged"],
                "native_best": extended[0].get("early_stop_best"),
                "early_stop_rounds": extended[0].get("early_stop_observed_rounds"),
            }
            for day, short, extended in zip(("A", "B"), volume, duration, strict=True)
        }
        choices.append(
            {
                "model_id": name,
                "label": MODELS[name],
                "ndcg": pooled(winners),
                "folds": dict(zip(("A", "B"), [g["ndcg"].mean() for g in winners], strict=True)),
                "variant": variant,
                "iterations_for_control": n,
                "duration_ndcg": pooled(long),
                "volume_curve": volumes,
                "fit_by_day": fit_by_day,
                "late_iterations": {
                    day: late_check(res[0]) for day, res in zip(("A", "B"), duration, strict=True)
                }
                if name != "logistic"
                else {},
                "vs_pctr": paired(winners, baseline, seed, draws),
                "long_vs_short": paired(long, fixed, seed, draws),
                "100_vs_75": paired(fixed, volume_groups(root, name, 0.75), seed, draws),
                "100_vs_30": paired(fixed, volume_groups(root, name, 0.30), seed, draws),
            }
        )
    choices.sort(key=lambda r: r["ndcg"], reverse=True)
    top = choices[: cfg["shortlist_size"]]
    contrasts = []
    for a, b in itertools.combinations(top, 2):
        contrasts.append(
            {
                "first": a["model_id"],
                "second": b["model_id"],
                **paired(chosen_groups(root, a), chosen_groups(root, b), seed, draws),
            }
        )
    return {
        "ranking": choices,
        "shortlist": [r["model_id"] for r in top],
        "pctr": pooled(baseline),
        "leader_pairs": contrasts,
    }


def control_results(root, frozen, cfg):
    seed, draws = cfg["seed"], cfg["bootstrap_draws"]
    pctr = read_run(root, "control", "control", "pctr")
    models = {
        r["model_id"]: read_run(root, "control", "control", r["model_id"])
        for r in frozen["ranking"]
    }
    contrasts = []
    for a, b in itertools.combinations(frozen["shortlist"], 2):
        contrasts.append(
            {"first": a, "second": b, **paired([models[a][1]], [models[b][1]], seed, draws)}
        )
    values = []
    for name, (result, groups) in models.items():
        values.append(
            {"model_id": name, **result, "vs_pctr": paired([groups], [pctr[1]], seed, draws)}
        )
    values.sort(key=lambda r: r["ndcg"], reverse=True)
    return {"pctr": pctr[0], "results": values, "shortlist_pairs": contrasts}


def plots(root, cfg, directory, forms=("volume", "iterations")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    fractions = cfg["fractions"]
    colors = {"A": "#1d4ed8", "B": "#a34100"}
    for form in forms:
        fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), layout="constrained")
        for (name, label), ax in zip(MODELS.items(), axes.flat, strict=True):
            for day in ("A", "B"):
                color = colors[day]
                pctr = read_run(root, "volume", day, "pctr")[0]["ndcg"]
                if form == "volume":
                    points = [read_run(root, "volume", day, name, f)[0]["ndcg"] for f in fractions]
                    ax.plot(
                        [f * 100 for f in fractions], points, "o-", c=color, label=f"Fold {day}"
                    )
                    ax.set_xticks([f * 100 for f in fractions], ["30%", "50%", "75%", "100%"])
                    ax.axhline(pctr, c=color, ls=":", lw=1, alpha=0.65)
                else:
                    res = read_run(root, "duration", day, name)[0]
                    vals = res["curve"]
                    iters = [r["iteration"] for r in vals]
                    ax.plot(
                        iters, [r["outer_ndcg"] for r in vals], ".-", c=color, label=f"Fold {day}"
                    )
                    if "inner_ndcg" in vals[0]:
                        ax.plot(
                            iters, [r["inner_ndcg"] for r in vals], ls="--", c=color, alpha=0.65
                        )
                        selected = next(
                            r for r in vals if r["iteration"] == res["chosen_iterations"]
                        )
                        ax.scatter(
                            [selected["iteration"]],
                            [selected["outer_ndcg"]],
                            facecolors="white",
                            edgecolors=color,
                            zorder=6,
                        )
                    full = read_run(root, "volume", day, name)[0]
                    ax.scatter([full["iterations"]], [full["ndcg"]], marker="x", c=color, zorder=5)
                    ax.scatter(
                        [res["iterations"]], [res["ndcg"]], marker="D", s=16, c=color, zorder=5
                    )
                    ax.set_xscale("symlog", linthresh=20)
                    ax.set_xlabel("Training iterations")
            ax.set_title(label, fontsize=11, loc="left")
            ax.set_ylabel("NDCG@10")
            ax.grid(alpha=0.22)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            ax.legend(loc="best", fontsize=8)
        if form == "volume":
            detail = "Fixed iterations   |   Dotted = pCTR   |   Panel-specific y scales"
            heading = "Learning curves by training data volume"
        else:
            detail = "Solid = development fold   |   Dashed = inner   |   Open circle = selected   |   × = full 80/70   |   Diamond = full refit"
            heading = "Ranking quality by training iterations"
        fig.suptitle(heading + "\n" + detail, fontsize=15)
        fig.savefig(directory / f"screen-{form}.png", dpi=150)
        plt.close(fig)


def run_manifest(root):
    results = [json.loads(p.read_text()) for p in sorted(root.glob("*/*/*/*/result.json"))]
    return [{k: v for k, v in row.items() if k != "native_curve"} for row in results]


def late_check(run):
    """Compare the last retained round with the checkpoint chosen on inner data."""
    curve = run["curve"]
    best = next(point for point in curve if point["iteration"] == run["chosen_iterations"])
    last = curve[-1]
    return {
        "selected": best["iteration"],
        "last": last["iteration"],
        **{
            f"delta_{k}": last[k] - best[k] for k in ("fit_sample_ndcg", "inner_ndcg", "outer_ndcg")
        },
    }


def write_tables(report, frozen, control):
    models = frozen["ranking"]
    control_scores = {r["model_id"]: r for r in control["results"]}
    table = [
        "# Таблицы результатов Model Screening",
        "",
        "## Фиксированный бюджет",
        "",
        "| Модель | 30% | 50% | 75% | 100% |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in models:
        results = " | ".join(f"{row['volume_curve'][f]:.6f}" for f in ("0.3", "0.5", "0.75", "1.0"))
        table.append(f"| {row['label']} | {results} |")
    table.extend(
        [
            "",
            "## Длительность и итоговый контроль",
            "",
            "| Модель | 80/70 на A+B | Длительный на A+B | Итер. A / B | Выбранный вариант | День 4 | Итер. день 4 |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
    )
    for r in models:
        a, b = (r["fit_by_day"][day] for day in ("A", "B"))
        long_score = r["duration_ndcg"]
        day4 = control_scores[r["model_id"]]
        variant = "длительный" if r["variant"] == "duration" else "исходный"
        table.append(
            f"| {r['label']} | {r['volume_curve']['1.0']:.6f} | {long_score:.6f} | "
            f"{a['long_iterations']} / {b['long_iterations']} | {variant} | "
            f"{day4['ndcg']:.6f} | {day4['iterations']} |"
        )
    table.extend(
        [
            "",
            "## Парный bootstrap лидеров",
            "",
            "| Выборка | Первая модель | Вторая модель | Δ | 95% интервал |",
            "|---|---|---|---:|---:|",
        ]
    )
    for fold, pairs in [("A+B", frozen["leader_pairs"]), ("День 4", control["shortlist_pairs"])]:
        for r in pairs:
            table.append(
                f"| {fold} | {MODELS[r['first']]} | {MODELS[r['second']]} | "
                f"{r['delta']:+.6f} | [{r['low']:+.6f}, {r['high']:+.6f}] |"
            )
    table.extend(
        [
            "",
            "## Изменение от выбранной до последней итерации",
            "",
            "| Модель | Фолд | Выбрано → измерено | Δ train¹ | Δ внутренняя | Δ внешняя |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in models:
        for day, d in r["late_iterations"].items():
            table.append(
                f"| {r['label']} | {day} | {d['selected']} → {d['last']} | "
                f"{d['delta_fit_sample_ndcg']:+.6f} | {d['delta_inner_ndcg']:+.6f} | "
                f"{d['delta_outer_ndcg']:+.6f} |"
            )
    table.extend(
        ["", "¹ Фиксированная диагностическая подвыборка выдач, использованных при обучении."]
    )
    (report / "tables.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def publish(config, root, report):
    import mlflow

    from .tracking import setup

    manifest = run_manifest(root)
    (report / "runs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    setup(config)
    client = mlflow.MlflowClient()
    for row in manifest:
        fraction = f"{row['fraction']:.2f}"
        log = root / row["phase"] / row["fold"] / fraction / row["model_id"] / "fit.log"
        client.log_artifact(row["run_id"], str(log))
    with mlflow.start_run(run_name="screening-report") as run:
        mlflow.log_params({"features": "F0", "completed_jobs": len(manifest)})
        mlflow.log_metrics(
            {
                "max_worker_peak_bytes": max(r["peak_bytes"] for r in manifest),
                "total_fit_seconds": sum(r["fit_seconds"] for r in manifest),
            }
        )
        mlflow.log_artifacts(str(report))
        mlflow.log_artifact(str(root / "selection.json"))
        print(f"MLflow report {run.info.run_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "finish"])
    parser.add_argument("--config", type=Path, default=Path("configs/screen.yaml"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/screen-f0"))
    args = parser.parse_args()
    root = args.directory
    config = yaml.safe_load(args.config.read_text())
    cfg = config["screen"]
    chosen = root / "selection.json"
    if args.stage == "freeze":
        candidate = selection(root, cfg)
        if chosen.exists():
            if json.loads(chosen.read_text()) != candidate:
                raise ValueError("Frozen selection differs. Use a new directory.")
        else:
            chosen.write_text(json.dumps(candidate, indent=2), encoding="utf-8")
        print([(r["model_id"], round(r["ndcg"], 6)) for r in candidate["ranking"]])
    else:
        freeze = json.loads(chosen.read_text())
        result = control_results(root, freeze, cfg)
        report = Path("reports/model-screen")
        report.mkdir(exist_ok=True, parents=True)
        (report / "scores.json").write_text(
            json.dumps({"development": freeze, "control": result}, indent=2), encoding="utf-8"
        )
        plots(root, cfg, report)
        write_tables(report, freeze, result)
        publish(config, root, report)


if __name__ == "__main__":
    main()
