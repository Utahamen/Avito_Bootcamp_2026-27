"""Compact trial exports, plots and existing-run ensemble configuration."""

from collections import Counter

from .experiment import csv_file, fingerprint
from .experiment_worker import write_json
from .optuna_protocol import runner_yaml, save_yaml
from .optuna_study import baseline_trial, completed


def run_ids(folds):
    return {f: row["run_id"] for f, row in folds.items()}


def export(study, cfg, spec, identity, model, phase, folder):
    trials = [
        {
            "trial": t.number,
            "status": t.state.name,
            "value": t.value,
            "duration_seconds": t.duration.total_seconds() if t.duration else None,
            **t.user_attrs,
        }
        for t in study.get_trials(deepcopy=False)
    ]
    report = {
        "study": study.study_name,
        "protocol": study.user_attrs["protocol"],
        "plan": study.user_attrs.get("plan", []),
        "states": dict(Counter(row["status"] for row in trials)),
        "trials": trials,
    }
    rows, folds = [], []
    for trial in trials:
        rows.append(
            {
                **{
                    k: trial.get(k)
                    for k in (
                        "trial",
                        "slot",
                        "kind",
                        "status",
                        "value",
                        "mlflow_run",
                        "duration_seconds",
                        "retry_of",
                        "failure",
                    )
                },
                **trial.get("effective_parameters", {}),
                **trial.get("metrics", {}),
            }
        )
        for fold, data in trial.get("folds", {}).items():
            folds.append({"trial": trial["trial"], "fold": fold, **data})
    folder.mkdir(parents=True, exist_ok=True)
    csv_file(folder / "trials.csv", rows)
    csv_file(folder / "folds.csv", folds)
    success = sorted(completed(study), key=lambda t: (-t.value, t.number))
    unique = {}
    for trial in success:
        unique.setdefault(fingerprint(trial.user_attrs["effective_parameters"]), trial)
    best = list(unique.values())[: max(1, cfg["promotion_candidates"])]
    report["finalists"] = [
        {
            "trial": t.number,
            "kind": t.user_attrs["kind"],
            "ndcg": t.value,
            "parameters": t.user_attrs["effective_parameters"],
            "runs": run_ids(t.user_attrs["folds"]),
        }
        for t in best
    ]
    report["bootstrap"] = {}
    if success and phase != "smoke":
        for candidate in report["finalists"]:
            raw = runner_yaml(cfg, model, spec, candidate["parameters"], phase, identity["parquet"])
            save_yaml(folder / f"model-trial-{candidate['trial']}.yaml", raw)
        if phase == "confirm" and (base := baseline_trial(study)) is not None:
            from .experiment_bootstrap import paired_runs

            for trial in success:
                if trial.user_attrs["kind"] != "baseline":
                    report["bootstrap"][str(trial.number)] = paired_runs(
                        list(run_ids(trial.user_attrs["folds"]).values()),
                        list(run_ids(base.user_attrs["folds"]).values()),
                    )
    write_json(folder / "results.json", report)
    if success:
        plot(study, success, folder)
    return report


def plot(study, success, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ordered = sorted(success, key=lambda t: t.number)
    ax.plot([t.number for t in ordered], [t.value for t in ordered], marker="o")
    base = baseline_trial(study)
    if base is not None:
        ax.axhline(base.value, linestyle="--", label="Baseline")
        ax.legend()
    ax.set(xlabel="Trial number", ylabel="Weighted NDCG@10")
    fig.savefig(folder / "history.png", dpi=130)
    plt.close(fig)
    params = list(ordered[0].user_attrs["effective_parameters"])
    fig, axes = plt.subplots(2, 3, layout="constrained", figsize=(12, 6))
    for i, key in enumerate(params):
        ax = axes.flat[i]
        ax.scatter(
            [t.user_attrs["effective_parameters"][key] for t in ordered], [t.value for t in ordered]
        )
        ax.set(xlabel=key, ylabel="Weighted NDCG@10")
        if key in {"learning_rate", "l2_leaf_reg"} and all(
            t.user_attrs["effective_parameters"][key] > 0 for t in ordered
        ):
            ax.set_xscale("log")
    for ax in list(axes.flat)[len(params) :]:
        ax.set_visible(False)
    fig.savefig(folder / "parameters.png", dpi=130)
    plt.close(fig)
    sampled = [t for t in ordered if t.params]
    if len({fingerprint(t.params) for t in sampled}) < 10 or len({t.value for t in sampled}) < 2:
        return
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    try:
        values = get_param_importances(
            study, evaluator=FanovaImportanceEvaluator(seed=42), params=params
        )
    except (ValueError, RuntimeError) as error:
        write_json(folder / "importance-status.json", {"status": type(error).__name__})
        return
    write_json(folder / "importance.json", values)
    fig, ax = plt.subplots(layout="constrained")
    ax.barh(list(values), list(values.values()))
    ax.set_xlabel("Exploratory fANOVA importance")
    fig.savefig(folder / "importance.png", dpi=130)
    plt.close(fig)


def write_rrf(folder, prepared, studies):
    candidates = {}
    for model, study in studies.items():
        base = baseline_trial(study)
        finished = completed(study)
        if base is None or len(finished) != len(study.user_attrs["plan"]):
            return
        best = min(finished, key=lambda t: (-t.value, t.number))
        candidates[model] = {
            "baseline": run_ids(base.user_attrs["folds"]),
            "best": run_ids(best.user_attrs["folds"]),
        }
    for cat_choice, yeti_choice in (
        ("baseline", "baseline"),
        ("best", "best"),
        ("baseline", "best"),
        ("best", "baseline"),
    ):
        name = f"rrf-{cat_choice}-{yeti_choice}"
        save_yaml(
            folder / f"{name}.yaml",
            {
                "id": f"opt-{name}",
                "data": prepared,
                "strategy": "equal",
                "threads": 4,
                "methods": [{"name": "rrf", "parameter": 10}],
                "components": {
                    "cat-classifier": {"runs": candidates["cat_multi"][cat_choice]},
                    "yeti": {"runs": candidates["cat_yeti"][yeti_choice]},
                },
            },
        )
