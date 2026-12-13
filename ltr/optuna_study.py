"""Resumable single-worker Optuna orchestration."""

from subprocess import TimeoutExpired
from time import monotonic

import optuna
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from .experiment import fingerprint
from .experiment_config import FOLDS
from .optuna_protocol import FRACTIONS, SMOKE, FoldFailed, aggregate, baseline, fit_folds, suggest

PARENT = {"promotion": "screening", "confirm": "promotion"}


def study_name(cfg, model, phase):
    return f"{cfg['name']}:{model}:{phase}"


def descriptor(identity, cfg, model, phase, spec):
    protocol = {
        "model": model,
        "phase": phase,
        "definition": fingerprint(spec),
        "seed": cfg["seed"],
        "threads": cfg["threads"],
        "memory_limit_gb": cfg["memory_limit_gb"],
        "startup_trials": cfg["startup_trials"],
        "device": cfg.get("device", {"task_type": "CPU"}),
        "folds": FOLDS,
        "fraction": FRACTIONS[phase],
        "sampler": "TPE/seed-plus-slot",
        "smoke_caps": SMOKE if phase == "smoke" else None,
        "finalist_cap": cfg.get(f"{phase}_candidates"),
    }
    return identity | protocol | {"study_config_sha256": fingerprint(protocol)}


def open_study(storage, name, expected, *, create):
    study = (
        optuna.create_study(
            storage=storage,
            study_name=name,
            direction="maximize",
            pruner=optuna.pruners.NopPruner(),
            load_if_exists=True,
        )
        if create
        else optuna.load_study(storage=storage, study_name=name)
    )
    actual = study.user_attrs.get("protocol")
    if actual is None and create and not study.trials:
        study.set_user_attr("protocol", expected)
    elif actual != expected:
        raise ValueError(f"Incompatible study {name}. Choose a new config name or workspace.")
    return study


def completed(study):
    return study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))


def baseline_trial(study):
    return next((t for t in completed(study) if t.user_attrs.get("kind") == "baseline"), None)


def winners(study, limit):
    rows = sorted(completed(study), key=lambda t: (-t.value, t.number))
    seen = {fingerprint(baseline(study.user_attrs["protocol"]["model"]))}
    chosen = []
    for trial in rows:
        params = trial.user_attrs["effective_parameters"]
        key = fingerprint(params)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(
            {
                "kind": "candidate",
                "parameters": params,
                "source_study": study.study_name,
                "source_trial": trial.number,
                "source_ndcg": trial.value,
            }
        )
    return chosen[:limit]


def fixed_plan(study, parent, model, phase, cfg):
    saved = study.user_attrs.get("plan")
    if saved is not None:
        return saved
    base = {"kind": "baseline", "parameters": baseline(model)}
    if parent is None:
        plan = [base]
    else:
        if baseline_trial(parent) is None:
            raise ValueError(f"Finish the baseline in {parent.study_name} first")
        key = "promotion_candidates" if phase == "promotion" else "confirm_candidates"
        choices = winners(parent, cfg[key])
        if len(choices) < (2 if phase == "confirm" else 1):
            raise ValueError(
                f"Insufficient completed distinct configurations in {parent.study_name}"
            )
        plan = [base, *choices]
    study.set_user_attr("plan", plan)
    return plan


def latest_trials(study):
    return {t.user_attrs.get("slot", t.number): t for t in study.get_trials(deepcopy=False)}


def recover(study):
    latest = latest_trials(study)
    for slot, trial in sorted(latest.items()):
        if trial.state == TrialState.RUNNING:
            study.tell(trial.number, state=TrialState.FAIL)
        if trial.state not in {TrialState.RUNNING, TrialState.FAIL}:
            continue
        attrs = trial.user_attrs
        request = attrs.get("request", {})
        params = attrs.get("effective_parameters", {})
        retry = {"slot": slot, "retry_of": trial.number, "request": request}
        if params and not trial.params:
            retry["request"] = request | {"parameters": params}
        study.enqueue_trial(dict(trial.params), user_attrs=retry)


def run_trials(
    study, plan, limit, cfg, specs, identity, phase, model, folder, deadline, resume, log_trial
):
    if study.trials and not resume:
        raise ValueError(f"Use --resume for {study.study_name}")
    if any(slot >= limit for slot in latest_trials(study)):
        raise ValueError("The requested trial cap is smaller than the existing study")
    if resume:
        recover(study)

    while monotonic() < deadline:
        latest = latest_trials(study)
        waiting = [t for t in latest.values() if t.state == TrialState.WAITING]
        if waiting:
            number = min(waiting, key=lambda t: t.number).user_attrs["slot"]
        elif len(latest) < limit:
            number = next(i for i in range(limit) if i not in latest)
            if number < len(plan):
                study.enqueue_trial({}, user_attrs={"slot": number, "request": plan[number]})
        else:
            break

        def evaluate(trial, number=number):
            slot = trial.user_attrs.get("slot", number)
            request = trial.user_attrs.get("request", {})
            kind = request.get("kind", "candidate")
            trial.set_user_attr("slot", slot)
            trial.set_user_attr("kind", kind)
            folds, values = {}, None
            error, status = None, "FAILED"

            def on_fold(name, row):
                folds[name] = row
                trial.set_user_attr("folds", folds)

            try:
                params = request.get("parameters") or suggest(trial, model)
                trial.set_user_attr("effective_parameters", params)
                folds = fit_folds(
                    cfg, specs, identity, model, params, phase, folder, deadline, on_fold
                )
                values = aggregate(folds)
                first = baseline_trial(study)
                if kind != "baseline":
                    if first is None:
                        raise FoldFailed("Baseline must complete before candidate trials")
                    for fold, row in folds.items():
                        base = first.user_attrs["folds"][fold]
                        if any(row[key] != base[key] for key in ("cohort_sha256", "train_sha256")):
                            raise ValueError(
                                f"Baseline and candidate cohorts differ on fold {fold}"
                            )
                    values["delta_baseline"] = values["ndcg"] - first.value
                    for fold, row in folds.items():
                        row["delta_baseline"] = (
                            row["ndcg"] - first.user_attrs["folds"][fold]["ndcg"]
                        )
                else:
                    values["delta_baseline"] = 0.0
                trial.set_user_attr("folds", folds)
                trial.set_user_attr("metrics", values)
                status = "FINISHED"
                return values["ndcg"]
            except BaseException as exc:
                status = (
                    "KILLED" if isinstance(exc, (TimeoutExpired, KeyboardInterrupt)) else "FAILED"
                )
                error = f"{type(exc).__name__}: {exc}"
                trial.set_user_attr("failure", error)
                raise
            finally:
                log_trial(trial, status, error, values, folds)

        # The seed is a function of the planned slot, so a restart retains the sampling sequence.
        study.sampler = TPESampler(
            seed=(cfg["seed"] + number) % (2**32), n_startup_trials=cfg["startup_trials"]
        )
        study.optimize(evaluate, n_trials=1, n_jobs=1, catch=(FoldFailed, TimeoutExpired))
        if baseline_trial(study) is None:
            break
