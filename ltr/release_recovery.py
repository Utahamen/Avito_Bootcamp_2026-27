"""Read-only admission of historical CatBoost predictions into a new control plan."""

import ast
import hashlib
from pathlib import Path

from .experiment import fingerprint
from .release import component_job
from .release_worker import read_json, verified_artifact
from .review_export import git

CAT_MODELS = {"cat_multi", "cat_reg", "cat_yeti"}
ADAPTER = "ltr/screen_models.py"
ORCHESTRATION = {
    "ltr/release.py": ("component_job", "prepared", "merged"),
    "ltr/experiment.py": ("fingerprint", "code_identity"),
    "ltr/review_export.py": ("git",),
}


def code_files(root, commit):
    names = git(
        root,
        "ls-tree",
        "-r",
        "--name-only",
        commit,
        "--",
        "ltr",
        "benchmark",
        "uv.lock",
        "pyproject.toml",
    )
    paths = [
        s
        for s in names.decode("utf-8").splitlines()
        if (s.endswith(".py") and len(Path(s).parts) == 2) or s in {"uv.lock", "pyproject.toml"}
    ]
    return {p: git(root, "show", f"{commit}:{p}") for p in paths}


def definition(source, name):
    return next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def equal_ast(first, second):
    return ast.dump(first, include_attributes=False) == ast.dump(second, include_attributes=False)


def review_code_unchanged(old, new):
    """The review guide formats Markdown and is outside model training and inference."""
    return unchanged_except_body(old, new, "guide")


def unchanged_except_body(old, new, name):
    def normalized(source):
        tree = ast.parse(source)
        function = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
        )
        function.body = [ast.Pass()]
        return tree

    return equal_ast(normalized(old), normalized(new))


def cat_adapter_unchanged(old, new):
    """Only the trailing logistic branch and sklearn imports may have changed."""
    previous, current = ast.parse(old), ast.parse(new)
    a, b = definition(old, "fit"), definition(new, "fit")
    if any(
        isinstance(n, ast.ImportFrom) and (n.module or "").startswith("sklearn.")
        for n in current.body
    ):
        return False

    def common(tree):
        return ast.Module(
            body=[
                n
                for n in tree.body
                if not (isinstance(n, ast.FunctionDef) and n.name == "fit")
                and not (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("sklearn."))
            ],
            type_ignores=[],
        )

    if not equal_ast(common(previous), common(current)):
        return False
    old_stop = next(
        (
            i
            for i, n in enumerate(a.body)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "prep" for t in n.targets)
        ),
        None,
    )
    if old_stop is None:
        return equal_ast(a, b)
    # The checked old fit returns for every CatBoost model before the logistic tail.
    new_prefix = b.body[:old_stop]
    b.body = new_prefix
    a.body = a.body[:old_stop]
    return equal_ast(a, b)


def prove_code(plan, repo=None):
    repo = Path.cwd() if repo is None else repo
    source = plan.get("git", {})
    commit = source.get("git_commit")
    if not commit or source.get("git_dirty") is not False:
        raise ValueError("Historical control must have a clean, recorded Git commit")
    old = code_files(repo, commit)
    sha = fingerprint({name: hashlib.sha256(data).hexdigest() for name, data in old.items()})
    if sha != plan["code_sha256"] or sha != source.get("code_sha256"):
        raise ValueError("Git snapshot does not reproduce the historical source hash")
    for name, before in old.items():
        current = (repo / name).read_bytes()
        if before == current:
            continue
        if name == ADAPTER and cat_adapter_unchanged(before, current):
            continue
        if name == "ltr/review_command.py" and review_code_unchanged(before, current):
            continue
        # Release imports write_json from this module. The experiment worker entry point is never called.
        if name == "ltr/experiment_worker.py" and unchanged_except_body(before, current, "execute"):
            continue
        if name in ORCHESTRATION and all(
            equal_ast(definition(before, f), definition(current, f)) for f in ORCHESTRATION[name]
        ):
            continue
        raise ValueError(f"Cannot prove historical CatBoost equivalence: {name}")
    return commit


def check_prediction(path, file):
    import polars as pl

    from .data import KEY
    from .ensemble import canonical

    truth = (
        pl.scan_parquet(file).filter(pl.col("day") == 4).select(*KEY, "target").sort(KEY).collect()
    )
    pred = canonical(pl.read_parquet(path), "historical day 4", target=True)
    if not pred.select(*KEY, "target").equals(truth):
        raise ValueError("Historical prediction candidates or labels differ from day 4")


class HistoricalControl:
    def __init__(self, source, plan, data):
        self.root = source.resolve() / "control"
        self.plan = read_json(self.root / "plan.json")
        self.data = data
        for key in ("config_sha256", "libraries", "windows", "train_hashes", "mode", "python"):
            if self.plan.get(key) != plan.get(key):
                raise ValueError(f"Historical control differs in {key}")
        self.commit = prove_code(self.plan)

    def use(self, cfg, plan, root, name):
        directory, job = component_job(cfg, self.plan, "control", name, self.root, self.data)
        _, current = component_job(cfg, plan, "control", name, root, self.data)
        if current["component"]["model"] not in CAT_MODELS:
            raise ValueError("Historical bridge only covers unchanged CatBoost models")
        a = job["fit_identity"].copy()
        b = current["fit_identity"].copy()
        a.pop("code_sha256")
        b.pop("code_sha256")
        if a != b or job["prediction_identity"] != current["prediction_identity"]:
            raise ValueError("Historical component definition differs")
        fit = verified_artifact(directory, "fit.json", "model.joblib", job["fit_identity"])
        if fit is None or fit["columns"] != job["component"]["columns"]:
            raise ValueError("Missing or incompatible historical model")
        stem = job["prediction_name"]
        expected = job["prediction_identity"] | {"model_sha256": fit["sha256"]}
        pred = verified_artifact(directory, stem + ".json", stem + ".parquet", expected)
        if pred is None:
            raise ValueError("Historical prediction is incomplete")
        check_prediction(directory / (stem + ".parquet"), self.data[0])
        return {
            "directory": directory,
            "job": job,
            "fit": fit,
            "prediction": pred,
            "provenance": {
                "mode": "verified-historical-read-only",
                "git_commit": self.commit,
                "source_code_sha256": self.plan["code_sha256"],
                "component_key": directory.name,
            },
        }
