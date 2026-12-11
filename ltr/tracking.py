"""Local experiment storage. No tracking server or model uploads required."""

import json
import platform
from pathlib import Path

import mlflow

from .runtime import digest


def setup(cfg):
    root = Path(cfg["output"]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    name = cfg["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(root / "mlruns").as_uri())
    mlflow.set_experiment(name)


def log_environment(config, files):
    mlflow.log_params(
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "lock_sha256": digest(Path("uv.lock")),
            "config_sha256": digest(config),
        }
    )
    mlflow.log_artifact(str(config))
    mlflow.log_dict({str(p): digest(p) for p in files}, "code_sha256.json")


def screen_params(name):
    """Model-specific settings of the archived screen, for comparison in MLflow."""
    if name.startswith("CatBoost"):
        return {"depth": 6, "learning_rate": 0.1, "categorical": "native"}
    if name.startswith("LightGBM"):
        extra = {}
        if name.endswith("RankXENDCG"):
            extra = {"training_labels": "0/1/2"}
        elif name.endswith("LambdaRank"):
            extra = {"label_gain": "0/1/2/3", "lambdarank_truncation_level": 13}
        return {"num_leaves": 31, "learning_rate": 0.1, **extra}
    if name.startswith("XGBoost"):
        return {
            "max_depth": 6,
            "learning_rate": 0.1,
            "ndcg_exp_gain": False,
            "lambdarank_pair_method": "topk",
            "lambdarank_num_pair_per_sample": 10,
        }
    if name.startswith("LogisticRegression"):
        return {"max_iter": 70, "C": 1, "categorical": "one-hot", "solver": "lbfgs"}
    return {}


def import_reference(cfg):
    """One idempotent import per archived JSON. Never mix imported scores with new fits."""
    setup({**cfg, "experiment": cfg["experiment"] + "-archive"})
    path = Path(cfg["reproduction"]["reference"])
    sha = digest(path)
    previous = mlflow.search_runs(
        filter_string=f"tags.reference_sha256 = '{sha}' AND attributes.status = 'FINISHED'",
        output_format="list",
    )
    if previous:
        print("Already imported", previous[0].info.run_id)
        return
    ref = json.loads(path.read_text(encoding="utf-8"))
    tags = {"source": "historical-import", "reference_sha256": sha}
    with mlflow.start_run(run_name="original-screen", tags=tags) as run:
        mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(path.with_name("run.log")))
        for result in ref["results"]:
            name = result["model"]
            with mlflow.start_run(run_name=name, nested=True, tags={"source": tags["source"]}):
                mlflow.log_params(
                    {
                        "model": name,
                        "features": "raw15",
                        "fraction": ref["settings"]["fraction"],
                        "threads": ref["settings"]["threads"],
                        "boosting_iterations": ref["settings"]["iterations"],
                        **screen_params(name),
                    }
                )
                mlflow.log_metrics({k: v for k, v in result.items() if k != "model"})
        print("Imported", run.info.run_id)
