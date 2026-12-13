"""Local experiment storage. No tracking server or model uploads required."""

from pathlib import Path

import mlflow


def setup(cfg):
    root = Path(cfg["output"]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    name = cfg["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(root / "mlruns").as_uri())
    mlflow.set_experiment(name)
