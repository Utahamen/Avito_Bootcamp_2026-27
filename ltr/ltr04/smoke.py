"""Exercise all three production adapters on synthetic E5 inputs."""

from pathlib import Path

from ltr.experiment import fingerprint, run_combination
from ltr.experiment_worker import write_json
from ltr.runtime import digest

from .protocol import ROOT, job_specs, settings, verify


def smoke():
    import polars as pl

    from ltr.data import SCHEMA
    from ltr.release import locked

    folder = ROOT / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / "train.parquet"
    if not data.exists():
        rows = []
        for day in (0, 2):
            for q in range(48 if day == 0 else 12):
                for i in range(8):
                    row = dict.fromkeys(SCHEMA, 1)
                    row.update(
                        search_id=f"{day}-{q:03}",
                        item_id=f"{i:02}",
                        day=day,
                        query=f"синяя рубашка {q % 3}",
                        title=f"рубашка размер {i}",
                        category=q % 3,
                        location_id=i % 5,
                        pctr=0.05 + i / 10,
                        price=100 + i * 10,
                        item_age_days=i * 2,
                    )
                    row["target"] = [0, 0, 1, 0, 3, 1, 0, 0][i]
                    rows.append(row)
        pl.DataFrame(rows, schema=SCHEMA | {"target": pl.Int8}).write_parquet(data)
    study, release = settings()
    records = []
    with locked(ROOT / "gpu.lock"):
        for conf, rt, row in job_specs("screening", [], study, release):
            if row["fold"] != "A":
                continue
            conf["id"] = "ltr04-smoke-" + row["candidate"]
            conf["cache"] = {"directory": folder.as_posix(), "features": False}
            rt |= {"cache": folder.as_posix(), "experiment": "search-ltr-04-smoke"}
            row["parameters"]["iterations"] = 5
            row["fraction"] = 1.0
            identity = {
                "config_sha256": fingerprint(conf),
                "data_sha256": digest(data),
                "git_commit": "synthetic",
                "code_sha256": digest(Path(__file__)),
            }
            path = folder / row["candidate"]
            result = run_combination(path, row, None, identity, conf, rt, resume=True, timeout=180)
            verify(path, result, identity)
            records.append(
                {
                    k: result[k]
                    for k in (
                        "candidate",
                        "run_id",
                        "metrics",
                        "feature_columns",
                        "effective_model_parameters",
                        "prediction_sha256",
                    )
                }
            )
            print(
                row["candidate"],
                result["effective_model_parameters"].get("objective", "MultiClass"),
                result["metrics"]["fit_seconds"],
            )
        write_json(ROOT / "smoke.json", {"runs": records, "synthetic": True})


if __name__ == "__main__":
    smoke()
