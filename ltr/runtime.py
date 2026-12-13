"""Set resource limits before loading numerical libraries."""

import hashlib
import json
import os
import sys
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def configure_values(cfg):
    threads = cfg["threads"]
    limit = cfg["memory_bytes"]
    if not (1 <= threads <= 6 and 0 < limit <= 32_000_000_000):
        raise ValueError("Check CPU and RAM budgets")
    for key in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(threads)
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    if sys.platform == "win32":
        import win32api
        import win32job as job

        handle = job.CreateJobObject(None, "")
        kind = job.JobObjectExtendedLimitInformation
        info = job.QueryInformationJobObject(handle, kind)
        info["BasicLimitInformation"]["LimitFlags"] |= job.JOB_OBJECT_LIMIT_JOB_MEMORY
        info["JobMemoryLimit"] = limit
        job.SetInformationJobObject(handle, kind, info)
        job.AssignProcessToJobObject(handle, win32api.GetCurrentProcess())

        def peak():
            return job.QueryInformationJobObject(handle, kind)["PeakJobMemoryUsed"]
    else:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (limit if hard < 0 else min(limit, hard), hard))

        def peak():
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss if sys.platform == "darwin" else rss * 1024

    return cfg, peak
