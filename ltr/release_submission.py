"""Validate exact candidate coverage and invoke the original competition packer."""

import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import polars as pl

from .ensemble import KEY, canonical
from .runtime import digest

COLUMNS = [*KEY, "score"]


def read_keys(path):
    frame = pl.read_csv(path, columns=KEY, schema_overrides=dict.fromkeys(KEY, pl.String))
    return valid_keys(frame, path)


def valid_keys(frame, label):
    if not frame.height or any(frame.schema.get(c) != pl.String for c in KEY):
        raise ValueError(f"{label}: expected nonempty string keys")
    if frame.select(
        pl.any_horizontal(*(pl.col(k).is_null() | (pl.col(k) == "") for k in KEY)).any()
    ).item():
        raise ValueError(f"{label}: missing key")
    if frame.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError(f"{label}: duplicate keys")
    return frame


def validate_submission(frame, sample, test, *, ordered):
    if frame.columns != COLUMNS:
        raise ValueError("Submission must contain exactly search_id,item_id,score in that order")
    scores = canonical(frame, "submission", target=False)
    if not scores.select(KEY).equals(sample.sort(KEY)) or not scores.select(KEY).equals(
        test.sort(KEY)
    ):
        raise ValueError("Submission, sample and test candidate pairs must match exactly")
    if ordered and not frame.select(KEY).equals(sample):
        raise ValueError("Submission row order differs from sample_submission.csv")
    return scores


def make_submission(scores, sample, test, path):
    source = validate_submission(scores, sample, test, ordered=False)
    aligned = sample.join(source, on=KEY, how="left", validate="1:1", maintain_order="left")
    validate_submission(aligned, sample, test, ordered=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        # Keep Float64 decimal round-tripping, which matters for official ties.
        aligned.write_csv(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest(path)


def read_submission(path):
    # Polars may rename duplicate CSV headers; comparing the complete schema rejects those too.
    return pl.read_csv(
        path, schema_overrides={**dict.fromkeys(KEY, pl.String), "score": pl.Float64}
    )


def pack_submission(script, submission, raw_test, output):
    if not Path(script).is_file():
        raise ValueError(f"Original organizer packer missing: {script}")
    temp = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        run = subprocess.run(
            [
                sys.executable,
                str(script),
                str(submission),
                "--candidates",
                str(raw_test),
                "--output",
                str(temp),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if run.returncode or not temp.is_file() or temp.stat().st_size == 0:
            raise ValueError(
                f"Organizer packer failed (exit {run.returncode}): {run.stderr.strip()}"
            )
        if temp.read_bytes().splitlines()[0] != b"BOOTCAMP-TOP10-1":
            raise ValueError("Organizer packer returned an unexpected header")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return digest(output)
