"""Canonical fingerprints for feature caches and release plans."""

import hashlib
import json
import subprocess
from pathlib import Path
from shutil import which

from .runtime import digest


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def code_identity():
    files = sorted(
        {
            *Path("ltr").rglob("*.py"),
            *Path("configs").rglob("*.yaml"),
            Path("uv.lock"),
            Path("pyproject.toml"),
        }
    )

    def git(*args):
        process = (
            subprocess.run(["git", *args], capture_output=True, check=False)
            if git_available
            else None
        )
        return process.stdout if process and process.returncode == 0 else None

    git_available = which("git") is not None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    changes = git("diff", "--binary", "HEAD")
    return {
        "git_commit": commit.decode().strip() if commit else None,
        "git_dirty": bool(status) if status is not None else None,
        "git_state_sha256": hashlib.sha256((status or b"") + (changes or b"")).hexdigest(),
        "code_sha256": fingerprint({p.as_posix(): digest(p) for p in files}),
    }
