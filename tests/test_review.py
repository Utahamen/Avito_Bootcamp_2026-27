import hashlib
import json
import subprocess
import zipfile
from pathlib import PurePosixPath

import pytest

from ltr.review_command import snapshot
from ltr.review_export import Export, inspect_bytes


def write(root, path, text):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return file


def git(root, *args):
    return (
        subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.STDOUT)
        .decode()
        .strip()
    )


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "config", "user.name", "Review fixture")
    return root


def manifest(out):
    return json.loads((out / "review_manifest.json").read_text(encoding="utf-8"))


def test_full_zip_explicit_sources_and_hashes(repo, tmp_path):
    allowed = {
        "ltr/run.py": "print(1)",
        "tests/test_run.py": "assert True",
        "configs/x.yaml": "folds: [A]",
        "benchmark/README.md": "# Benchmark",
        "benchmark/requirements.txt": "pytest",
        "README.md": "# Review fixture",
        "FEATURES.md": "# Features",
        "uv.lock": "version = 1",
        ".python-version": "3.13",
        ".gitignore": "artifacts/",
        "pyproject.toml": "[project]",
        "experiments/JOURNAL.md": "# Journal",
        "experiments/journal.json": "[]",
        "experiments/submissions.csv": "number,git_tag,git_commit,config,local_ndcg_at_10,organizer_metric,submission_sha256,comment\n1,,,,,,,\n",
    }
    for path, s in allowed.items():
        write(repo, path, s)
    for path in [
        "data/raw/train.csv.gz",
        "data/raw/test.csv.gz",
        "data/raw/sample_submission.csv",
        "artifacts/mlflow.db",
        "data/derived/test.parquet",
        "reports/old.zip",
        "benchmark/run.log",
        "benchmark/results.json",
        ".venv/cache.py",
    ]:
        write(repo, path, "sensitive fixture")
    write(repo, "data/raw/pack_submission.py", "print(2)")
    secret = "gh" + "p_" + "abc123" * 6
    write(repo, "configs/unsafe.yaml", f'credential: "{secret}"')
    write(repo, "experiments/unrelated.json", '{"search_id":"individual"}')
    git(repo, "add", "README.md")
    git(repo, "commit", "-qm", "Base")
    out = tmp_path / "review"
    archive = snapshot(repo, out, with_zip=True, aggregates=False)
    m = manifest(out)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert set(allowed) <= set(names)
        assert not any(n.endswith((".zip", ".gz", ".parquet", ".db", ".log")) for n in names)
        assert all(
            not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts for n in names
        )
        for f in m["files"]:
            content = z.read(f["path"])
            assert len(content) == f["size"]
            assert hashlib.sha256(content).hexdigest() == f["sha256"]
            assert secret.encode() not in content
    assert "configs/unsafe.yaml" in {r["path"] for r in m["excluded"]}
    assert "data/raw/pack_submission.py" not in names
    with pytest.raises(ValueError):
        snapshot(repo, out, with_zip=True, aggregates=False)


def test_delta_tracked_renamed_deleted_and_worktree(repo, tmp_path):
    for path, s in {
        "ltr/old.py": "RENAMED = True\n",
        "ltr/obsolete.py": "VALUE = 1\n",
        "README.md": "# Original\n",
        "docs.md": "# Untouched\n",
        "ltr/private.py": "VALUE = 2\n",
    }.items():
        write(repo, path, s)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Base")
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "mv", "ltr/old.py", "ltr/new_name.py")
    git(repo, "rm", "ltr/obsolete.py")
    write(repo, "README.md", "# Changed\n")
    write(repo, "ltr/untracked.py", "EXTRA = 1\n")
    credential = "opaque" + "value" + "8675309"
    write(repo, "ltr/private.py", "SERVICE_" + "PASSWORD = " + repr(credential))
    git(repo, "add", "ltr/private.py")
    out = tmp_path / "delta"
    snapshot(repo, out, "delta", base, aggregates=False)
    m = manifest(out)
    assert m["base_commit"] == base and m["git_dirty"]
    changes = json.loads((out / "git/changed-files.json").read_text(encoding="utf-8"))
    assert any(
        r["status"].startswith("R")
        and r["previous"] == "ltr/old.py"
        and r["path"] == "ltr/new_name.py"
        for r in changes
    )
    assert {"status": "D", "path": "ltr/obsolete.py"} in changes
    assert {"status": "?", "path": "ltr/untracked.py"} in changes
    assert (out / "ltr/new_name.py").is_file() and (out / "ltr/untracked.py").is_file()
    assert not (out / "docs.md").exists()
    assert "+# Changed" in (out / "git/working.diff").read_text(encoding="utf-8")
    assert "-VALUE = 1" in (out / "git/staged.diff").read_text(encoding="utf-8")
    assert all(credential not in p.read_text(encoding="utf-8") for p in (out / "git").iterdir())


def test_individual_fields_and_approved_packer(repo):
    pack = write(repo, "data/raw/pack_submission.py", "pass")
    export = Export(repo, packer=True)
    export.source(pack.relative_to(repo).as_posix())
    assert len(export.payload) == 1
    assert inspect_bytes(b'{"rows":[{"query":"raw query","title":"listing"}]}', kind="json")
    assert inspect_bytes(b'{"rows":[{"item_id":"a"}]}', kind="json")
    assert (
        inspect_bytes(
            b'{"save":{"predictions":true},"id":"a","hypothesis":"test","title":"experiment"}',
            kind="json",
        )
        is None
    )


def test_external_link_not_followed(repo, tmp_path):
    outside = write(tmp_path, "outside.py", "DO_NOT_COPY = True")
    link = repo / "external.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("This Windows account cannot create symlinks")
    export = Export(repo)
    assert "external.py" not in list(export.discover())
    assert export.excluded["external.py"] == "symbolic link or junction"
