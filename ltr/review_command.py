"""Review export orchestration and audit handoff."""

import json
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from .review_export import Export, allowed, changed_paths, git, inspect_bytes, safe_path


def snapshot(root, out, mode="full", base=None, packer=False, with_zip=False):
    root = root.resolve()
    out = out.resolve()
    if out.exists() or (with_zip and out.with_suffix(".zip").exists()):
        raise ValueError("Choose a new output directory and ZIP name")
    if mode == "delta" and not base:
        raise ValueError("Delta requires --base")
    if mode == "full" and base:
        raise ValueError("--base is for delta mode")
    commit = git(root, "rev-parse", "--verify", "HEAD", optional=True).decode().strip() or None
    if mode == "delta" and not commit:
        raise ValueError("Delta requires a Git repository with a commit")
    resolved = (
        git(root, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
        .decode()
        .strip()
        if base
        else None
    )
    export = Export(root, packer)
    branch, tags, dirty = None, [], None
    changes = []
    if commit:
        branch = (
            git(root, "symbolic-ref", "--quiet", "--short", "HEAD", optional=True).decode().strip()
            or None
        )
        tags = git(root, "tag", "--points-at", commit).decode().splitlines()
        status = git(
            root, "-c", "core.quotePath=false", "status", "--short", "--untracked-files=all"
        )
        dirty = bool(status)
        export.add("git/status.txt", status)
        changes = changed_paths(root, resolved or commit)
        export.json("git/changed-files.json", changes)
    else:
        export.add("git/status.txt", b"No available Git HEAD.\n")
        export.json("git/changed-files.json", [])
    inventory = list(export.discover())
    selected = (
        inventory
        if mode == "full"
        else [entry["path"] for entry in changes if entry["status"] != "D"]
    )
    for path in selected:
        export.source(path)
    if mode == "delta":
        included = set(selected)
        for name in inventory:
            if name not in included:
                if allowed(name, packer):
                    export.excluded[name] = "unchanged relative to delta base"
                else:
                    export.source(name)
    if commit:
        candidates = {
            p
            for item in changed_paths(root, commit)
            for p in (item["path"], item.get("previous"))
            if p
            and allowed(p, packer)
            and (
                p in export.payload
                or not (root / p).exists()
                or export.excluded.get(p) == "unchanged relative to delta base"
            )
        }
        # Show worktree/index diffs independently of the delta base; deletions can have no current file.
        export.git_patch("git/working.diff", candidates)
        export.git_patch("git/staged.diff", candidates, "--cached")
        if resolved:
            paths = {
                p
                for item in changes
                for p in (item["path"], item.get("previous"))
                if p and allowed(p, packer) and (p in export.payload or not (root / p).exists())
            }
            export.git_patch("git/base.diff", paths, resolved)
    test_path = safe_path(root, "artifacts/review-test-status.json")
    tests = None
    if test_path is not None:
        try:
            candidate = json.loads(test_path.read_text(encoding="utf-8"))
            if isinstance(candidate, dict) and set(candidate) <= {
                "tested_at",
                "pytest",
                "ruff",
                "source_sha256",
            }:
                export.json("aggregates/test-status.json", candidate)
                if "aggregates/test-status.json" in export.payload:
                    tests = candidate
        except (ValueError, OSError):
            export.excluded["artifacts/review-test-status.json"] = "invalid test status"
    uv = (
        subprocess.run(["uv", "--version"], capture_output=True, check=False) if find_uv() else None
    )
    meta = {
        "formed_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "mode": mode,
        "git_commit": commit,
        "git_branch": branch if not branch or not inspect_bytes(branch.encode()) else None,
        "git_tags": [tag for tag in tags if not inspect_bytes(tag.encode())],
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "uv": uv.stdout.decode().strip() if uv and uv.returncode == 0 else None,
        "base_commit": resolved,
        "tests": tests,
        "manifest_note": "The manifest does not hash itself.",
    }
    export.add("REVIEW.md", guide().encode())
    return export.emit(out, with_zip, meta)


def find_uv():
    from shutil import which

    return which("uv")


def guide():
    return (
        "# Both E5-base review\n\n"
        "The cleanup report is in reports/cleanup/CLEANUP.md. "
        "It records retained mathematics, artifact provenance and the regression procedure.\n\n"
        "Inspect git/working.diff and git/staged.diff for changes against HEAD. "
        "review_manifest.json records included files, exclusions and SHA-256 checksums.\n"
    )
