"""Local, allowlisted source and aggregate export for independent review."""

import csv
import hashlib
import io
import json
import math
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

SOURCES = {
    "ltr": {".py"},
    "tests": {".py"},
    "configs": {".yaml", ".yml", ".md"},
    "benchmark": {".py", ".md", ".txt"},
}
ROOT_FILES = {"pyproject.toml", "uv.lock", ".python-version", ".gitignore"}
PRIVATE_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "mlruns",
    "mlartifacts",
}
PRIVATE_FIELDS = {"search_id", "item_id", "user_id", "query", "phone", "email"}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
    re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{18,}|AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{12,})\b"
    ),
    re.compile(
        r'(?im)\b(?:[a-z0-9]+[_-])*(?:password|passwd|secret|api[_-]?key|access[_-]?token|bearer[_-]?token)\b["\x27]?\s*(?:=|:)\s*["\x27]?(?!<|\$|\{|None\b|null\b|True\b|False\b)[A-Za-z0-9_!@#$%&*+./=-]{5,}'
    ),
    re.compile(r"(?i)\b(?:https?|postgres(?:ql)?|mysql)://[^\s/@:]+:[^\s/@]+@"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{20,}"),
]
ID_PATTERN = re.compile(r"(?<![0-9a-f])[0-9a-f]{23}(?![0-9a-f])", re.IGNORECASE)


def git(root, *args, optional=False):
    p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if p.returncode:
        if optional:
            return b""
        raise ValueError(f"Git {args[0]} failed: {p.stderr.decode('utf-8', 'replace').strip()}")
    return p.stdout


def allowed(path, packer=False):
    parts = PurePosixPath(path).parts
    file = parts[-1]
    ext = PurePosixPath(path).suffix.lower()
    if any(p in PRIVATE_DIRS for p in parts) or any(
        p.lower().startswith((".env", "credentials", "secrets", "id_rsa", "id_ed25519"))
        for p in parts
    ):
        return False
    if len(parts) == 1:
        return file in ROOT_FILES or ext == ".md"
    if path in {"configs/ltr-03/torch/pyproject.toml", "configs/ltr-03/torch/uv.lock"}:
        return True
    if parts[0] in SOURCES:
        return ext in SOURCES[parts[0]] and (ext != ".txt" or path == "benchmark/requirements.txt")
    if parts[0] == "reports" and len(parts) == 3 and parts[1] == "ltr-04":
        return ext == ".md" or file in {
            "prior.json",
            "screening.json",
            "promotion.json",
            "confirm.json",
            "ensemble.json",
            "control.json",
            "selection.json",
            "control-plan.json",
            "smoke.json",
            "statuses.json",
        }
    if parts[0] == "reports" and len(parts) == 3 and parts[1] == "ltr-03":
        return ext == ".md" or file in {
            "prior.json",
            "screening.json",
            "promotion.json",
            "confirm.json",
            "control.json",
            "selection.json",
            "control-plan.json",
            "smoke.json",
            "statuses.json",
        }
    if parts[0] == "reports" and len(parts) == 3 and parts[1] == "ltr-02":
        return ext == ".md" or file in {
            "baseline-screening.json",
            "baseline-promotion.json",
            "baseline-confirm.json",
            "seed.json",
            "screening.json",
            "promotion.json",
            "confirm.json",
            "control.json",
            "selection.json",
            "control-plan.json",
            "statuses.json",
        }
    if parts[0] == "reports":
        return ext == ".md" or path in {
            "reports/features-01/history-diagnostics.json",
            "reports/features-01/encoders.json",
            "reports/features-01/screening.json",
            "reports/features-01/promotion.json",
            "reports/features-01/confirm.json",
            "reports/features-01/control.json",
            "reports/features-01/control-plan.json",
            "reports/features-01/smoke.json",
            "reports/drift-01/smoke-summary.json",
            "reports/drift-01/ranking-restored.json",
            "reports/robust-01/columns.json",
            "reports/robust-01/smoke-summary.json",
            "reports/opt-01/smoke-summary.json",
            "reports/gpu-01/smoke-summary.json",
            "reports/gpu-01/benchmark-summary.json",
            "reports/release-02/control-recovered.json",
            "reports/release-02/logistic-memory.json",
            "reports/release-02/recovery-verification.json",
        }
    return path in {
        "experiments/JOURNAL.md",
        "experiments/journal.json",
        "experiments/submissions.csv",
        "data/raw/README.md",
    } or (packer and path == "data/raw/pack_submission.py")


def safe_path(root, relative):
    file = root / relative
    try:
        # Reject junctions and links even when their current destination is inside the project.
        if any(
            (root / parent).is_symlink() or (root / parent).is_junction()
            for parent in (Path(relative), *Path(relative).parents)
        ):
            return None
        if not file.resolve().is_relative_to(root) or not file.is_file():
            return None
    except OSError:
        return None
    return file


def safe_directory(root, relative):
    directory = root / relative
    return (
        directory.is_dir()
        and directory.resolve().is_relative_to(root)
        and not any(
            (root / part).is_symlink() or (root / part).is_junction()
            for part in (Path(relative), *Path(relative).parents)
        )
    )


def private_json(value):
    if isinstance(value, dict):
        return any(
            k.casefold() in PRIVATE_FIELDS
            or (k.casefold() == "title" and not {"id", "hypothesis"}.issubset(value))
            or (k.casefold() == "predictions" and not isinstance(v, bool))
            or private_json(v)
            for k, v in value.items()
        )
    if isinstance(value, list):
        return any(private_json(v) for v in value)
    return False


def inspect_bytes(data, *, kind="source"):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeError:
        return "non-UTF-8 or binary content"
    if "\0" in text:
        return "binary content"
    if any(p.search(text) for p in SECRET_PATTERNS):
        return "potential credential"
    if ID_PATTERN.search(text):
        return "possible individual candidate identifier"
    if kind in {"patch", "aggregate"} and re.search(
        r'(?im)^[-+]?\s*["\x27]?(?:search_id|item_id|query)["\x27]?\s*:\s*["\x27][^"\x27]+', text
    ):
        return "possible individual row content"
    if kind == "json":
        try:
            if private_json(json.loads(text)):
                return "individual fields in JSON"
        except (ValueError, RecursionError):
            return "invalid or excessively nested JSON"
    if kind == "csv":
        rows = list(csv.reader(io.StringIO(text)))
        if not rows or rows[0] != [
            "number",
            "git_tag",
            "git_commit",
            "config",
            "local_ndcg_at_10",
            "organizer_metric",
            "submission_sha256",
            "comment",
        ]:
            return "unexpected submissions schema"
        if len(rows) > 8 or any(
            len(row) != 8 or not re.fullmatch(r"[1-7]", row[0]) for row in rows[1:]
        ):
            return "unexpected submission records"
        if any(
            re.search(r"(?i)\b(?:search_id|item_id|query|title)\s*[:=]", r[-1]) for r in rows[1:]
        ):
            return "possible individual fields in submissions"
    return None


def changed_paths(root, base):
    raw = git(root, "diff", "--name-status", "-z", "--find-renames", base, "--").decode(
        "utf-8", "replace"
    )
    chunks = iter(raw.rstrip("\0").split("\0")) if raw else iter(())
    changes = []
    for status in chunks:
        path = next(chunks)
        if status[0] in "RC":
            changes.append({"status": status, "previous": path, "path": next(chunks)})
        else:
            changes.append({"status": status, "path": path})
    existing = {c["path"] for c in changes}
    raw = git(root, "ls-files", "--others", "--exclude-standard", "-z")
    changes.extend(
        {"status": "?", "path": p}
        for p in raw.decode("utf-8", "replace").split("\0")
        if p and p not in existing
    )
    return changes


class Export:
    def __init__(self, root, packer=False):
        self.root = root.resolve()
        self.packer = packer
        self.payload = {}
        self.excluded = {}

    def add(self, path, data, kind="source"):
        issue = inspect_bytes(path.encode()) or inspect_bytes(data, kind=kind)
        if issue:
            self.excluded[path] = issue
        else:
            self.payload[path] = data

    def json(self, path, value):
        self.add(
            path,
            (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
            "json",
        )

    def source(self, name):
        if not allowed(name, self.packer):
            reason = "outside source allowlist"
            if name == "data/raw/pack_submission.py":
                reason = "competition redistribution permission not confirmed"
            self.excluded[name] = reason
            return
        file = safe_path(self.root, name)
        if file is None:
            self.excluded[name] = "missing, not a regular file, symbolic link or junction"
            return
        if file.stat().st_size > 8_000_000:
            self.excluded[name] = "text file exceeds size limit"
            return
        kind = {".json": "json", ".csv": "csv"}.get(file.suffix, "source")
        self.add(name, file.read_bytes(), kind)

    def discover(self):
        for parent in sorted(self.root.iterdir()):
            rel = parent.name
            if parent.is_symlink() or parent.is_junction():
                self.excluded[rel] = "symbolic link or junction"
            elif parent.is_file():
                yield rel
            elif rel in {*SOURCES, "data", "reports", "experiments"}:
                yield from self.walk(parent)
            else:
                self.excluded[rel + "/"] = "directory excluded by policy; contents not traversed"

    def walk(self, directory):
        for file in sorted(directory.iterdir()):
            name = file.relative_to(self.root).as_posix()
            if file.is_symlink() or file.is_junction():
                self.excluded[name] = "symbolic link or junction"
            elif file.is_dir():
                if file.name in PRIVATE_DIRS or (name.startswith("data/") and name != "data/raw"):
                    self.excluded[name + "/"] = (
                        "generated/cache directory excluded; contents not traversed"
                    )
                else:
                    yield from self.walk(file)
            elif file.is_file():
                yield name

    def git_patch(self, path, paths, *args):
        # Restrict diffs to reviewed paths and suppress binary patches and external drivers.
        if not paths:
            self.add(path, b"")
            return
        # Git path-restricted diffs can omit one side of a rename. The change list
        # retains the original Git rename information.
        parts = []
        for src in sorted(paths):
            patch = git(
                self.root,
                "--literal-pathspecs",
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                *args,
                "--",
                src,
            )
            issue = inspect_bytes(patch, kind="patch")
            if b"Binary files " in patch:
                issue = "binary content in Git diff"
            if issue:
                self.excluded[f"{path}#{src}"] = issue
            else:
                parts.append(patch)
        self.payload[path] = b"".join(parts)

    def aggregate(self):
        from .experiment import ARCHIVE, archive_rows, ranking

        release_smoke = safe_path(self.root, "artifacts/release-smoke-summary.json")
        if release_smoke is not None:
            self.add("aggregates/release-smoke.json", release_smoke.read_bytes(), "json")
        saved = safe_path(self.root, "artifacts/release-saved-equivalence.json")
        if saved is not None:
            self.add("aggregates/release-saved-equivalence.json", saved.read_bytes(), "json")
        rows = archive_rows() if safe_path(self.root, ARCHIVE.as_posix()) else []
        if safe_directory(self.root, "artifacts/experiments"):
            for experiment in sorted((self.root / "artifacts/experiments").iterdir()):
                if not safe_directory(self.root, experiment.relative_to(self.root)):
                    continue
                for run in sorted(experiment.iterdir()):
                    path = (run / "result.json").relative_to(self.root).as_posix()
                    source = safe_path(self.root, path)
                    if source is None:
                        continue
                    try:
                        rows.append(json.loads(source.read_text(encoding="utf-8")))
                    except (ValueError, OSError):
                        self.excluded[path] = "unreadable result"
        safe = []
        for r in rows:
            if r.get("fold") not in {"A", "B"}:
                continue
            metrics = {
                k: v
                for k, v in r.get("metrics", {}).items()
                if isinstance(v, (int, float)) and math.isfinite(v)
            }
            item = {
                k: r[k]
                for k in (
                    "experiment",
                    "model",
                    "fold",
                    "fraction",
                    "variant",
                    "status",
                    "run_id",
                    "features",
                    "parameters",
                    "params",
                    "objective",
                    "identity",
                    "baseline",
                )
                if k in r
            }
            item["metrics"] = metrics
            # Failed runs are summarized by status; free-form errors can contain raw rows.
            issue = inspect_bytes(json.dumps(item, ensure_ascii=False).encode(), kind="json")
            if issue:
                self.excluded[f"aggregate/run/{r.get('run_id', 'unknown')}"] = issue
            else:
                safe.append(item)
        self.json("aggregates/experiment-runner.json", {"ranking": ranking(safe), "runs": safe})
        root = self.root / "artifacts/ensembles"
        if not safe_directory(self.root, "artifacts/ensembles"):
            return
        for directory in sorted(root.iterdir()):
            if directory.is_symlink() or directory.is_junction():
                self.excluded[directory.relative_to(self.root).as_posix()] = (
                    "symbolic link or junction"
                )
                continue
            paths = [directory / "result.json"] if directory.is_dir() else [directory]
            for file in paths:
                name = file.relative_to(self.root).as_posix()
                source = safe_path(self.root, name)
                if file.suffix != ".json" or source is None:
                    continue
                if source.stat().st_size > 8_000_000:
                    self.excluded[name] = "aggregate exceeds size limit"
                    continue
                data = source.read_bytes()
                issue = inspect_bytes(name.encode()) or inspect_bytes(data, kind="json")
                if not issue:
                    obj = json.loads(data)
                    if not isinstance(obj, dict) or not (
                        {"config", "components", "choices", "timing"}.issubset(obj)
                        or {"order", "weights", "method", "components"}.issubset(obj)
                    ):
                        issue = "unexpected ensemble aggregate schema"
                if issue:
                    self.excluded[name] = issue
                else:
                    self.payload[name] = data

    def emit(self, out, with_zip, meta):
        index = [
            {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in sorted(self.payload.items())
        ]
        meta.update(
            files=index,
            excluded=[
                {
                    "path": key if not inspect_bytes(key.encode()) else "<redacted path>",
                    "reason": value,
                }
                for key, value in sorted(self.excluded.items())
            ],
        )
        manifest = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode()
        out.mkdir(parents=True, exist_ok=False)
        files = self.payload | {"review_manifest.json": manifest}
        for name, data in sorted(files.items()):
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if with_zip:
            archive = out.with_suffix(".zip")
            with zipfile.ZipFile(
                archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9
            ) as z:
                for name, data in sorted(files.items()):
                    z.writestr(name, data)
            return archive
        return out
