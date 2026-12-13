"""Review export orchestration and audit handoff."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .review_export import Export, allowed, changed_paths, git, inspect_bytes, safe_path


def register(commands):
    review = commands.add_parser(
        "review", help="Export a source and aggregate snapshot for independent review"
    )
    review.add_argument("--out", type=Path, required=True)
    review.add_argument("--zip", action="store_true")
    review.add_argument("--mode", choices=("full", "delta"), default="full")
    review.add_argument("--base", help="Git revision for delta")
    review.add_argument(
        "--include-packer",
        action="store_true",
        help="Include the competition packer if its redistribution is permitted",
    )


def snapshot(root, out, mode="full", base=None, packer=False, with_zip=False, *, aggregates=True):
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
    if aggregates:
        export.aggregate()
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
    export.add("REVIEW.md", guide(export, meta, changes).encode())
    return export.emit(out, with_zip, meta)


def find_uv():
    from shutil import which

    return which("uv")


def guide(export, meta, changes):
    agg = json.loads(export.payload.get("aggregates/experiment-runner.json", b"{}"))
    ranking = [r for r in agg.get("ranking", []) if r.get("folds") == "A+B"]
    best = {}
    for r in ranking:
        best.setdefault(r["model"], r)
    lines = [
        "# Независимая проверка LTR",
        "",
        (
            "Проверьте схемы, формулы, границы данных и воспроизводимость по исходникам. "
            "Снимок содержит код и агрегаты. Индивидуальные данные и прогнозы исключены."
        ),
        "",
        "## Архитектура",
        "",
        (
            "CLI и управление экспериментами — ltr/experiment.py и ltr/experiment_config.py. "
            "Подготовка данных и ограничение памяти — ltr/data.py и ltr/runtime.py. "
            "Модели обучаются через ltr/experiment_worker.py, ltr/screen.py и ltr/screen_models.py. "
            "Фиксация опытов — локальный MLflow и experiments/journal.json."
        ),
        "",
        "## Математические участки для проверки",
        "",
        "| Участок | Исходники | Вопрос |",
        "|---|---|---|",
        "| NDCG@10 | ltr/metrics.py, ltr/screen.py | Линейный gain, отсечение и лексикографическое равенство. Исключаются ли выдачи без действия? |",
        "| Фолды и target | ltr/splits.py, ltr/experiment_config.py, ltr/screen.py | Выполняется ли 24-часовой разрыв и сохраняются ли целые выдачи? |",
        "| IDCG Weight и IDCG Target | ltr/pointwise.py | Корректны ли нулевой IDCG, знаменатель и применение меток только при обучении? |",
        "| F1/F7 и персонализация F2/F3 | ltr/relative.py, ltr/personal.py, ltr/feature_pipeline.py | Правила пропусков, априорные средние, относительные ранги и ключи кэша |",
        "| TF-IDF и BM25 | ltr/text_features.py, ltr/feature_pipeline.py | Изолированы ли IDF и корпус от validation и правильно ли рассчитываются сходства? |",
        "| Бинарные стратегии и коррекция весов | ltr/pointwise.py, ltr/screen_models.py | Семантика действий, условные вероятности, калибровка и коррекция наклона |",
        "| Negative Sampling | ltr/pointwise.py | Детерминизм, обратный вес отбора, полный состав выдачи при вычислении признаков |",
        "| Ансамбли и веса | ltr/ensemble.py, ltr/ensemble_io.py, ltr/ensemble_search.py, ltr/ensemble_cli.py | Совпадение ключей и меток, ранги, бюджет и перенос A → B |",
        "| Разнообразие и bootstrap | ltr/ensemble_diversity.py, ltr/experiment_bootstrap.py, ltr/screen_report.py | Неопределённые корреляции, парность и эффект отбора |",
        "| Контроль и выпуск | ltr/release.py, ltr/release_worker.py, ltr/release_submission.py | Изолированы ли окна обучения, целы ли поисковые выдачи при inference, проверяются ли покрытие и хеши? |",
        "| Временной сдвиг | DRIFT.md, ltr/drift_stats.py, ltr/drift_adversarial.py, ltr/drift_ranking.py | Изолированы ли словарь и holdout, согласованы ли веса выдач, перенос весов ансамблей и разложение NDCG по сегментам? |",
        "| Устойчивость pCTR | ROBUST.md, ltr/robust.py, ltr/robust_features.py, ltr/release_recovery.py | Полностью ли исключены производные pCTR, совпадают ли подвыборки и проверено ли происхождение контрольных прогнозов? |",
        "| Optuna | OPTUNA.md, ltr/optuna_study.py, ltr/optuna_protocol.py, ltr/experiment_worker.py | Взвешена ли целевая метрика по числу выдач, изолирован ли день 4 и переиспользуются ли только совместимые фолды? |",
        "| CatBoost GPU | GPU.md, ltr/gpu_cli.py, ltr/catboost_device.py, ltr/gpu_telemetry.py | Проверяются ли устройство, параметры, когорты CPU/GPU и границы измерения VRAM? |",
        "",
        "## Фактические результаты A+B",
        "",
        "| Модель | Эксперимент | NDCG@10 |",
        "|---|---|---:|",
    ]
    lines.extend(
        f"| {r['model']} | {r['experiment']} | {r['ndcg']:.6f} |" for r in list(best.values())[:20]
    )
    lines.extend(
        [
            "",
            (
                "Сводка и параметры запусков находятся в aggregates/experiment-runner.json. "
                "Агрегаты и спецификации ансамблей находятся в artifacts/ensembles/ при наличии."
            ),
            (
                "Оптимизация на A+B исследовательская. Базовые модели ранее отбирались по этим же фолдам. "
                "Без исходных данных повторное обучение и проверка происхождения исходного pCTR недоступны."
            ),
            "",
            "## Последние изменения и гипотезы",
            "",
            (
                "Списки staged, unstaged и неотслеживаемых изменений находятся в git/. "
                f"Зафиксировано записей об изменениях — {len(changes)}. "
                "ENS-01–ENS-06 и прежние гипотезы хранятся в experiments/journal.json. "
                "Связь с исходниками приведена в таблице выше."
            ),
            "",
            "## Тестирование",
            "",
        ]
    )
    if meta["tests"]:
        for name in ("pytest", "ruff"):
            status = meta["tests"].get(name)
            if status:
                lines.append(f"- {name} — {status}")
        lines.extend(["", "Подробности проверки в aggregates/test-status.json."])
    else:
        lines.append("Сохранённые результаты последнего тестирования отсутствуют.")
    lines.extend(
        [
            "",
            "## Границы снимка",
            "",
            (
                "В delta приложены текущие версии изменённых файлов. Базовая версия требуется для полного чтения проекта. "
                "Двоичные файлы, старые ZIP, логи и подозрительные файлы исключены. "
                "В git/ могут отсутствовать фрагменты diff, если они не прошли проверку. "
                "Причины и контрольные суммы записаны в review_manifest.json."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(args):
    print(snapshot(Path.cwd(), args.out, args.mode, args.base, args.include_packer, args.zip))
