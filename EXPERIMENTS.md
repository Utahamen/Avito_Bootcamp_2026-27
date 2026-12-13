# Локальные эксперименты по ранжированию

Протокол Optuna, команды screening и возобновления описаны в [OPTUNA.md](OPTUNA.md).

## Экспорт для независимой проверки

```powershell
uv run --locked experiment review --out artifacts/chatgpt-review-01 --zip
uv run --locked experiment review --mode delta --base f4bb4c7 --out artifacts/chatgpt-review-delta --zip
```

Full включает исходники, документацию и проверенные агрегаты. Delta включает изменённые исходники и список изменений, в том числе удалений, переименований и неотслеживаемых файлов. Агрегаты и манифест формируются в обоих режимах. Каталог и ZIP должны иметь свободные имена. Внутри архива `REVIEW.md` содержит вопросы для проверки, а `review_manifest.json` — контрольные суммы и исключения. Git diff включает только разрешённые пути и проверенные фрагменты. Каталоги с данными, окружением и кэшами перечисляются целиком без обхода содержимого.

Флаг `--include-packer` добавляет `data/raw/pack_submission.py` после подтверждения права на распространение. Проверка секретов эвристическая. Перед передачей архива проверьте список файлов и исключений.

Ансамбли на сохранённых прогнозах описаны в [ENSEMBLES.md](ENSEMBLES.md).

Режимы IDCG, бинарные стратегии, веса и пересчёт контакта описаны в [IF-EXPERIMENTS.md](IF-EXPERIMENTS.md).

## F2, F3 и память

```powershell
uv run experiment run --config configs/experiments/fe-f2.yaml
uv run experiment run --config configs/experiments/fe-f3.yaml
uv run experiment run --config configs/experiments/fe-f2-f3.yaml
```

Для финалистов отредактируйте `features` в `fe-f2-f3-finalists.yaml`. Для абляции вместо F2 или F3 перечислите отдельные подгруппы из `experiment list`.

Параметр `resources: {memory_limit_gb: 24}` задаёт лимит в десятичных ГБ. Конфигурации без `resources` сохраняют лимит 12 ГБ. Windows ограничивает выделенную память процесса обучения и дочерних процессов через Job Object. При достижении границы система может отказать в следующем выделении. Пик относится к выделенной памяти задания, а не к RSS. Число потоков по-прежнему задаётся верхнеуровневым `threads`. Запуски последовательны.

```powershell
uv run experiment bootstrap --first ID_NEW_A ID_NEW_B --second ID_BASE_A ID_BASE_B
```

Команда читает сохранённые оценки официальной NDCG по выдачам с действиями. На каждой стороне нужно указать один завершённый запуск на фолд. Состав выдач сверяется перед 3000 парными повторами с seed 42. Результат — разница первой и второй сторон и 95%-й интервал для каждого фолда и A+B.

Поддерживаются F0, F1, F5 и F7. Определения, формулы и правила изоляции корпуса приведены в [FEATURES.md](FEATURES.md).

## Готовые конфигурации признаков

```powershell
uv run experiment run --config configs/experiments/fe-f1.yaml
uv run experiment run --config configs/experiments/fe-f5.yaml
uv run experiment run --config configs/experiments/fe-f1-f5.yaml
uv run experiment run --config configs/experiments/fe-f1-f5-f7.yaml
```

Для проверки списка обучений добавьте `--dry-run`, для повторного запуска незавершённых комбинаций — `--resume`. В каждом из четырёх YAML шесть комбинаций. В `configs/experiments/fe-cat-rankers.yaml` можно менять `features` для YetiRank и CatBoostClassifier. Для текстового эксперимента укажите `features: [F5]`. F7 требует F5.

Опциональные поля `nlp` задают `word_limit`, `char_limit` и `batch_size`. `cache.features: false` отключает чтение и запись кэша новых признаков. В стандартной конфигурации он сохраняется в `data/processed/features/`. На диске остаются отдельные Parquet для разных наборов групп и поднаборов train.

В `compare` выводятся группы, вариант и версия. Для точного выбора baseline укажите `baseline: {experiment: my-f0, model: lgb_reg, version: '<12 символов из compare>'}`. Для одного фолда можно указать `baseline: {run_id: '<MLflow run ID>'}`, для двух — `baseline: {run_ids: {A: '<ID A>', B: '<ID B>'}}`. Источник baseline — завершённые запуски через Experiment Runner на той же версии данных. `pctr` остаётся значением по умолчанию.

Параметры-списки задаются в общей секции `params`. В `by_fold` поддерживаются скалярные настройки для параметров вне общей матрицы. Например, можно сравнивать две глубины на обоих фолдах и одновременно фиксировать разное число деревьев. Новые комментарии журнала добавляются к истории.

Выполняйте команды в PowerShell из корня LTR. Для обучения нужны исходные архивы и подготовленный Parquet. Если кэш уже проверен, повторная конвертация не требуется.

```powershell
uv sync --locked
uv run --locked experiment --help
uv run --locked experiment list
uv run --locked python -m ltr prepare
```

## Одна модель или серия

```powershell
uv run --locked experiment run --config configs/experiments/smoke.yaml --dry-run
uv run --locked experiment run --config configs/experiments/smoke.yaml
uv run --locked experiment run --config configs/experiments/f0-finalists.yaml --dry-run
uv run --locked experiment run --config configs/experiments/f0-finalists.yaml
```

Для своего опыта скопируйте YAML и задайте новый ID. В `models` оставьте одну модель или добавьте несколько. В `params` указывайте скаляр или список значений каждого параметра. Списки параметров и `fractions` образуют декартово произведение для каждого фолда. `by_fold` заменяет параметры для конкретного фолда. Используйте сопоставимые наборы вариантов на A и B. Списки в одном поле сопоставляются по позиции в развёрнутой матрице. Правила YAML и список поддерживаемых параметров выводит `experiment list`.

```yaml
id: my-yeti
title: Проверка глубины YetiRank
hypothesis: Глубина меняет качество на обоих временных фолдах.
models:
  cat_yeti:
    params: {iterations: 80, depth: [5, 6]}
features: [F0]
folds: [A, B]
fractions: [0.30, 0.50]
seed: 42
threads: 4
early_stopping: {enabled: false, patience: 50, inner_fraction: 0.10}
save: {predictions: true, weights: false}
cache: {directory: data/processed, verify: true}
baseline: pctr
```

При включённом Early Stopping число итераций задаёт потолок. Выбор бюджета идёт на части train, затем модель переобучается на всём выбранном train. Для Logistic Regression задайте `max_iter`. Сходимость отражается в `converged` и предупреждениях. Можно задать ID своего baseline, у которого на каждый сравниваемый фолд приходится ровно один завершённый запуск на тех же исходных данных. При сравнении разных версий одного ID результаты показаны раздельно.

## Состояние, журнал и отчёт

```powershell
uv run --locked experiment status
uv run --locked experiment compare --id f0-finalists
uv run --locked experiment best
uv run --locked experiment run --config configs/experiments/f0-finalists.yaml --resume
uv run --locked experiment journal --id f0-finalists --comment 'Сопоставил оценки A и B.' --decision pending
uv run --locked experiment report --out artifacts/chatgpt-f0 --zip
uv run --locked mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --host 127.0.0.1 --port 5000
```

Параметр `--id` фильтрует статус, сравнение и экспорт. `--no-archive` скрывает архивный скрининг. Следите за числом фолдов в выводе. Объединённый NDCG взвешен по числу выдач с действием. Экспорт создаёт компактную сводку, таблицы, конфигурации, графики и журнал. Выберите новый путь для каждого отчёта. Избегайте секретов в заголовках, комментариях и гипотезах, поскольку это экспортируемые поля.

Предсказания, веса и полные логи хранятся локально под `artifacts/experiments/<id>/<hash>/`. MLflow UI открывается по адресу [127.0.0.1:5000](http://127.0.0.1:5000). Успешные комбинации пропускаются. После Ctrl+C команда с `--resume` запускает незавершённую комбинацию с первой итерации. Изменения конфигурации, данных или кода создают новую идентичность. Для этого же результата сохраняйте исходный YAML и версию проекта. В рабочей папке без Git происхождение фиксируется хешем исходников, а поля коммита и состояния остаются пустыми.

## Регистрация отправок

После фактической отправки заполните одну из семи строк в `experiments/submissions.csv`. Зафиксируйте Git tag и commit исходников, путь к конфигурации, локальную и внешнюю метрики, SHA-256 отправленного файла и комментарий. Хеш можно получить в PowerShell командой ниже.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'artifacts/submission-top10.txt'
git rev-parse HEAD
```

Для воспроизведения лучшей зарегистрированной попытки сохраните её тег и конфигурацию вместе с хешами данных. На этапе F0 таблица пустая, и CLI готовит модели и оценки локальной валидации.
