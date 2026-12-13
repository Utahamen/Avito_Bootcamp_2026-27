# EXP-CLEANUP-01

Очистка выполнена в `cleanup/final` от `8db2d1317c68e1295608bb3531203255ace85481`. Основное решение — Both E5-base, тег `best-submission-05`, коммит `490ec8b7180ef732caa6720ce799f33ae2800c4f`. Stepik NDCG@10 — 0.29780974, A+B — 0.30139512161961685, Control — 0.30231932151709917.

## Структура и инвентаризация

| Показатель | До, HEAD | После, Git-индекс и рабочие исходники |
|---|---:|---:|
| Файлы | 268 | 97 |
| Python-файлы | 118 | 33 |
| Строки Python | 18 565 | 3 980 |
| Конфигурации YAML | 71 | 2 |
| Конфигурации YAML и JSON в `configs/` | 71 | 3 |
| Файлы тестов в `tests/` | 23 | 7 |
| Сумма размеров файлов, байт | 6 487 244 | 5 436 125 |

Строки Python включают тесты и пустые строки. Размеры справа нормализованы к LF, как файлы в Git. Правая колонка считает существующие отслеживаемые и новые неигнорируемые файлы на момент EXP-CLEANUP-01, до возврата упаковщика и добавления отчётов EXP-DOCS-01. Удалённые файлы, локальные данные и `artifacts/` исключены. Левая колонка считалась по чистому HEAD перед правками. Исходный инвентарь и история были проверены до удаления исходников.

Раньше точки входа были распределены между `python -m ltr`, `experiment` и пакетами отдельных исследований. Сейчас `uv run --locked ltr` и `python -m ltr` вызывают один CLI. Алгоритмы подготовки данных, признаков, обучения, метрик и конкурсного формата остались в отдельных модулях.

| Слой | Модули и зависимости |
|---|---|
| CLI, бюджеты и запись результатов | `__main__.py` вызывает `runtime.py`, `release.py`, `regression.py` и экспорт review. |
| Данные и временные границы | `data.py` валидирует схему gzip и сохраняет Parquet с SHA‑256. `release_config.py` и `splits.py` фиксируют временные разбиения и проверяют разрыв между train и validation. |
| Признаки | `feature_pipeline.py` вызывает `features.py`, `relative.py`, `personal.py`, `text_features.py`, `semantic.py` и `encoder_assets.py`. TF‑IDF, BM25 и priors строятся на train. Относительные признаки вычисляются по полной выдаче. |
| Модели и состояние | `release_worker.py` вызывает `models.py` и `catboost_device.py`. Проверяются CatBoost 1.2.8, эффективные параметры, seed, порядок колонок и целостность состояния. Состояние sklearn сохраняет прежний импорт `ltr.text_features.TextFeatures`. GPU fit и ресурсы регистрируются в локальном MLflow. |
| Ранжирование и выход | `ensemble.py` выравнивает ключи и выполняет RRF. `metrics.py` считает NDCG@10 с линейным gain. `release_submission.py` сверяет coverage, порядок sample, конечность оценок и запускает оригинальный упаковщик. |
| История и аудит | `experiment.py` оставляет только fingerprint исходников, конфигураций и состояния Git. Отчёты и журнал сохранены. `review_command.py` и `review_export.py` формируют архив разрешённых файлов и Git diff. |

Сохранены фиксированные гиперпараметры, порядок 239/158 признаков, правила обработки пропусков, вывод Classifier в виде математического ожидания target и RRF k=10 в Float64 с весами 0.5/0.5 и историческими слотами 0/2. Равные итоговые оценки по-прежнему разрешаются лексикографически по `item_id`. Файлы `relative.py`, `personal.py`, `text_features.py` и `semantic.py` совпадают с HEAD. Сохранены ревизия E5-base `d128750597153bb5987e10b1c3493a34e5a4502a`, ONNX и tokenizer SHA‑256, 96 токенов, FP32 и исходное нормирование. В checkout с CRLF байты релизного YAML совпадают с исторической рабочей копией. Git хранит нормализованные LF-байты.

Удалены экспериментальные модели и режимы, оптимизация, диагностика дрейфа, дополнительные энкодеры и альтернативные ансамбли. Их реализация доступна по тегам `research-v0.1`–`research-v0.9`, конкурсным тегам и `release-candidate-07`. Все 50 исходных файлов в `reports/` сохранены. Исследовательские тесты, обслуживавшие удалённые интерфейсы, остаются в тех же коммитах. Тесты активных признаков, метрики, временных границ, упаковки и экспорта сохранены или переведены на новый CLI.

### Зависимости

Прямые исследовательские зависимости LightGBM, Optuna, XGBoost и pymorphy3 исключены. Также ушли colorlog, dawg2-python, nvidia-nccl-cu12, pymorphy3-dicts-ru и runtime-запись setuptools. Setuptools остаётся backend сборки. `joblib` и `pyarrow` объявлены напрямую, версии 1.6.0 и 26.0.1 сохранены. Все общие пакеты в uv.lock сохранили прежние версии. Проверены CatBoost 1.2.8, scikit-learn 1.8.0, NumPy 2.3.5, Polars 1.44.2, ONNX Runtime DirectML 1.24.4 и tokenizers 0.23.3. Старый LightGBM не требуется для загрузки двух CatBoost-моделей.

## Конкурсные отправки

Исходный `experiments/submissions.csv` сохранён побайтово. Фактические номера и ID Stepik вынесены в [stepik_attempts.csv](../../experiments/stepik_attempts.csv). Попытки 5 и 6 получили одну оценку. Вероятно, это повтор Both E5-base. Побайтовое совпадение исходных отправок не подтверждено. Внутреннему тегу `submission-06` соответствует седьмая попытка Stepik. Joint RRF под тегом `release-candidate-07` обучен, технически проверен и упакован. На Stepik он не отправлялся.

## Безопасность публикации

Просмотрены 15 коммитов, доступных через локальные ссылки и reflog, 19 тегов и все локальные объекты Git, включая 417 blobs. Выполнены поиск запрещённых путей и расширений, распознавание бинарных объектов, поиск строк формата индивидуальных идентификаторов и строк прогнозов, сигнатур ключей и распространённых шаблонов секретов. Автоматический поиск таких признаков в достижимой истории совпадений не дал. Крупнейший объект — агрегированный отчёт drift, 2 840 646 байт. Среди недостижимых объектов обнаружены два PNG-графика и ZIP с агрегатами Model Screening. ZIP содержит восемь файлов, включая оба графика. Архивов с данными, весами, прогнозами, кешами и MLflow-хранилищами в проверенной истории не обнаружено. `git fsck --full` сообщил о недостижимых деревьях. Перезапись истории не проводилась.

После EXP-CLEANUP-01 организаторы разрешили публикацию оригинального README и упаковщика. Упаковщик возвращён в Git без изменения исходного содержимого. Исходный README задания сохранён отдельно. Исходные данные, локальные прогнозы, модели и кеши остаются на диске и игнорируются Git. [Оригинальный README](../../data/raw/README.md) · [Оригинальный упаковщик](../../data/raw/pack_submission.py)

## Проверки и регрессия

- `pytest` с `LTR_TEST_LOCAL_ENCODER=1` — **32 passed**. Синтетический цикл прошёл подготовку, Control, GPU fit обеих моделей, пропуск завершённого fit, загрузку состояния без train-файлов, inference, проверку CSV и проверку интерфейса упаковщика.
- Ruff — **All checks passed**. Проверка Git diff прошла.
- У эталонных CatBoost-моделей на диске подтверждены feature names, 239/158 колонок, 600/240 деревьев и SHA‑256 моделей и состояния. Эталонное состояние совпало с хешем текущей реализации E5. Эталонный код обучения `50da866a02f80d8d9d4a9c63bdd0842778c4160fcae17a25d8729ec9856e564c` сохраняется в provenance, а новый код имеет отдельный fingerprint.
- Выполнена реальная регрессия по **сохранённым компонентным прогнозам** без повторного инференса. Ключи, порядок строк, Float64-оценки, ранжирование и все 287 393 позиции TOP10 совпали. В CSV 979 632 строки и 29 368 выдач. CSV и TXT, заново созданные текущим конвейером и оригинальным упаковщиком, побайтово совпали с эталоном.
- CSV SHA‑256 `839ae2f3ef8c9a67486685b1a0a046176056f7dc0b8608f7067b54f750098a03`. TXT SHA‑256 `a2a3a602fbf317d3a99dc035105037da342553a70ebfeefdf5c3a32fefd82dac`.

В EXP-DOCS-01 проверен результат выполненной пользователем **полной регрессии на фиксированных моделях**. Режим `fixed-model-inference` подтвердил совпадение числовых скоров и ранжирования всех 979 632 строк из 29 368 выдач, включая 287 393 позиции TOP-10. Обе проверки побайтового совпадения CSV и TXT вернули `true`. Контрольные суммы в манифесте совпали с указанными выше. [Агрегированный regression.json](regression.json)

Режим `--infer` переносит проверенные модели и состояние в отдельный каталог, сохраняет происхождение и пересчитывает скоры при каждом запуске. Совместимые кеши признаков и эмбеддингов используются повторно. Регрессия на фиксированных весах проверяет пайплайн от преобразования признаков до упаковки. При новом GPU fit возможна вариативность, поэтому побайтовое совпадение при обучении с нуля не гарантируется.

### Контрольные суммы checkout

[.gitattributes](../../.gitattributes) фиксирует CRLF при checkout для трёх файлов. В Git‑объектах используется LF. При проверке исторического релиза контрольные суммы рассчитываются по рабочим файлам.

| Файл | SHA‑256 после checkout |
|---|---|
| `data/raw/pack_submission.py` | `4106f91f91212a4e599f0b9561d1de729b9747b2e4d54303f2b8e7f391c0f6c5` |
| `ltr/semantic.py` | `c98f9040915ef657cd465ba9438187174cdd10e7d9f334fb623cd58eca968c37` |
| `configs/release/features-01-both-base.yaml` | `074b81557d0b5e95635f298a92a6bdfc84882f5ba7ba8c99c8894476db39bc85` |

### PowerShell

```powershell
uv sync --locked
uv run --locked ltr assets

# Реальный повтор агрегации и упаковки по готовым прогнозам.
$reference = 'artifacts/historical-both-e5-base/final'
uv run --locked ltr regression --reference $reference --out artifacts/cleanup-replay-check
# Полный пересчёт с теми же весами, в отдельный каталог.
uv run --locked ltr regression --reference $reference --infer --out artifacts/cleanup-fixed-models

# Воспроизведение с нуля.
$out = 'artifacts/both-e5-base-fresh'
uv run --locked ltr prepare
uv run --locked ltr validate --out $out
uv run --locked ltr validate --fold control --out "${out}-control"
uv run --locked ltr fit --out $out
uv run --locked ltr infer --out $out
uv run --locked ltr submission --out $out
uv run --locked ltr verify --out $out
uv run --locked ltr pack --out $out
```

Выполняйте команды из корня проекта и укажите в `$reference` путь к своему архивному релизу. По умолчанию нужны локальные `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` в `data/raw/`. Оригинальный упаковщик уже находится в этой папке. Для регрессии его контрольная сумма должна совпасть с манифестом эталона, в том числе по окончаниям строк. Для других директорий передавайте `--raw`, `--parquet`, `--encoder-assets`, `--embedding-cache` и `--out`. Путь к оригинальному упаковщику можно задать флагом `--packer`. Для подготовки только train используйте `prepare --split train`. Валидация A/B использует дни [0] → 2 и [0,1] → 3. Control использует дни [0,1,2] → 4, финальный fit — дни 0–4. При необходимости нормальный infer можно запускать с `--reference $reference` для проверенных весов. MLflow хранится в `$out/tracking`.

```powershell
$env:LTR_TEST_LOCAL_ENCODER = '1'
uv run --locked pytest -q --basetemp=artifacts/test-cleanup-local
uv run --locked ruff check ltr tests
uv run --locked ltr review --out artifacts/chatgpt-review-cleanup
```

## Изменённые и удалённые модули

**Сохранённые без правок модули**

`ltr/__init__.py`, `ltr/catboost_device.py`, `ltr/gpu_telemetry.py`, `ltr/metrics.py`, `ltr/personal.py`, `ltr/relative.py`, `ltr/release_submission.py`, `ltr/semantic.py`, `ltr/splits.py`, `ltr/text_features.py`

**Изменённые существующие модули**

`ltr/__main__.py`, `ltr/data.py`, `ltr/encoder_assets.py`, `ltr/ensemble.py`, `ltr/experiment.py`, `ltr/feature_pipeline.py`, `ltr/features.py`, `ltr/release.py`, `ltr/release_config.py`, `ltr/release_worker.py`, `ltr/review_command.py`, `ltr/review_export.py`, `ltr/runtime.py`, `ltr/tracking.py`

**Новые модули**

`ltr/models.py`, `ltr/regression.py`.

**Удалённые исследовательские модули**

- `ltr/` — `audit.py`, `contact_search.py`, `drift.py`, `drift_adversarial.py`, `drift_ranking.py`, `drift_stats.py`, `ensemble_cli.py`, `ensemble_diversity.py`, `ensemble_io.py`, `ensemble_search.py`, `experiment_bootstrap.py`, `experiment_config.py`, `experiment_worker.py`, `gpu_cli.py`, `history_features.py`, `lexical_extra.py`, `logistic_preprocess.py`, `optuna_cli.py`, `optuna_protocol.py`, `optuna_report.py`, `optuna_study.py`, `pointwise.py`, `release_recovery.py`, `reproduce.py`, `robust.py`, `robust_features.py`, `screen.py`, `screen_models.py`, `screen_report.py`, `screen_suite.py`
- `ltr/ens03/` — `__init__.py`, `__main__.py`, `sources.py`
- `ltr/features_study/` — `__init__.py`, `analysis.py`, `benchmark.py`, `encoder_report.py`, `export.py`, `freeze.py`, `history_audit.py`, `release.py`, `run.py`
- `ltr/ltr02/` — `__init__.py`, `__main__.py`, `export.py`, `objectives.py`, `protocol.py`, `report.py`
- `ltr/ltr03/` — `__init__.py`, `__main__.py`, `export.py`, `final.py`, `losses.py`, `models.py`, `neural.py`, `protocol.py`, `report.py`, `smoke.py`, `worker.py`
- `ltr/ltr04/` — `__init__.py`, `__main__.py`, `export.py`, `final.py`, `fusion.py`, `protocol.py`, `report.py`, `smoke.py`

**Исторические конфигурации и тесты**

Сняты 73 файла конфигураций и 16 исследовательских тестовых файлов. Они доступны из `8db2d13` и прежних тегов. Оригинальный упаковщик был снят с отслеживания на этапе очистки и возвращён в EXP-DOCS-01.
