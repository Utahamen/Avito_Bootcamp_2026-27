# Ранжирование объявлений в поиске · Avito Bootcamp 2026–27

Проект решает задачу Learning to Rank для поисковой выдачи Avito. На входе — готовый набор показанных объявлений и признаки, доступные на момент показа. Модель переупорядочивает объявления внутри каждой выдачи по ожидаемой полезности, учитывая открытия карточек и контакты.

## Лучший результат

**Both E5-base** получил **0.29780974 по NDCG@10 на Stepik**. Локально ансамбль получил **0.30139512161961685 на A+B** и **0.30231932151709917 на Control**. Для обеих оценок использованы полные обучающие части соответствующих фолдов. Исторический тег — [`best-submission-05`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/best-submission-05), коммит — [`490ec8b7180ef732caa6720ce799f33ae2800c4f`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/490ec8b7180ef732caa6720ce799f33ae2800c4f). [Действующая конфигурация](configs/release/features-01-both-base.yaml)

## Данные и метрика

| Часть | Дни | Показы | Выдачи |
|---|---|---:|---:|
| Train | 0–4 | 3 241 272 | 95 040 |
| Test | 8–12 | 979 632 | 29 368 |

Строка соответствует одному показу и определяется парой `search_id, item_id`. `target` — действие в течение 24 часов после показа. Метка 0 означает отсутствие действия, 1 — открытие без контакта, 3 — контакт. В train 1 568 контактов. Входные признаки включают запрос, заголовок, категорию, локацию, стоимость, возраст объявления, исходный скор открытия карточки `pctr` и агрегаты истории просмотров. [Оригинальное описание задачи от организаторов](data/raw/README.md) · [Аудит датасета и базового сравнения](reports/README.md)

Для каждой выдачи суммируются линейные вклады `target / log₂(i + 1)` на позициях с 1-й по 10-ю. Сумма делится на DCG@10 идеального порядка. Выдачи с положительным IDCG усредняются с одинаковым весом. Равный итоговый скор разрешается по возрастанию строкового `item_id`. [Реализация NDCG@10](ltr/metrics.py)

## Архитектура

```mermaid
flowchart LR
    A["Конкурсные CSV.gz"] --> B["Polars → Parquet"]
    B --> F["FeaturePipeline: признаки и кеши"]
    S["Фиксированный E5-base ONNX"] --> F
    F --> C["CatBoostClassifier"]
    F --> Y["CatBoost YetiRank"]
    C --> R["RRF внутри выдачи"]
    Y --> R
    R --> V["Валидация: NDCG@10"]
    R --> T["Финальный inference: CSV → проверка → TOP-10 TXT"]
```

[Подготовка данных](ltr/data.py) преобразует CSV.gz в Parquet и сохраняет контрольные суммы. [Конвейер признаков](ltr/feature_pipeline.py) использует обученное на train состояние и кеширует совместимые результаты. [Релизный конвейер](ltr/release.py) строит план и проверяет происхождение файлов. [Воркеры](ltr/release_worker.py) обучают модели и вычисляют скоры. [Обёртка упаковки](ltr/release_submission.py) проверяет покрытие кандидатов, порядок строк и значения скоров, затем вызывает [оригинальный упаковщик организаторов](data/raw/pack_submission.py).

## Инженерия признаков

| Блок | Признаки | Реализация |
|---|---|---|
| F0 | pCTR, цена, возраст, категория, локация и агрегаты просмотров | [Базовые признаки](ltr/features.py) |
| F1 | Размер и состав выдачи, ранги, процентили, отклонения и нормировки цены, pCTR и возраста | [Относительные признаки](ltr/relative.py) |
| F5 | BM25, словный и символьный TF‑IDF, совпадения токенов, чисел и строк | [Текстовая релевантность](ltr/text_features.py) |
| F7 | Ранги и статистики лексической релевантности внутри выдачи, взаимодействия с pCTR | [Относительные текстовые признаки](ltr/relative.py) |
| F2, F3 | Логарифмы, логит pCTR, пропуски и взаимодействия. Доли просмотров, затухание по давности и соответствие персональной цене | [Персонализация и преобразования](ltr/personal.py) |
| F6_BASE | Косинус запроса и заголовка, ранг и нормировка в выдаче, взаимодействия с pCTR и лексическими скорами | [Семантические признаки](ltr/semantic.py) |

Multilingual E5-base кодирует запрос с префиксом `query:`, заголовок — с `passage:`. Зафиксированы ревизия, файлы ONNX и токенизатора, предел 96 токенов и FP32. Векторы получаются из замаскированного пула токенов с L2-нормировкой и кешируются по содержимому. [Спецификация энкодера](configs/features-01/encoders.yaml)

## Модели и ансамблирование

| Компонент | Признаки | Деревья в финальном fit | Выходной скор |
|---|---|---:|---|
| CatBoostClassifier с `MultiClass` | F0 + F1 + F5 + F7 + F2 + F3 + F6_BASE, 239 колонок | 600 | Математическое ожидание метки: `P(target=1) + 3 × P(target=3)` |
| CatBoostRanker с `YetiRank` | F0 + F1 + F5 + F7 + F6_BASE, 158 колонок | 240 | Скор ранкера, обученного по группам `search_id` с метками 0, 1 и 3 |

Классификатор обучается на отдельных показах. На фолде A он использует 300 деревьев, в финальном fit — 600. YetiRank использует порядок внутри выдачи. Reciprocal Rank Fusion объединяет их скоры по формуле `0.5 / (10 + rank_classifier) + 0.5 / (10 + rank_yeti)`. Ранги считаются от единицы по убыванию компонентного скора, при равенстве берётся средний ранг. [Адаптеры моделей](ltr/models.py) · [Слияние рангов](ltr/ensemble.py)

## Валидация и предотвращение утечек

| Режим | Дни обучения | Дни оценки или инференса |
|---|---|---|
| A | 0 | 2 |
| B | 0–1 | 3 |
| Control | 0–2 | 4 |
| Финальная модель | 0–4 | 8–12, test |

Между train и размеченной валидацией пропускается один полный день, так как время показа известно с точностью до дня, а действие может произойти в течение следующих 24 часов. A+B — среднее по объединённым выдачам с действием. Screen, promotion и confirm использовали разные доли train, где применимо. Доли отбирались по целым выдачам с фиксированным seed, валидационные дни сохранялись целиком. **Control использовался при выборе моделей и не является полностью независимым holdout.** [Проверка временных окон](ltr/splits.py) · [Конфигурация разбиений](ltr/release_config.py)

Словари и статистики TF‑IDF и BM25, а также сглаживающие priors персонализации вычисляются на train соответствующего фолда. Ранги и агрегаты внутри выдачи используют её доступные признаки. Метка, день и идентификаторы исключены из матриц моделей. Ключи нужны для группировки, соединения и воспроизводимого разрешения равных скоров. В действующем пайплайне test используется для финального инференса.

## Этапы исследований

| Этап | Результат и решение |
|---|---|
| Базовые модели | Девять моделей сравнили на F0. В 72 запусках A/B проверили 30–100% train. При фиксированном бюджете лидировал YetiRank. [Журнал screening](experiments/JOURNAL.md#screen-volume) · [`research-v0.1`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.1) |
| Инженерия признаков | Относительные, лексические и персональные признаки расширили наборы финалистов. Эффект F2 и F3 зависел от модели. [Сравнение финалистов](experiments/JOURNAL.md#fe-f2-f3-finalists) |
| Сдвиг распределений | Дни 0 и 4 хорошо различались в adversarial validation. Относительные ранги и z-score pCTR оказались стабильнее абсолютных статистик. [Отчёт drift](reports/drift-01/full-results.json) · [`research-v0.4`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.4) |
| Optuna и GPU | Параметры CatBoost подбирались на временных A/B. Отдельный 30%-ный CPU/GPU-бенчмарк подтвердил ускорение обучения. Различия бэкендов учтены в протоколе. [Бенчмарк](reports/gpu-01/benchmark-summary.json) · [`research-v0.5`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.5) |
| Дополнительный NLP и E5 | F4 и отдельный NLP_EXTRA снизили точечные оценки на screening. Семантика E5-base вошла в обе модели лучшего релиза после confirm. [Отчёт по F4 и E5](reports/features-01/RESULTS.md) · [`research-v0.6`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.6) |
| Seed-ансамбль и функции потерь | Seed Ensemble улучшил локальные A+B и Control на 100% train, на Stepik получил 0.29733271. QuerySoftMax и PairLogit отклонены на 30%-ном A/B screening при проверенных настройках. [Итог EXP-LTR-02](experiments/JOURNAL.md#exp-ltr-02) · [`research-v0.7`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.7) |
| pCTR Residual и нейроранжирование | Residual и Neural LambdaRank улучшали отдельные ансамбли на A+B. На Control замороженные кандидаты уступили Both E5-base. RankNet и ListNet отложены после screening. [EXP-LTR-03](reports/ltr-03/RESULTS.md) · [`research-v0.8`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.8) |
| Альтернативное слияние и абляции | Медиана, percentile rank и Joint RRF улучшали отдельные оценки A+B на 100% train. Проверенные варианты уступили Both E5-base на Control. XENDCG и исключение локации не прошли screening. [EXP-LTR-04](reports/ltr-04/RESULTS.md) · [`research-v0.9`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/research-v0.9) |

Полные протоколы и отрицательные результаты собраны в [исследовательском журнале](experiments/JOURNAL.md) и [агрегированных отчётах](reports/).

## Конкурсные отправки

Данные об отправках сверены по [журналу Stepik](experiments/stepik_attempts.csv) и [реестру внутренних релизов](experiments/submissions.csv). Ссылки на исторические файлы закреплены за полными хешами коммитов. Соответствующие коммиты и теги должны быть опубликованы в GitHub, чтобы ссылки открывались.

| Попытка Stepik | ID | NDCG@10 | Внутренний релиз | Коммит | Историческая конфигурация | Исследование |
|---:|---:|---:|---|---|---|---|
| 1 | 1858498260 | 0.29488862 | [`submission-01`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/submission-01) | [`59416b5`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/59416b5b3d140ed59f82172097b802e0febd6173) | [CatBoostClassifier](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/59416b5b3d140ed59f82172097b802e0febd6173/configs/release/release-01.yaml#L1714) | [RELEASE-02](reports/release-02/README.md) |
| 2 | 1858992331 | 0.29659693 | [`submission-02`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/submission-02) | [`59416b5`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/59416b5b3d140ed59f82172097b802e0febd6173) | [Pairs RRF](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/59416b5b3d140ed59f82172097b802e0febd6173/configs/release/release-01.yaml#L1695) | [RELEASE-02](reports/release-02/README.md) |
| 3 | 1858998331 | 0.29622760 | [`submission-03`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/submission-03) | [`59416b5`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/59416b5b3d140ed59f82172097b802e0febd6173) | [Extended RRF](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/59416b5b3d140ed59f82172097b802e0febd6173/configs/release/release-01.yaml#L1642) | [RELEASE-02](reports/release-02/README.md) |
| 4 | 1859115916 | 0.29746015 | [`submission-04`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/submission-04) | [`cc6d447`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/cc6d44793c722b808a02a864fe645f2a1ff72728) | [GPU Best-Best](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/cc6d44793c722b808a02a864fe645f2a1ff72728/configs/release/ens-03-gpu-best-best.yaml#L425) | [EXP-ENS-03](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/cc6d44793c722b808a02a864fe645f2a1ff72728/experiments/JOURNAL.md#exp-ens-03) |
| **5** | **1859330725** | **0.29780974** | [`submission-05`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/submission-05) | [`490ec8b`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/490ec8b7180ef732caa6720ce799f33ae2800c4f) | [Both E5-base](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/490ec8b7180ef732caa6720ce799f33ae2800c4f/configs/release/features-01-both-base.yaml#L447) | [EXP-F4-F6-NLP](experiments/JOURNAL.md#exp-f4-f6-nlp) |
| 6 | 1859330959 | 0.29780974 | Вероятный дубль | — | — | Побайтовое совпадение не подтверждено |
| 7 | 1859425915 | 0.29733271 | [`submission-06`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/submission-06) | [`47c6c9a`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/47c6c9a1d03fb1584d12a15e0ff585ece3af62de) | [Seed Ensemble](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/47c6c9a1d03fb1584d12a15e0ff585ece3af62de/configs/release/ltr-02-classifier-seeds.yaml#L967) | [EXP-LTR-02](experiments/JOURNAL.md#exp-ltr-02) |

> Предположительно, из-за проблем с сетевым соединением одна из отправок была зарегистрирована дважды, что привело к преждевременному исчерпанию лимита попыток.
>
> Дополнительно был разработан, обучен и технически проверен ансамбль Joint RRF. Его исходный код, конфигурация и результаты локальной валидации доступны в истории репозитория.
>
> Дополнительное решение представлено в рамках проведённой исследовательской работы и не претендует на изменение конкурсной оценки. Лучший официальный результат NDCG@10 — **0.29780974**.

## Joint RRF

Joint RRF объединяет CatBoostClassifier, YetiRank, pCTR Residual и Neural LambdaRank с весами **40/40/10/10** и `k=10`. Локальные результаты при 100% train — **0.302328817532 на A+B** и **0.301940321707 на Control**. Ансамбль обучен, технически проверен и упакован. На Stepik он не отправлялся.

[Коммит `8db2d1317c68e1295608bb3531203255ace85481`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/commit/8db2d1317c68e1295608bb3531203255ace85481) · [`release-candidate-07`](https://github.com/Utahamen/Avito_Bootcamp_2026-27/tree/release-candidate-07) · [Конфигурация Joint RRF](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/8db2d1317c68e1295608bb3531203255ace85481/configs/release/ltr-04-joint.yaml#L718) · [Код финальной стадии](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/8db2d1317c68e1295608bb3531203255ace85481/ltr/ltr04/final.py) · [Результаты EXP-LTR-03](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/8db2d1317c68e1295608bb3531203255ace85481/reports/ltr-03/RESULTS.md) · [Результаты EXP-LTR-04](https://github.com/Utahamen/Avito_Bootcamp_2026-27/blob/8db2d1317c68e1295608bb3531203255ace85481/reports/ltr-04/RESULTS.md)

## Структура репозитория

| Путь | Содержимое |
|---|---|
| [`ltr/`](ltr/) | CLI, подготовка данных, признаки, обучение, вывод и аудит релиза |
| [`configs/`](configs/) | Зафиксированная конфигурация Both E5-base, параметры энкодера и хеши эталона |
| [`tests/`](tests/) | Тесты признаков, метрики, временных окон, релиза, упаковки и экспорта |
| [`experiments/`](experiments/) | Журнал исследований и реестры отправок |
| [`reports/`](reports/) | Агрегированные результаты, методика и проверки |
| [`data/raw/`](data/raw/) | Оригинальный README задания и упаковщик, предоставленные организаторами и опубликованные с их разрешения |

Исторические команды, модели и конфигурации доступны в исследовательских тегах. В результате очистки число Python-файлов сократилось со 118 до 33, строк — с 18 565 до 3 980. Эти цифры относятся к снимку EXP-CLEANUP-01 до возвращения оригинального упаковщика. [Инвентаризация очистки](reports/cleanup/CLEANUP.md)

## Установка и воспроизведение

Проверенная среда — Windows, PowerShell, Python 3.13.9, uv 0.9.17, CatBoost 1.2.8 и ONNX Runtime DirectML 1.24.4. Для обучения CatBoost нужен NVIDIA GPU с поддержкой CUDA, для E5 — DirectML на устройстве 0. Проверено на GeForce RTX 3060 с 12 ГБ VRAM и 32 ГБ системной RAM. Конфигурация использует 4 потока, лимит 24 ГБ RAM и `gpu_ram_part=0.70`. При расчёте места на диске учитывайте Parquet, кеш эмбеддингов и результаты запусков. [Зависимости и параметры среды](pyproject.toml)

Выполняйте команды из корня проекта. Поместите полученные от организаторов `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` в `data/raw/`. Альтернативный путь задаётся через `--raw` на каждой использующей его команде. Данные конкурса не подлежат публикации.

```powershell
uv sync --locked
uv run --locked ltr assets
uv run --locked ltr prepare --split train
uv run --locked ltr validate --out artifacts/validate-ab
uv run --locked ltr validate --fold control --out artifacts/validate-control
```

`assets` скачивает только зафиксированные ONNX и токенизатор E5-base и проверяет SHA-256. По умолчанию файлы сохраняются в `artifacts/encoder-assets/`, эмбеддинги — в `artifacts/embedding-cache/`, подготовленные данные — в `data/processed/`. Пути можно переопределить флагами `--encoder-assets`, `--embedding-cache` и `--parquet`. Результаты валидации записываются в `validation.json` выбранного каталога. Объединённый фолд называется `A+B`, его ключ NDCG в MLflow — `A_B_ndcg`. MLflow запускается локально автоматически, SQLite и артефакты лежат в `<out>/tracking/mlflow.db` и `<out>/tracking/mlruns/`. [Настройка MLflow](ltr/tracking.py)

```powershell
$out = 'artifacts/both-e5-base-fresh'
uv run --locked ltr fit --out $out
uv run --locked ltr prepare --split test
uv run --locked ltr infer --out $out
uv run --locked ltr submission --out $out
uv run --locked ltr verify --out $out
uv run --locked ltr pack --out $out

uv run --locked pytest -q
uv run --locked ruff check .
```

`submission.csv` и `submission-top10.txt` появятся в `<out>/final/submissions/features-01/`. Для отдельной копии упаковщика передайте `pack --packer <путь>`. Повторный запуск в том же каталоге использует совместимые результаты после проверки происхождения. Для тестов с локальными артефактами E5 и GPU задайте `$env:LTR_TEST_LOCAL_ENCODER = '1'` перед pytest. [Отчёт о проверках](reports/cleanup/CLEANUP.md#проверки-и-регрессия)

## Проверка воспроизводимости

На сохранённых весах и состоянии признаков заново рассчитаны **979 632** строки прогнозов по **29 368** выдачам. Итоговые числовые скоры, ранжирование, **287 393** позиции TOP-10 и байты CSV и TXT совпали с историческим релизом. [Агрегированный отчёт регрессии](reports/cleanup/regression.json) · [Код регрессии](ltr/regression.py)

```powershell
$reference = 'artifacts/historical-both-e5-base/final'
$out = "artifacts/fixed-models-audit-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
uv run --locked ltr regression --reference $reference --infer --out $out
```

Укажите путь к локальному эталонному релизу в `$reference` и предварительно подготовьте оба Parquet, получив те же исходные данные. Для этой проверки нужны архивные веса, состояние, прогнозы, манифесты и упаковщик с зафиксированной контрольной суммой. Каждый запуск с `--infer` заново вызывает обе модели и может использовать совместимые кеши признаков и эмбеддингов. Для первой проверки после обновления кода используйте новый каталог, так как планы содержат хеш исходников. Обучение с нуля проверяется отдельно, поскольку GPU fit CatBoost может быть недетерминированным.

[.gitattributes](.gitattributes) фиксирует CRLF в рабочем дереве для упаковщика, `ltr/semantic.py` и релизного YAML. В Git эти текстовые объекты нормализованы к LF. Контрольные суммы релиза относятся к байтам после checkout, поэтому хеш вывода `git show` отличается. [Эталонные SHA‑256](reports/cleanup/CLEANUP.md#контрольные-суммы-checkout)

Используйте доверенные модели, сохранённое состояние, кеши, манифесты, каталог `--out`, эталон `--reference` и исполняемые упаковщики. Joblib может исполнять код при загрузке, а `pack` запускает выбранный Python-скрипт. Сумма из соседнего непроверенного манифеста обнаруживает несогласованность файлов, но сама по себе не подтверждает их происхождение. Для внешних артефактов сверяйте хеши с независимо закреплёнными значениями из доверенного источника.

## Ограничения

- В test история просмотров ограничена событиями до начала тестового периода. Исходные последовательности событий и происхождение исходного pCTR недоступны для независимой проверки.
- A/B использовались для разработки, а день 4 неоднократно использовался для сравнения и выбора кандидатов. Локальные оценки и результат Stepik относятся к разным когортам.
- Для полной репликации необходимы локальные конкурсные данные, совместимое оборудование и исходные артефакты эталонного релиза для проверки фиксированных весов. В репозитории опубликованы код, конфигурации и агрегаты.

## Использованные источники

- Официальное описание задачи, шкала target, NDCG@10 и конкурсный формат. [README организаторов](data/raw/README.md) · [Упаковщик](data/raw/pack_submission.py)
- Prokhorenkova et al., CatBoost (NeurIPS 2018), и документация GPU-обучения. [Статья](https://papers.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html) · [CatBoost GPU](https://catboost.ai/docs/en/features/training-on-gpu)
- Robertson и Zaragoza, BM25 (2009), и Cormack, Clarke и Büttcher, Reciprocal Rank Fusion (SIGIR 2009). [BM25](https://doi.org/10.1561/1500000019) · [RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)
- Wang et al., Multilingual E5 (2024). [Технический отчёт](https://arxiv.org/abs/2402.05672) · [Карточка multilingual-E5-base](https://huggingface.co/intfloat/multilingual-e5-base)
- Документация для воспроизведения. [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) · [uv](https://docs.astral.sh/uv/concepts/projects/sync/) · [MLflow](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)
