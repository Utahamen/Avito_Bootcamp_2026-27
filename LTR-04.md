# EXP-LTR-04

Рабочая ветка `research/ltr-04` от `b25cf46`. Submission‑05, Both E5-base, остаётся лучшей на Stepik с NDCG@10 0.29780974. Submission‑06 улучшила A+B и Control, а на Stepik получила 0.29733271. Одна отправка остаётся до 13 декабря 2026 года, 23:59 МСК. День 4 уже использовался и служит дополнительной диагностикой.

## Команды PowerShell

```powershell
Set-Location C:/Users/dpaen/Desktop/LTR-GPU
function Invoke-Ltr04 {
    uv run --locked python -m ltr.ltr04 @args
    if ($LASTEXITCODE -ne 0) { throw "EXP-LTR-04 завершился с кодом $LASTEXITCODE" }
}

# Сравнение архивных прогнозов на A/B, без обучения.
Invoke-Ltr04 analyze prior
Import-Csv artifacts/ltr-04/reports/prior.csv |
    Where-Object scope -eq 'A+B' | Sort-Object {[double]$_.ndcg} -Descending

Invoke-Ltr04 run screening --dry-run
Invoke-Ltr04 run screening --minutes 120
Invoke-Ltr04 analyze screening

# Пример для двух вариантов. Оставьте выбранные по A/B.
Invoke-Ltr04 run promotion xendcg-compact classifier-no-location --minutes 90
Invoke-Ltr04 analyze promotion
Invoke-Ltr04 run confirm xendcg-compact classifier-no-location --minutes 120
Invoke-Ltr04 analyze confirm

# Повторно собрать фиксированную сетку с доступными прогнозами 100% A/B.
Invoke-Ltr04 analyze ensemble
Import-Csv artifacts/ltr-04/reports/ensemble.csv |
    Where-Object scope -eq 'A+B' | Sort-Object {[double]$_.ndcg} -Descending
```

Promotion опционален. `run confirm` допускает один или два новых варианта. `run screening xendcg-compact` запускает только выбранную модель. Повтор той же команды с теми же данными, кодом и конфигурацией проверяет SHA‑256 артефактов и пропускает завершённые запуски. Архивы прежних исследований остаются доступными для чтения. MLflow experiment — `search-ltr-04`.

Ограничьте список тремя кандидатами после просмотра A/B. Этот пример подходит для быстрого сценария с архивными моделями. Если проведён confirm новых моделей, используйте `freeze ensemble` и имена из `ensemble.csv`.

```powershell
Invoke-Ltr04 freeze prior median-residual-lambdarank joint-1-rrf10 both-percentile
Invoke-Ltr04 run control --dry-run
Invoke-Ltr04 run control --minutes 90
Invoke-Ltr04 analyze control
Invoke-Ltr04 export --out artifacts/ltr-04-results-final
```

Если все выбранные компоненты уже обучены, dry-run Control показывает ноль новых fit. Повторная проверка дня 4 читает только совместимые ранее сохранённые прогнозы для списка, зафиксированного на A/B. Хеш shortlist связывается с новыми запусками. Выбор кандидатов по Stepik в CLI отсутствует.

## Модели и протокол

| Вариант | Признаки | Бюджет |
|---|---:|---|
| xendcg-wide | 239 Classifier E5-base | LightGBM CPU, 350 деревьев |
| xendcg-compact | 158 YetiRank E5-base | LightGBM CPU, 350 деревьев |
| classifier-no-location | 238 Classifier E5-base | CatBoost GPU, 300 деревьев на A, 600 на B и Control |

XENDCG наследует минимальный лист 20 и отсутствие L2 из существующих LightGBM-конфигураций. Learning rate 0.06 и 47 листьев дают фиксированную стартовую точку между заданными границами. Seed модели и objective равен 42. Внутреннему rank_xendcg передаются сырые целочисленные target 0, 1, 3. Прежний режим переотображения меток в историческом адаптере сохранён. Линейный gain конкурса используется отдельной официальной NDCG, родной objective LightGBM задаёт свою задачу оптимизации. [Параметры LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html#objective)

Альтернативный CatBoost использует те же гиперпараметры, порядок колонок и FeaturePipeline, что Classifier E5-base. Из матрицы модели удалён прямой `location_id`. Производные F1/F7 и другие связанные признаки остаются вычисляемыми. В native categorical признаках остаётся `category`. Скрининг использует 30% целых выдач, promotion 50%, confirm 100%. A — train 0 и validation 2, B — train 0–1 и validation 3, Control — train 0–2 и validation 4. RAM ограничена 24 ГБ, CPU — четыре потока. LightGBM обучается на CPU, подготовка E5-base использует GPU, если кеш требует вычислений.

## Ансамблирование

Сетка начинается с двух компонентов Both E5-base. RRF проверяется при k 5, 10, 20 и 60. Percentile Rank использует средний ранг при равных score, затем масштабирует его внутри выдачи. Z-score вычисляется по полной выдаче, константные score дают ноль. Ограниченный Z-score обрезается в диапазоне [−2.5, 2.5]. Медиана рангов применяется к трём или четырём компонентам с одинаковой массой. Официальное разрешение равенства итоговых score сохраняется, приоритет получает лексикографически меньший `item_id`.

Четыре фиксированных набора весов для Residual и LambdaRank дают 12 сочетаний с RRF. Seed Classifier агрегирует три expected-gain score до внешнего ранжирования. Кеш в памяти переиспользует нормализованные колонки в пределах одного фолда. Для XENDCG доступны добавления с весами 0.10, 0.20 и 0.30. Отчёты сохраняют результат по фолдам, контактным и неконтактным выдачам, paired bootstrap, Spearman и Jaccard@10. Стекинг отложен, поскольку отдельная схема обучения и релиза метамодели добавила бы этап валидации при ограниченном числе временных фолдов.

## Финальный релиз

Команды выполняются для одного кандидата из зафиксированного shortlist после Control. Release подставляет только проверенные компонентные прогнозы submission‑04, submission‑05 и submission‑06. Для seed-ансамбля seed 42 берётся из submission‑05, как на A/B, а seed 123/2026 — из submission‑06. Релиз проверяет параметры, файлы моделей, SHA‑256 прогнозов, точные ключи и воспроизводит исходный ансамблевый score до использования компонентов. Несовместимость приводит к ошибке. Для Residual, LambdaRank, XENDCG и абляции, входящих в выбранный ансамбль, fit использует дни 0–4.

```powershell
$candidate = 'both-percentile'
$config = 'configs/release/ltr-04-selected.yaml'
$out = 'D:/ltr-04-selected'
Invoke-Ltr04 release-yaml $candidate --out $config
Invoke-Ltr04 final fit --config $config --out $out --candidate $candidate
Invoke-Ltr04 final infer --config $config --out $out --candidate $candidate
Invoke-Ltr04 final submission --config $config --out $out --candidate $candidate
Invoke-Ltr04 final verify --config $config --out $out --candidate $candidate
Invoke-Ltr04 final pack --config $config --out $out --candidate $candidate
```

Если ансамбль включает `lambdarank`, выполните эти команды через `D:/ltr-03-env/Scripts/python.exe -m ltr.ltr04` в отдельной среде из [LTR-03.md](LTR-03.md). Для кандидата из кешированных компонентов fit только записывает новый план. При отказе от новых вариантов для последней попытки используйте решение о сохранении submission‑05.

## Проверки и экспорт

```powershell
uv run --locked python -m ltr.ltr04.smoke
uv run --locked pytest -q --basetemp=artifacts/test-ltr04
uv run --locked ruff check ltr tests
Invoke-Ltr04 export --out artifacts/ltr-04-results-final
Invoke-Ltr04 export --review --out artifacts/chatgpt-review-ltr-04
```

Для полной GPU-проверки прежних адаптеров используйте Python из отдельного окружения EXP-LTR-03 и флаги `LTR02_TEST_GPU=1`, `LTR03_TEST_GPU=1`, `LTR_TEST_LOCAL_ENCODER=1`. Архивы исключают реальные данные, прогнозы по объявлениям, веса и кеши. [Результаты](reports/ltr-04/RESULTS.md)
