# EXP-LTR-02

Используется ветка `research/ltr-02` от `5b346c1414cc82d598b5bfc38026efd5944bae3a`. Базовая конфигурация — `configs/release/features-01-both-base.yaml`. Submission-05 с двумя E5-base получила 0.29780974 на Stepik. Сохранённые локальные оценки составляют 0.301395122 на A+B и 0.3023193215 на Control.

## Протокол

| Этап | Доля train | Фолды | Что обучается |
|---|---:|---|---|
| Seed | 100% | A и B | Classifier E5-base и YetiRank E5-base с seed 123 и 2026 |
| Screening | 30% | A и B | QuerySoftMax RAW, QuerySoftMax IDCG, PairLogit |
| Promotion | 50% | A и B | Варианты, выбранные после screening |
| Confirm | 100% | A и B | Варианты, выбранные после promotion |
| Control | 100% | train 0–2, validation 4 | Компоненты из зафиксированного A/B shortlist |
| Final | 100% | train 0–4 | Выбранный релизный кандидат |

На A используются train 0 и validation 2, на B — train 0–1 и validation 3. Seed выбора целых выдач всегда 42. CatBoostClassifier использует 300 деревьев на A и 600 на B и Control. CatBoostRanker использует 240 деревьев. Остальные параметры берутся из submission-05. Оптимизаторы проверены на установленном CatBoost 1.2.8 с GPU 0 и обеими категориальными колонками.

QuerySoftMax IDCG делит каждую метку на линейный IDCG@10 её обучающей выдачи. При IDCG=0 все метки этой выдачи сохраняются нулевыми. Относительные веса положительных документов внутри выдачи сохраняются. В глобальном objective меняется вклад каждой выдачи, пропорциональный сумме её преобразованных меток. Например, для выдач `[3,1,0]` и `[1,0]` соотношение вкладов меняется с 4:1 на `4/(3+1/log₂3):1`. Потери в тесте сверены с CatBoost. Оригинальный target используется для официальной NDCG и bootstrap.

PairLogit использует автоматическую генерацию всех пар с различным target внутри переданных групп. Пропущен искусственный лимит числа пар. Стоимость зависит от размеров выдач и числа положительных кандидатов. На синтетике автоматическая генерация проверена против явного списка допустимых пар. [Документация CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-ranking)

Для Classifier усредняется математическое ожидание target по трём seed. Внутри YetiRank используется RRF с k=10. Ранжирование агрегата каждого семейства участвует во внешнем RRF с весом 0.5. Добавление новой функции потерь проверяется с весами 0.25 и 0.50, остаток поровну распределён между двумя baseline-компонентами. В отдельном сравнении новый ranker заменяет YetiRank целиком. Одиночные модели и ансамбли используют одну реализацию score в исследовании и релизе.

По каждому артефакту проверяются исходные SHA‑256, MLflow, фолд, размер когорты, порядок признаков и effective params. Сохранённые baseline seed 42 связываются с хешами прогнозов предыдущих отчётов. Затем сравниваются фактические ключи, оригинальные метки и NDCG по выдачам. Для новых запусков предусмотрены отдельный идентификатор MLflow, хеши predictions/groups и рекурсивный отпечаток исходников и используемых YAML. Исторический алгоритм хеширования релизов сохраняется. Инференс CatBoost использует сохранённые модели и штатный режим предсказания. GPU проверяется именно на этапе обучения.

## Команды PowerShell

```powershell
Set-Location C:/Users/dpaen/Desktop/LTR-GPU

function Invoke-Ltr02 {
    uv run --locked python -m ltr.ltr02 @args
    if ($LASTEXITCODE -ne 0) { throw "EXP-LTR-02: exit code $LASTEXITCODE" }
}

Invoke-Ltr02 run seed --dry-run
Invoke-Ltr02 run screening --dry-run
Invoke-Ltr02 audit-baselines screening
Invoke-Ltr02 audit-baselines promotion
Invoke-Ltr02 audit-baselines confirm

Invoke-Ltr02 run seed
Invoke-Ltr02 analyze seed
Invoke-Ltr02 run screening
Invoke-Ltr02 analyze screening
Import-Csv artifacts/ltr-02/reports/screening.csv |
    Where-Object scope -eq 'A+B' | Sort-Object {[double]$_.ndcg} -Descending
```

Команды запускают по одному тяжёлому воркеру. Повтор той же команды с тем же кодом, данными и конфигурацией пропускает завершённые запуски после проверки артефактов. При необходимости задайте `--minutes`. Новые запуски видны в MLflow experiment `search-ltr-02`, база `artifacts/mlflow.db`. Команды `analyze` сохраняют CSV и JSON, включая NDCG, Contact, No-contact, парный bootstrap по выдачам, Spearman и Jaccard@10.

После каждого просмотра замените примерный список на прошедшие варианты. Допустимые имена — `qsm-raw`, `qsm-idcg`, `pairlogit`.

```powershell
Invoke-Ltr02 run promotion qsm-idcg pairlogit
Invoke-Ltr02 analyze promotion
Invoke-Ltr02 run confirm qsm-idcg
Invoke-Ltr02 analyze confirm
Import-Csv artifacts/ltr-02/reports/confirm.csv |
    Where-Object scope -eq 'A+B' | Sort-Object {[double]$_.ndcg} -Descending

# Выберите имена из confirm.csv. Для отдельной серии seed используйте freeze seed.
Invoke-Ltr02 freeze confirm both-seeds replace-yeti-qsm-idcg
Invoke-Ltr02 run control --dry-run
Invoke-Ltr02 run control
Invoke-Ltr02 analyze control
Invoke-Ltr02 export --out artifacts/ltr-02-results-final
```

`freeze` сохраняет shortlist один раз и привязывает Control к его SHA‑256. День 4 уже использовался и служит дополнительной диагностикой. Результаты Stepik в подборе весов не участвуют.

После Control можно создать YAML для одиночного ranker или ансамбля. Укажите имя из зафиксированного списка. Команды ниже предназначены для последующего отдельного релиза.

```powershell
$candidate = 'both-seeds'
$cfg = 'configs/release/ltr-02-selected.yaml'
$out = 'D:/ltr-02-selected'
Invoke-Ltr02 release-yaml $candidate --out $cfg
foreach ($phase in 'fit','infer','submission','verify','pack') {
    uv run --locked experiment release $phase --config $cfg --out $out --candidate $candidate
    if ($LASTEXITCODE -ne 0) { throw "Release $phase завершился с ошибкой" }
}
```

Проверки и выгрузка:

```powershell
$env:LTR02_TEST_GPU = '1'
$env:LTR_TEST_LOCAL_ENCODER = '1'
uv run --locked pytest -q --basetemp=artifacts/test-ltr02
uv run --locked ruff check ltr tests
Invoke-Ltr02 export --review --out artifacts/chatgpt-review-ltr-02
```
