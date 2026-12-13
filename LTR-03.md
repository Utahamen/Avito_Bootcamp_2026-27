# EXP-LTR-03

Рабочая ветка `research/ltr-03` от `328034e`. Основной baseline — Both E5-base из submission‑05. Официальный NDCG@10 — 0.29780974. Submission‑06 улучшила локальные оценки и получила 0.29733271 на Stepik. Оставшаяся попытка и дедлайн 13 декабря в 23:59 МСК требуют сравнивать выигрыш с его неопределённостью и временем релиза.

## Среда PowerShell

```powershell
Set-Location C:/Users/dpaen/Desktop/LTR-GPU
$env:UV_PROJECT_ENVIRONMENT = 'D:/ltr-03-env'
$env:UV_CACHE_DIR = 'D:/ltr-03-uv-cache'
uv sync --locked --project configs/ltr-03/torch
if ($LASTEXITCODE -ne 0) { throw 'Не удалось подготовить окружение EXP-LTR-03' }
$python = 'D:/ltr-03-env/Scripts/python.exe'
& $python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"
function Invoke-Ltr03 {
    & $python -m ltr.ltr03 @args
    if ($LASTEXITCODE -ne 0) { throw "EXP-LTR-03 завершился с кодом $LASTEXITCODE" }
}
```

Команды запускаются из GPU-копии, использующей локальный кеш E5-base. Отдельный lock-файл фиксирует Windows x86-64, Python 3.13 и PyTorch 2.9.1+cu126. CUDA wheel загружается с официального индекса PyTorch. При нехватке времени на CUDA-окружение команды residual и prior можно выполнить через `uv run --locked python -m ltr.ltr03` после удаления переменной `UV_PROJECT_ENVIRONMENT` из текущей PowerShell-сессии. [Официальные версии PyTorch](https://pytorch.org/get-started/previous-versions/)

## Исследование

```powershell
Invoke-Ltr03 run screening --dry-run
Invoke-Ltr03 analyze prior
Invoke-Ltr03 run screening --minutes 120
Invoke-Ltr03 analyze screening
Import-Csv artifacts/ltr-03/reports/screening.csv |
    Where-Object scope -eq 'A+B' | Sort-Object {[double]$_.ndcg} -Descending
```

Для короткого бюджета можно выполнить `Invoke-Ltr03 run screening residual --minutes 45`. Повтор той же команды с теми же версиями, данными и конфигурацией проверяет контрольные суммы прогнозов, метрик и состояния модели перед пропуском завершённого задания. Новый fingerprint создаёт отдельные результаты. Команда анализа требует одну согласованную версию на модель и фолд.

Фолд A использует train 0 и validation 2, B использует train 0–1 и validation 3, Control использует train 0–2 и validation 4. Screening содержит 30% целых выдач с полной validation. Выбор целых выдач использует seed 42. Анализ использует официальную NDCG@10, Contact и No-contact NDCG, парный bootstrap по выдачам внутри дней, Spearman и Jaccard@10. Одновременный запуск тяжёлых GPU-задач исключается локом исследования. Для конкурирующих задач вне этого CLI соблюдайте последовательный запуск.

Пример продвижения. Имена в примере заменяются на кандидатов, выбранных по development-отчётам.

```powershell
Invoke-Ltr03 run promotion lambdarank listnet --minutes 90
Invoke-Ltr03 analyze promotion
Invoke-Ltr03 run confirm lambdarank --minutes 120
Invoke-Ltr03 analyze confirm
Import-Csv artifacts/ltr-03/reports/confirm.csv |
    Where-Object scope -eq 'A+B' | Sort-Object {[double]$_.ndcg} -Descending
# Выберите имена из confirm.csv и зафиксируйте их перед Control.
Invoke-Ltr03 freeze lambdarank add-20-lambdarank
Invoke-Ltr03 run control --dry-run
Invoke-Ltr03 run control --minutes 90
Invoke-Ltr03 analyze control
Invoke-Ltr03 export --out artifacts/ltr-03-results-final
```

Повышайте бюджет для одного или двух кандидатов. Решение о замене базового компонента учитывает парные интервалы и разнообразие. Control использует только список, сохранённый до запуска, и проверяет его SHA‑256. День 4 уже использовался и служит дополнительной диагностикой. Результаты Stepik не участвуют в выборе весов.

## Модели

- Residual использует CatBoostRegressor с GPU, RMSE, 400 деревьями, depth 7, learning rate 0.05, L2 3 и random strength 1. База равна clip(pCTR, 0, 1) для конечных значений и 0 для пропусков, NaN и Inf. Обучающая метка равна target − базе, score равен базе + прогнозу остатка. База является эвристикой.
- MLP использует 239 исходных признаков E5-base. На train строятся числовые средние и стандартные отклонения, словари категорий и embedding для OOV. Числа переводятся в Float32, пропуски кодируются дополнительной маской и заполняются средним перед стандартизацией. Стандартизованные значения ограничены диапазоном [−16,16]. Сохраняются состояние препроцессинга и параметры сети. Границы батчей проходят между выдачами. AdamW использует learning rate 0.001 и пять эпох без остановки на A/B.
- RankNet и LambdaRank используют только пары с различным target внутри выдачи. При превышении 1024 пары выбираются равновероятно без возвращения по seed. Потеря усредняется сначала внутри выдачи. LambdaRank умножает её на абсолютную замену NDCG@10 с линейным gain, нулевым discount за десятым местом и detached-весами. При равном score порядок следует исходной сортировке по ключу. [Первоисточник LambdaRank](https://www.microsoft.com/en-us/research/publication/learning-to-rank-with-non-smooth-cost-functions/)
- Top-One ListNet использует softmax(target) и cross-entropy по softmax(score) в пределах выдачи. Из loss исключаются padding и нулевые выдачи.

## Финальный релиз и повторное использование submission‑05

Финальный fit использует дни 0–4. Пример для выбора уже проверенного кандидата. Для отклонения всех новых кандидатов используйте сохранённый артефакт submission‑05.

```powershell
$candidate = 'add-20-lambdarank'
$config = 'configs/release/ltr-03-selected.yaml'
$out = 'D:/ltr-03-selected'
Invoke-Ltr03 release-yaml $candidate --out $config
Invoke-Ltr03 final fit --config $config --out $out --candidate $candidate
Invoke-Ltr03 final infer --config $config --out $out --candidate $candidate
Invoke-Ltr03 final submission --config $config --out $out --candidate $candidate
Invoke-Ltr03 final verify --config $config --out $out --candidate $candidate
Invoke-Ltr03 final pack --config $config --out $out --candidate $candidate
```

`final fit` обучает только новые компоненты. `final infer` допускает сохранённые компонентные прогнозы submission‑05, когда совпадают определения компонентов, SHA‑256 данных, моделей и прогнозов, ключи и RRF. Прогнозы читаются из `D:/ltr-features-01-both-base/final`, а новые артефакты пишутся в отдельный каталог. При отсутствии проверяемого компонента команда останавливается. Текущая конфигурация опирается на наличие обоих компонентных прогнозов. Одиночный кандидат использует score своей модели. Для ансамбля новый компонент получает массу 0.10, 0.20 или 0.30. Остаток поровну распределяется между двумя компонентами Both E5-base. Каждый компонент участвует в одном RRF с k=10 в validation и release.

## Проверки и отчёты

```powershell
$env:LTR03_TEST_GPU = '1'
$env:LTR02_TEST_GPU = '1'
$env:LTR_TEST_LOCAL_ENCODER = '1'
& $python -m ltr.ltr03.smoke
& $python -m pytest -q --basetemp=artifacts/test-ltr03-local
& $python -m ruff check ltr tests
Invoke-Ltr03 export --review --out artifacts/chatgpt-review-ltr-03
```

MLflow хранит запуски в локальной базе `artifacts/mlflow.db`, эксперименты `search-ltr-03` и `search-ltr-03-smoke`. Работа CUDA проверяется при запуске. Реальные время подготовки и аппаратные пики могут заметно отличаться от синтетики. [Результаты и оценка бюджета](reports/ltr-03/RESULTS.md)
