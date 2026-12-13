# EXP-ENS-03 — ансамбли CPU/GPU и подготовка четвёртой отправки

Сравнение выполнено в `C:/Users/dpaen/Desktop/LTR-GPU` по сохранённым прогнозам. CPU-каталог, SQLite studies и контрольные релизы открывались только для чтения. Фолды A и B используют полное обучение в исходных временных окнах. Контроль — отдельное окно с обучением на днях 0–2 и оценкой на дне 4.

| Компонент | Screening | Promotion | Confirm | Control |
|---|---:|---:|---:|---|
| GPU CatBoostClassifier | 12 | 5 | 1 | запись confirm 1 |
| GPU YetiRank | 5 | 3 | 2 | запись confirm 2 |

Сверены цепочки Optuna в SQLite и отчётах, завершённые MLflow-записи, окна обучения, полные составы валидации, данные и исходный порядок признаков. Для GPU пересчитаны хеши train-выдач. Исторический CPU A/B подтверждён сохранёнными хешами prediction и метаданными полных фолдов. CPU-контроль проверен через HistoricalControl на исходном CPU checkout с проверкой SHA-256 весов и прогнозов и сравнением с манифестом RELEASE-02. Для GPU-контроля исходные workers не сохраняли независимый SHA-256 файла прогнозов. Протокол сверяет ключи, метки, MLflow, параметры, полный набор train, метрики по каждой выдаче и их когортный хеш. Новый SHA-256 файла зафиксирован для последующих проверок.

Все четыре варианта используют прежнюю реализацию RRF с k=10 и весами 0.5/0.5. Среднее A+B считается по объединённым выдачам с действием. 3 000 повторов парного bootstrap на A+B стратифицированы по фолду. Spearman усреднён по выдачам с определённой корреляцией. Jaccard@10 усреднён по всем выдачам с официальным разрешением равных скоров. Корреляция вкладов — Pearson по NDCG отдельных выдач с действием. Расчёты diversity приведены для пар исходных моделей и пар ансамблей.

GPU Best-Best опередил исторический ансамбль на A+B на 0,000471 и на дне 4 на 0,000476. Смешанный CPU Classifier + GPU YetiRank лидировал на дне 4, но уступил CPU Pairs на обоих фолдах разработки. Все интервалы разницы с историческим Pairs включают ноль. GPU Best-Best — первый кандидат для отдельной попытки, если решение принимается по A+B. GPU-варианты уступили историческому Pairs по контактным выдачам на A+B и дне 4. День 4 уже использовался ранее, веса по нему не менялись. [Агрегаты и происхождение](reports/ens-03/RESULTS.md).

## Воспроизведение без обучения

```powershell
Set-Location C:/Users/dpaen/Desktop/LTR-GPU
uv run --locked python -m ltr.ens03 --cpu-root C:/Users/dpaen/Desktop/LTR --out artifacts/ens-03-replay
```

Команда сохраняет `ranking.csv`, `diversity.csv`, `results.json` и два релизных YAML. Для проверки использовался каталог `artifacts/ens-03`. Индивидуальные прогнозы остаются в исходных каталогах.

## Четвёртая попытка

Выберите одну из двух пар параметров PowerShell.

```powershell
Set-Location C:/Users/dpaen/Desktop/LTR-GPU
$candidate = 'gpu-best-best'
$config = 'configs/release/ens-03-gpu-best-best.yaml'
$out = 'D:/ltr-ens-03-gpu-best-best'
```

```powershell
Set-Location C:/Users/dpaen/Desktop/LTR-GPU
$candidate = 'cpu-classifier-gpu-yeti'
$config = 'configs/release/ens-03-cpu-classifier-gpu-yeti.yaml'
$out = 'D:/ltr-ens-03-cpu-classifier-gpu-yeti'
```

Финальный fit использует дни 0–4. В обоих YAML сохранён точный порядок признаков, исходные loss и скоринг. В смешанном варианте классификатор сохраняет исторические параметры CPU. GPU-компоненты явно требуют устройство `0` и `gpu_ram_part=0.70`. VRAM на пяти днях ещё не проверена. Выполняйте стадии последовательно. Требование GPU сохраняется при CUDA OOM.

```powershell
uv run --locked experiment release fit --config $config --out $out --candidate $candidate
if ($LASTEXITCODE -ne 0) { throw 'Final fit failed' }
```

### Подготовка test для финального инференса

После выбора кандидата и завершения fit скопируйте только три файла. Проверка сверяет хеши test с манифестом CPU и GPU, устанавливает хеш образца из исходной копии и отказывается перезаписывать файлы с другими хешами.

```powershell
$cpu = 'C:/Users/dpaen/Desktop/LTR'
$gpu = 'C:/Users/dpaen/Desktop/LTR-GPU'
$cpuManifest = Get-Content -LiteralPath "$cpu/data/processed/manifest.json" -Raw | ConvertFrom-Json
$gpuManifest = Get-Content -LiteralPath "$gpu/data/processed/manifest.json" -Raw | ConvertFrom-Json
if (($cpuManifest.test.raw_sha256 -cne $gpuManifest.test.raw_sha256) -or
    ($cpuManifest.test.parquet_sha256 -cne $gpuManifest.test.parquet_sha256)) {
    throw 'Test checksums in CPU and GPU manifests differ'
}
$checksums = @{
    'data/raw/test.csv.gz' = $cpuManifest.test.raw_sha256
    'data/processed/test.parquet' = $cpuManifest.test.parquet_sha256
    'data/raw/sample_submission.csv' = (Get-FileHash -LiteralPath "$cpu/data/raw/sample_submission.csv" -Algorithm SHA256 -ErrorAction Stop).Hash
}
foreach ($relative in $checksums.Keys) {
    $source = Join-Path $cpu $relative
    $dest = Join-Path $gpu $relative
    $expectedHash = $checksums[$relative]
    if (($expectedHash -notmatch '^[0-9a-f]{64}$') -or
        ((Get-FileHash -LiteralPath $source -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expectedHash)) {
        throw "Source SHA-256 mismatch for $relative"
    }
    if (Test-Path -LiteralPath $dest) {
        if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expectedHash) {
            throw "Destination already exists with another checksum for $relative"
        }
        continue
    }
    $temporary = "$dest.ens03-$([guid]::NewGuid()).tmp"
    try {
        Copy-Item -LiteralPath $source -Destination $temporary -ErrorAction Stop
        if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expectedHash) {
            throw "Copy SHA-256 mismatch for $relative"
        }
        Move-Item -LiteralPath $temporary -Destination $dest -ErrorAction Stop
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -ErrorAction Stop }
    }
}
```

```powershell
uv run --locked experiment release infer --config $config --out $out --candidate $candidate
if ($LASTEXITCODE -ne 0) { throw 'Inference failed' }
uv run --locked experiment release submission --config $config --out $out --candidate $candidate
if ($LASTEXITCODE -ne 0) { throw 'Submission preparation failed' }
uv run --locked experiment release verify --config $config --out $out --candidate $candidate
if ($LASTEXITCODE -ne 0) { throw 'Submission verification failed' }
uv run --locked experiment release pack --config $config --out $out --candidate $candidate
if ($LASTEXITCODE -ne 0) { throw 'Packing failed' }
```

Infer обрабатывает дни 8–12. Для моделей с нативными категориальными признаками CatBoost 1.2.8 использует предусмотренный релизным адаптером CPU-скоринг. GPU обязателен на этапе обучения соответствующих компонентов, где переход при ошибке запрещён. Verify проверяет состав строк и контрольные суммы. Pack формирует локальный `submission-top10.txt`.
