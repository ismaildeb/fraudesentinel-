param(
    [int]$NormalRows = 100,
    [int]$SleepMs = 0
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".docker-tmp")) {
    New-Item -ItemType Directory -Force ".docker-tmp" | Out-Null
}

$env:DOCKER_CONFIG = (Resolve-Path ".docker-tmp").Path
$env:DOCKER_HOST = "npipe:////./pipe/dockerDesktopLinuxEngine"

Write-Host "==> Checking core services..."
docker compose ps api dashboard kafka mlflow postgres

Write-Host "`n==> API health..."
curl.exe --max-time 60 -s http://127.0.0.1:8000/health
Write-Host ""

Write-Host "`n==> Sending $NormalRows normal/mixed transaction(s) to Kafka..."
docker compose run --rm -e PRODUCER_MAX_ROWS=$NormalRows -e PRODUCER_SLEEP_MS=$SleepMs producer

Write-Host "`n==> Extracting one known fraud transaction from data/creditcard.csv..."
$datasetPath = Join-Path $ProjectRoot "data\creditcard.csv"
if (-not (Test-Path $datasetPath)) {
    throw "Dataset not found: $datasetPath"
}

$reader = [System.IO.File]::OpenText($datasetPath)
try {
    $header = $reader.ReadLine()
    $fraud = $null
    while (($line = $reader.ReadLine()) -ne $null) {
        $row = ($header + "`n" + $line) | ConvertFrom-Csv
        if ($row.Class -eq "1") {
            $fraud = $row
            break
        }
    }
}
finally {
    $reader.Close()
}

if ($null -eq $fraud) {
    throw "No fraud row found in $datasetPath"
}

$message = [ordered]@{
    transaction_id = [guid]::NewGuid().ToString()
    event_time = [DateTimeOffset]::UtcNow.ToString("o")
    Time = [double]$fraud.Time
    Amount = [double]$fraud.Amount
    Class = 1
}

foreach ($i in 1..28) {
    $key = "V$i"
    $message[$key] = [double]$fraud.$key
}

$messageJson = $message | ConvertTo-Json -Compress
$tmpMessage = Join-Path $env:TEMP "fraudesentinel_demo_fraud.json"
Set-Content -Path $tmpMessage -Value $messageJson -Encoding UTF8

Write-Host "`n==> Injecting one fraud demo message to Kafka..."
Get-Content $tmpMessage | docker exec -i fraudesentinel-kafka-1 kafka-console-producer --bootstrap-server localhost:9092 --topic transactions

Write-Host "`n==> Kafka offset..."
docker exec fraudesentinel-kafka-1 kafka-run-class kafka.tools.GetOffsetShell --broker-list localhost:9092 --topic transactions --time -1

Write-Host "`n==> Verifying fraud prediction through API..."
$payload = [ordered]@{
    Time = [double]$fraud.Time
    Amount = [double]$fraud.Amount
}
foreach ($i in 1..28) {
    $key = "V$i"
    $payload[$key] = [double]$fraud.$key
}

$prediction = Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/predict" `
    -ContentType "application/json" `
    -Body ($payload | ConvertTo-Json -Compress)

$summary = [ordered]@{
    score = $prediction.score
    label = $prediction.label
    threshold = $prediction.threshold
    model_version = $prediction.model_version
}

$summary | ConvertTo-Json

Write-Host "`n==> Demo ready."
Write-Host "Open http://127.0.0.1:8501, disable 'Replay from beginning', then click 'Fetch now'."
