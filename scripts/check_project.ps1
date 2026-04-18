param(
    [string]$KafkaTopic = "transactions"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".docker-tmp")) {
    New-Item -ItemType Directory -Force ".docker-tmp" | Out-Null
}

$env:DOCKER_CONFIG = (Resolve-Path ".docker-tmp").Path
$env:DOCKER_HOST = "npipe:////./pipe/dockerDesktopLinuxEngine"

$results = New-Object System.Collections.Generic.List[object]

function Add-Result {
    param(
        [string]$Name,
        [bool]$Ok,
        [string]$Details
    )

    $script:results.Add([pscustomobject]@{
        Check = $Name
        Status = if ($Ok) { "OK" } else { "FAIL" }
        Details = $Details
    })
}

function Test-HttpJson {
    param(
        [string]$Name,
        [string]$Uri,
        [scriptblock]$Validator
    )

    try {
        $response = Invoke-RestMethod -Uri $Uri -TimeoutSec 30
        $ok = & $Validator $response
        Add-Result $Name $ok (($response | ConvertTo-Json -Compress -Depth 8))
    }
    catch {
        Add-Result $Name $false $_.Exception.Message
    }
}

function Test-HttpHead {
    param(
        [string]$Name,
        [string]$Uri
    )

    try {
        $response = Invoke-WebRequest -Method Get -Uri $Uri -TimeoutSec 30 -UseBasicParsing
        Add-Result $Name ($response.StatusCode -ge 200 -and $response.StatusCode -lt 400) "HTTP $($response.StatusCode)"
    }
    catch {
        Add-Result $Name $false $_.Exception.Message
    }
}

Write-Host "==> FraudeSentinel project check"
Write-Host "Project: $ProjectRoot"
Write-Host ""

try {
    docker compose ps *> $null
    Add-Result "Docker Compose" ($LASTEXITCODE -eq 0) "docker compose ps"
}
catch {
    Add-Result "Docker Compose" $false $_.Exception.Message
}

$expectedContainers = @(
    "fraudesentinel-postgres-1",
    "fraudesentinel-zookeeper-1",
    "fraudesentinel-kafka-1",
    "fraudesentinel-mlflow-1",
    "fraudesentinel-api-1",
    "fraudesentinel-dashboard-1"
)

foreach ($container in $expectedContainers) {
    try {
        $state = docker inspect -f "{{.State.Status}}" $container 2>$null
        Add-Result "Container $container" ($state -eq "running") "state=$state"
    }
    catch {
        Add-Result "Container $container" $false $_.Exception.Message
    }
}

Test-HttpJson "API /health" "http://127.0.0.1:8000/health" {
    param($response)
    return $response.status -eq "ok" -and $response.model_version -and ([double]$response.threshold -gt 0)
}

Test-HttpJson "API /metrics" "http://127.0.0.1:8000/metrics" {
    param($response)
    return $response.version -and $response.metrics.auc_roc -and $response.metrics.precision
}

Test-HttpHead "Dashboard" "http://127.0.0.1:8501"
Test-HttpHead "MLflow" "http://127.0.0.1:5000"
Test-HttpHead "Kafdrop" "http://127.0.0.1:9000"

try {
    $offset = docker exec fraudesentinel-kafka-1 kafka-run-class kafka.tools.GetOffsetShell --broker-list localhost:9092 --topic $KafkaTopic --time -1
    $lastOffset = ($offset -replace ".*:", "") -as [int]
    $hasMessages = $offset -match "${KafkaTopic}:\d+:\d+" -and $lastOffset -gt 0
    Add-Result "Kafka topic $KafkaTopic" $hasMessages $offset
}
catch {
    Add-Result "Kafka topic $KafkaTopic" $false $_.Exception.Message
}

try {
    $artifacts = @(
        "models/production/fraudesentinel_xgboost.json",
        "models/production/metadata.json",
        "models/production/metrics.json",
        "models/production/threshold_search.csv"
    )
    $missing = @($artifacts | Where-Object { -not (Test-Path $_) })
    $details = if ($missing.Count -eq 0) { "all required files found" } else { "missing: $($missing -join ', ')" }
    Add-Result "Production artifacts" ($missing.Count -eq 0) $details
}
catch {
    Add-Result "Production artifacts" $false $_.Exception.Message
}

Write-Host ""
$results | Format-Table -AutoSize

$failed = @($results | Where-Object { $_.Status -ne "OK" })
if ($failed.Count -gt 0) {
    Write-Host ""
    Write-Host "Project check failed: $($failed.Count) issue(s)." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Project check passed. FraudeSentinel is ready for demo." -ForegroundColor Green
