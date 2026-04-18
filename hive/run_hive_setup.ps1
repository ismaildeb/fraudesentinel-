$ErrorActionPreference = "Stop"

Write-Host "==> Starting Hive services..."
docker compose up -d --build hive-metastore hive-server

$hiveServerContainer = (docker compose ps -q hive-server).Trim()
if (-not $hiveServerContainer) {
  throw "hive-server container not found."
}

Write-Host "==> Waiting a few seconds for HiveServer2..."
Start-Sleep -Seconds 8

Write-Host "==> Creating external table..."
docker exec -i $hiveServerContainer beeline -u "jdbc:hive2://hive-server:10000" -n hive -f /opt/hive/sql/01_create_external_transactions.hql

Write-Host "==> Running validation queries..."
docker exec -i $hiveServerContainer beeline -u "jdbc:hive2://hive-server:10000" -n hive -f /opt/hive/sql/02_validation_queries.hql

Write-Host "==> Hive setup finished."
