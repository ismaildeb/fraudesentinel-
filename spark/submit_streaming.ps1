$ErrorActionPreference = "Stop"

$sparkMasterContainer = (docker compose ps -q spark-master).Trim()
if (-not $sparkMasterContainer) {
  throw "spark-master container not found. Start it with: docker compose up -d spark-master spark-worker"
}

# Set AMOUNT_MEAN / AMOUNT_STD after you compute them from training data.
$amountMean = "0.0"
$amountStd = "1.0"

$hdfs = "namenode:8020"

docker exec -it $sparkMasterContainer /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.7 `
  --conf spark.hadoop.fs.defaultFS=hdfs://$hdfs `
  /opt/spark-apps/streaming_job.py
