import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from feature_engineering import add_amount_scaled, add_time_features


def build_schema() -> StructType:
    fields = [
        StructField("transaction_id", StringType(), False),
        StructField("event_time", StringType(), False),
        StructField("Time", DoubleType(), False),
        StructField("Amount", DoubleType(), False),
        StructField("Class", IntegerType(), True),
    ]
    for i in range(1, 29):
        fields.append(StructField(f"V{i}", DoubleType(), False))
    return StructType(fields)


def main() -> None:
    kafka_bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
    topic = os.getenv("KAFKA_TOPIC", "transactions")
    starting_offsets = os.getenv("KAFKA_STARTING_OFFSETS", "earliest")
    max_offsets_per_trigger = os.getenv("KAFKA_MAX_OFFSETS_PER_TRIGGER", "").strip()
    hdfs_nn = os.getenv("HDFS_NAMENODE", "namenode:8020")

    amount_mean = float(os.getenv("AMOUNT_MEAN", "0.0"))
    amount_std = float(os.getenv("AMOUNT_STD", "1.0"))

    output_path = os.getenv(
        "HDFS_OUTPUT_PATH", f"hdfs://{hdfs_nn}/data/parquet/transactions"
    )
    checkpoint_path = os.getenv(
        "HDFS_CHECKPOINT_PATH", f"hdfs://{hdfs_nn}/data/checkpoints/transactions"
    )

    spark = (
        SparkSession.builder.appName("FraudeSentinel-Streaming")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    schema = build_schema()

    reader = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap)
        .option("subscribe", topic)
        .option("startingOffsets", starting_offsets)
    )
    if max_offsets_per_trigger:
        reader = reader.option("maxOffsetsPerTrigger", max_offsets_per_trigger)

    raw = reader.load()

    parsed = (
        raw.selectExpr("CAST(value AS STRING) AS json_str")
        .select(F.from_json(F.col("json_str"), schema).alias("data"))
        .select("data.*")
        .withColumn("event_ts", F.to_timestamp("event_time"))
        .drop("event_time")
    )

    fe = add_time_features(parsed)
    fe = add_amount_scaled(fe, mean=amount_mean, std=amount_std)

    query = (
        fe.writeStream.format("parquet")
        .option("path", output_path)
        .option("checkpointLocation", checkpoint_path)
        .outputMode("append")
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    main()
