from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def add_time_features(df: DataFrame) -> DataFrame:
    # Kaggle "Time" is seconds elapsed since first transaction in the dataset.
    hour_of_day = (F.col("Time") / F.lit(3600.0)) % F.lit(24.0)
    day_of_week = (F.col("Time") / F.lit(86400.0)) % F.lit(7.0)
    return (
        df.withColumn("hour_of_day", F.floor(hour_of_day).cast("int"))
        .withColumn("day_of_week", F.floor(day_of_week).cast("int"))
    )


def add_amount_scaled(df: DataFrame, mean: float, std: float) -> DataFrame:
    safe_std = std if std and std != 0.0 else 1.0
    return df.withColumn("Amount_scaled", (F.col("Amount") - F.lit(mean)) / F.lit(safe_std))


def add_window_features(df: DataFrame) -> DataFrame:
    # Approximation of "last 10 transactions" with a time-based sliding window:
    # mean Amount over the last 10 minutes, sliding every 1 minute.
    return (
        df.withWatermark("event_ts", "30 minutes")
        .groupBy(F.window("event_ts", "10 minutes", "1 minute"))
        .agg(F.avg("Amount").alias("avg_amount_10m"))
        .select(
            F.col("window.start").alias("window_start"),
            F.col("window.end").alias("window_end"),
            F.col("avg_amount_10m"),
        )
    )

