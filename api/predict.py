from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


FEATURE_ORDER = [
    "Time",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",
    "V11",
    "V12",
    "V13",
    "V14",
    "V15",
    "V16",
    "V17",
    "V18",
    "V19",
    "V20",
    "V21",
    "V22",
    "V23",
    "V24",
    "V25",
    "V26",
    "V27",
    "V28",
    "Amount",
    "hour_of_day",
    "day_of_week",
    "Amount_scaled",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_of_day"] = np.floor((df["Time"] / 3600.0) % 24.0).astype(int)
    df["day_of_week"] = np.floor((df["Time"] / 86400.0) % 7.0).astype(int)
    return df


def add_amount_scaled(df: pd.DataFrame, mean: float, std: float) -> pd.DataFrame:
    safe_std = std if std and std != 0.0 else 1.0
    df = df.copy()
    df["Amount_scaled"] = (df["Amount"] - mean) / safe_std
    return df


def build_feature_frame(payload: Dict[str, Any], amount_mean: float, amount_std: float) -> pd.DataFrame:
    df = pd.DataFrame([payload])
    df = add_time_features(df)
    df = add_amount_scaled(df, mean=amount_mean, std=amount_std)
    df = df[FEATURE_ORDER]
    return df

