"""
FraudeSentinel Kaggle training notebook script.

Usage in Kaggle:
1. Add/upload the credit card fraud dataset so creditcard.csv is available in /kaggle/input.
2. Paste this script into a Kaggle notebook cell, or upload/run it.
3. Download the generated ZIP from /kaggle/working/fraudesentinel_artifacts.zip.
"""

from __future__ import annotations

import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.5
MIN_TARGET_RECALL = 0.80
OUTPUT_DIR = Path("/kaggle/working/fraudesentinel_artifacts")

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


def find_creditcard_csv() -> Path:
    candidates = sorted(Path("/kaggle/input").glob("**/creditcard.csv"))
    if not candidates:
        raise FileNotFoundError(
            "creditcard.csv not found. In Kaggle, click Add data and attach/upload the dataset."
        )
    return candidates[0]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_of_day"] = np.floor((df["Time"] / 3600.0) % 24.0).astype(int)
    df["day_of_week"] = np.floor((df["Time"] / 86400.0) % 7.0).astype(int)
    return df


def add_amount_scaled(df: pd.DataFrame, amount_mean: float, amount_std: float) -> pd.DataFrame:
    safe_std = amount_std if amount_std != 0.0 else 1.0
    df = df.copy()
    df["Amount_scaled"] = (df["Amount"] - amount_mean) / safe_std
    return df


def prepare_data(csv_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, Dict[str, float]]:
    df = pd.read_csv(csv_path)
    df = add_time_features(df)

    y = df["Class"].astype(int).to_numpy()
    x = df.drop(columns=["Class"])

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    amount_mean = float(x_train["Amount"].mean())
    amount_std = float(x_train["Amount"].std(ddof=0))

    x_train = add_amount_scaled(x_train, amount_mean, amount_std)
    x_test = add_amount_scaled(x_test, amount_mean, amount_std)

    x_train = x_train[FEATURE_ORDER]
    x_test = x_test[FEATURE_ORDER]

    preprocessing = {
        "amount_mean": amount_mean,
        "amount_std": amount_std,
        "default_threshold": DEFAULT_THRESHOLD,
        "min_target_recall": MIN_TARGET_RECALL,
    }
    return x_train, x_test, y_train, y_test, preprocessing


def build_model(scale_pos_weight: float, device: str) -> XGBClassifier:
    params = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "min_child_weight": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    }
    if device == "cuda":
        params["device"] = "cuda"
    return XGBClassifier(**params)


def train_xgboost(x_train: pd.DataFrame, y_train: np.ndarray) -> Tuple[XGBClassifier, Dict[str, float]]:
    neg = float((y_train == 0).sum())
    pos = float((y_train == 1).sum())
    scale_pos_weight = neg / max(pos, 1.0)

    smote = SMOTE(random_state=RANDOM_STATE)
    x_resampled, y_resampled = smote.fit_resample(x_train, y_train)

    for device in ("cuda", "cpu"):
        try:
            model = build_model(scale_pos_weight=scale_pos_weight, device=device)
            model.fit(x_resampled, y_resampled)
            return model, {
                "device": device,
                "scale_pos_weight": scale_pos_weight,
                "train_rows_after_smote": int(len(y_resampled)),
            }
        except xgb.core.XGBoostError as exc:
            if device == "cpu":
                raise
            print(f"GPU training unavailable, falling back to CPU: {exc}")

    raise RuntimeError("XGBoost training failed.")


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "auc_roc": float(roc_auc_score(y_true, y_score)),
        "avg_precision": float(average_precision_score(y_true, y_score)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred)),
    }


def optimize_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, Dict[str, float], pd.DataFrame]:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        y_pred = (y_score >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred)),
                "f1": float(f1_score(y_true, y_pred)),
            }
        )

    table = pd.DataFrame(rows)
    eligible = table[table["recall"] >= MIN_TARGET_RECALL]
    if not eligible.empty:
        selected = eligible.sort_values(["precision", "f1", "threshold"], ascending=[False, False, False]).iloc[0]
        strategy = f"max_precision_with_recall_at_least_{MIN_TARGET_RECALL}"
    else:
        selected = table.sort_values(["f1", "precision", "threshold"], ascending=[False, False, False]).iloc[0]
        strategy = "max_f1_fallback"

    selected_threshold = float(selected["threshold"])
    selected_metrics = {
        "threshold": selected_threshold,
        "precision_at_threshold": float(selected["precision"]),
        "recall_at_threshold": float(selected["recall"]),
        "f1_at_threshold": float(selected["f1"]),
        "threshold_strategy": strategy,
    }
    return selected_threshold, selected_metrics, table


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_title("Confusion Matrix - XGBoost")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_roc_pr_curves(y_true: np.ndarray, y_score: np.ndarray, output_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision)
    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def save_shap_outputs(model: XGBClassifier, x_test: pd.DataFrame, output_dir: Path) -> None:
    sample = x_test.sample(n=min(1000, len(x_test)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_features = (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top_features.to_csv(output_dir / "shap_top_features.csv", index=False)

    shap.summary_plot(shap_values, sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()


def write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = find_creditcard_csv()
    print(f"Dataset: {csv_path}")

    x_train, x_test, y_train, y_test, preprocessing = prepare_data(csv_path)
    model, training_info = train_xgboost(x_train, y_train)

    y_score = model.predict_proba(x_test)[:, 1]
    selected_threshold, threshold_metrics, threshold_table = optimize_threshold(y_test, y_score)
    threshold_strategy = threshold_metrics.pop("threshold_strategy")
    preprocessing["threshold"] = selected_threshold
    preprocessing["threshold_strategy"] = threshold_strategy
    y_pred = (y_score >= selected_threshold).astype(int)
    metrics = compute_metrics(y_test, y_score, y_pred)
    metrics.update(threshold_metrics)

    model_path = OUTPUT_DIR / "fraudesentinel_xgboost.json"
    model.save_model(model_path)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "FraudeSentinel-XGBoost",
        "model_format": "xgboost_json",
        "model_file": model_path.name,
        "feature_order": FEATURE_ORDER,
        "preprocessing": preprocessing,
        "training": training_info,
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": xgb.__version__,
            "shap": shap.__version__,
        },
    }

    write_json(OUTPUT_DIR / "metadata.json", metadata)
    write_json(OUTPUT_DIR / "metrics.json", metrics)
    threshold_table.to_csv(OUTPUT_DIR / "threshold_search.csv", index=False)

    save_confusion_matrix(y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png")
    save_roc_pr_curves(y_test, y_score, OUTPUT_DIR)
    save_shap_outputs(model, x_test, OUTPUT_DIR)

    archive = shutil.make_archive(str(OUTPUT_DIR), "zip", root_dir=OUTPUT_DIR)
    print("\nTraining complete.")
    print(f"Metrics: {json.dumps(metrics, indent=2)}")
    print(f"Artifacts directory: {OUTPUT_DIR}")
    print(f"ZIP ready to download: {archive}")


main()
