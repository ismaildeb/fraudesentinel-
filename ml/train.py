import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_of_day"] = np.floor((df["Time"] / 3600.0) % 24.0).astype(int)
    df["day_of_week"] = np.floor((df["Time"] / 86400.0) % 7.0).astype(int)
    return df


def plot_confusion(cm: np.ndarray, title: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111)
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "auc_roc": float(roc_auc_score(y_true, y_score)),
        "avg_precision": float(average_precision_score(y_true, y_score)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred)),
    }


def main() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")
    mlflow.set_experiment(experiment_name)

    skip_baseline = os.getenv("SKIP_BASELINE", "false").lower() in {"1", "true", "yes", "y"}

    data_path = Path(os.getenv("TRAIN_DATA_PATH", "/data/creditcard.csv"))
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Mount ./data/creditcard.csv into the container."
        )

    print(f"[trainer] Tracking URI: {tracking_uri}", flush=True)
    print(f"[trainer] Experiment: {experiment_name}", flush=True)
    print(f"[trainer] Loading dataset: {data_path}", flush=True)
    df = pd.read_csv(data_path)
    df = add_time_features(df)

    y = df["Class"].astype(int).to_numpy()
    X = df.drop(columns=["Class"])

    print("[trainer] Split train/test...", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Compute Amount normalization stats on train set (before normalization).
    amount_mean = float(X_train["Amount"].mean())
    # Use population std (ddof=0) for stable inference consistency.
    amount_std = float(X_train["Amount"].std(ddof=0))
    safe_std = amount_std if amount_std != 0.0 else 1.0

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["Amount_scaled"] = (X_train["Amount"] - amount_mean) / safe_std
    X_test["Amount_scaled"] = (X_test["Amount"] - amount_mean) / safe_std

    if not skip_baseline:
        # Baseline: Logistic Regression (class_weight balanced)
        print("[trainer] Run: baseline-logreg", flush=True)
        with mlflow.start_run(run_name="baseline-logreg") as run:
            # Scale all features for faster convergence in the baseline model.
            lr_scaler = StandardScaler()
            X_train_lr = lr_scaler.fit_transform(X_train)
            X_test_lr = lr_scaler.transform(X_test)

            model = LogisticRegression(
                solver="saga",
                max_iter=5000,
                class_weight="balanced",
                n_jobs=-1,
            )
            model.fit(X_train_lr, y_train)

            y_score = model.predict_proba(X_test_lr)[:, 1]
            y_pred = (y_score >= 0.5).astype(int)
            metrics = eval_metrics(y_test, y_score, y_pred)

            cm = confusion_matrix(y_test, y_pred)
            out = Path("artifacts")
            out.mkdir(exist_ok=True)
            cm_path = out / "confusion_matrix_logreg.png"
            plot_confusion(cm, "Confusion Matrix (LogReg)", cm_path)

            mlflow.log_params(
                {
                    "model_type": "logreg",
                    "solver": "saga",
                    "max_iter": 5000,
                    "threshold": 0.5,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(cm_path))
            mlflow.sklearn.log_model(model, artifact_path="model")
    else:
        print("[trainer] SKIP_BASELINE=true -> skipping baseline-logreg", flush=True)

    # Final: XGBoost with SMOTE
    registered_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "FraudeSentinel-XGBoost")

    print("[trainer] Run: xgboost-smote", flush=True)
    with mlflow.start_run(run_name="xgboost-smote") as run:
        neg = float((y_train == 0).sum())
        pos = float((y_train == 1).sum())
        scale_pos_weight = (neg / max(pos, 1.0)) if pos > 0 else 1.0

        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)

        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_weight=1.0,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="auc",
            n_jobs=-1,
            random_state=42,
        )
        xgb.fit(X_res, y_res)

        y_score = xgb.predict_proba(X_test)[:, 1]
        y_pred = (y_score >= 0.5).astype(int)
        metrics = eval_metrics(y_test, y_score, y_pred)

        cm = confusion_matrix(y_test, y_pred)
        out = Path("artifacts")
        out.mkdir(exist_ok=True)
        cm_path = out / "confusion_matrix_xgb.png"
        plot_confusion(cm, "Confusion Matrix (XGBoost)", cm_path)

        mlflow.log_params(
            {
                "model_type": "xgboost",
                "threshold": 0.5,
                "smote": True,
                "scale_pos_weight": scale_pos_weight,
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "amount_mean": amount_mean,
                "amount_std": amount_std,
                "skip_baseline": skip_baseline,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(cm_path))
        mlflow.xgboost.log_model(xgb, artifact_path="model")

        # Register model in the Model Registry
        model_uri = f"runs:/{run.info.run_id}/model"
        result = mlflow.register_model(model_uri=model_uri, name=registered_name)
        print(
            f"[trainer] Registered model={registered_name} version={result.version} run_id={run.info.run_id}",
            flush=True,
        )

        client = MlflowClient()
        set_alias = os.getenv("MLFLOW_SET_ALIAS", "").strip()
        if set_alias:
            try:
                client.set_registered_model_alias(
                    name=registered_name, alias=set_alias, version=str(result.version)
                )
                print(
                    f"[trainer] Set alias @{set_alias} -> {registered_name} v{result.version}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[trainer] WARN: failed to set alias @{set_alias}: {e}", flush=True)

        client.update_model_version(
            name=registered_name,
            version=result.version,
            description="XGBoost + SMOTE trained from creditcard.csv",
        )

        # Optional: auto-promote if asked
        if os.getenv("MLFLOW_PROMOTE_TO_PROD", "false").lower() in {"1", "true", "yes"}:
            client.transition_model_version_stage(
                name=registered_name,
                version=result.version,
                stage="Production",
                archive_existing_versions=True,
            )
            print(f"[trainer] Promoted to Production: {registered_name} v{result.version}", flush=True)

        # Log small metadata file for traceability
        meta = {
            "experiment": experiment_name,
            "registered_model": registered_name,
            "model_version": result.version,
            "tracking_uri": tracking_uri,
        }
        meta_path = out / "mlflow_registration.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(meta_path))

    print("[trainer] Done", flush=True)


if __name__ == "__main__":
    main()
