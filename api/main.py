import os
from functools import lru_cache
from typing import Any, Dict, Optional

import mlflow
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from predict import build_feature_frame


MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "FraudeSentinel-XGBoost")
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "production")
DEFAULT_THRESHOLD = float(os.getenv("PREDICT_THRESHOLD", "0.5"))


class TransactionInput(BaseModel):
    Time: float
    Amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    transaction_id: Optional[str] = Field(default=None)


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    score: float
    label: int
    shap_values: Dict[str, float]
    base_value: float
    model: str
    model_version: str
    run_id: str
    threshold: float


def _extract_score(pred: Any) -> float:
    arr = np.asarray(pred)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return float(arr[0, 1])
    return float(arr.reshape(-1)[0])


def _sigmoid(x: float) -> float:
    # Numerically stable sigmoid
    if x >= 0:
        z = float(np.exp(-x))
        return 1.0 / (1.0 + z)
    z = float(np.exp(x))
    return z / (1.0 + z)


@lru_cache(maxsize=1)
def get_model_bundle() -> Dict[str, Any]:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    run = client.get_run(mv.run_id)

    params = run.data.params
    if "amount_mean" not in params or "amount_std" not in params:
        raise RuntimeError(
            "Missing preprocessing params in MLflow run. Re-run trainer after code update "
            "to log amount_mean/amount_std."
        )

    amount_mean = float(params["amount_mean"])
    amount_std = float(params["amount_std"])
    threshold = float(params.get("threshold", DEFAULT_THRESHOLD))

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.pyfunc.load_model(model_uri)
    xgb_model = mlflow.xgboost.load_model(model_uri)

    return {
        "model": model,
        "xgb_model": xgb_model,
        "amount_mean": amount_mean,
        "amount_std": amount_std,
        "threshold": threshold,
        "model_name": MODEL_NAME,
        "model_version": str(mv.version),
        "run_id": mv.run_id,
        "model_uri": model_uri,
    }


app = FastAPI(title="FraudeSentinel API", version="0.2.0")


@app.get("/health")
def health() -> Dict[str, Any]:
    try:
        b = get_model_bundle()
        return {
            "status": "ok",
            "model_uri": b["model_uri"],
            "model_version": b["model_version"],
            "threshold": b["threshold"],
        }
    except Exception as e:  # noqa: BLE001
        return {"status": "degraded", "error": str(e)}


@app.post("/predict", response_model=PredictResponse)
def predict(tx: TransactionInput) -> PredictResponse:
    try:
        b = get_model_bundle()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Model not ready: {e}") from e

    payload = tx.model_dump()
    payload.pop("transaction_id", None)

    df = build_feature_frame(payload, amount_mean=b["amount_mean"], amount_std=b["amount_std"])

    # XGBoost native contributions are SHAP values (+bias) for tree models.
    xgb_model = b["xgb_model"]
    booster = xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else xgb_model
    dmat = xgb.DMatrix(df, feature_names=list(df.columns))
    contribs = booster.predict(dmat, pred_contribs=True)
    contrib_row = np.asarray(contribs)[0]
    base_value = float(contrib_row[-1])
    shap_values = {name: float(val) for name, val in zip(df.columns, contrib_row[:-1])}
    margin = float(contrib_row.sum())
    score = _sigmoid(margin)
    label = int(score >= b["threshold"])

    return PredictResponse(
        score=score,
        label=label,
        shap_values=shap_values,
        base_value=base_value,
        model=b["model_name"],
        model_version=b["model_version"],
        run_id=b["run_id"],
        threshold=b["threshold"],
    )


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    client = MlflowClient(tracking_uri=tracking_uri)

    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    run = client.get_run(mv.run_id)
    return {
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "metrics": run.data.metrics,
        "params": run.data.params,
    }
