import json
import os
from pathlib import Path

import mlflow
import mlflow.xgboost
import xgboost as xgb
from mlflow.tracking import MlflowClient


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    artifact_dir = Path(os.getenv("MODEL_ARTIFACT_DIR", "/models/production"))
    model_path = artifact_dir / "fraudesentinel_xgboost.json"
    metadata_path = artifact_dir / "metadata.json"
    metrics_path = artifact_dir / "metrics.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")
    registered_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "FraudeSentinel-XGBoost")
    alias = os.getenv("MLFLOW_SET_ALIAS", "production")

    metadata = read_json(metadata_path)
    metrics = read_json(metrics_path)
    preprocessing = metadata.get("preprocessing", {})
    training = metadata.get("training", {})

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    model = xgb.XGBClassifier()
    model.load_model(model_path)

    with mlflow.start_run(run_name="kaggle-xgboost-import") as run:
        mlflow.log_params(
            {
                "model_type": "xgboost",
                "source": "kaggle",
                "threshold": preprocessing.get("threshold", 0.5),
                "threshold_strategy": preprocessing.get("threshold_strategy", "fixed_0.5"),
                "amount_mean": preprocessing["amount_mean"],
                "amount_std": preprocessing["amount_std"],
                "scale_pos_weight": training.get("scale_pos_weight"),
                "device": training.get("device"),
            }
        )
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        mlflow.log_artifacts(str(artifact_dir), artifact_path="kaggle_artifacts")
        mlflow.xgboost.log_model(model, artifact_path="model")

        model_uri = f"runs:/{run.info.run_id}/model"
        result = mlflow.register_model(model_uri=model_uri, name=registered_name)

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(registered_name, alias, str(result.version))
    client.update_model_version(
        name=registered_name,
        version=result.version,
        description="XGBoost + SMOTE imported from Kaggle training artifacts",
    )

    print(
        f"Imported {registered_name} version={result.version} alias=@{alias} run_id={run.info.run_id}",
        flush=True,
    )


if __name__ == "__main__":
    main()
