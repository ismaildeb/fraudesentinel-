from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


def run_trainer() -> None:
    env = os.environ.copy()
    env.setdefault("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    env.setdefault("TRAIN_DATA_PATH", "/opt/airflow/data/creditcard.csv")
    env.setdefault("MLFLOW_EXPERIMENT_NAME", "fraud-detection")
    env.setdefault("MLFLOW_REGISTERED_MODEL_NAME", "FraudeSentinel-XGBoost")
    env.setdefault("MLFLOW_SET_ALIAS", "production")
    env.setdefault("SKIP_BASELINE", "true")

    subprocess.run(
        ["python", "/opt/airflow/ml/train.py"],
        check=True,
        env=env,
    )


default_args = {
    "owner": "fraudesentinel",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    dag_id="dag_retraining",
    description="Weekly retraining: creditcard.csv -> train -> log -> register -> set alias @production",
    default_args=default_args,
    start_date=datetime(2026, 4, 1),
    schedule_interval="@weekly",
    catchup=False,
    tags=["ml", "mlflow", "retraining"],
) as dag:
    retrain = PythonOperator(
        task_id="retrain_and_register",
        python_callable=run_trainer,
    )

    retrain

