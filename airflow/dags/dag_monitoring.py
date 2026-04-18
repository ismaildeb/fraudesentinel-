from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator
from mlflow.tracking import MlflowClient


def check_f1_drop() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    model_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "FraudeSentinel-XGBoost")
    alias = os.getenv("MLFLOW_MODEL_ALIAS", "production")
    max_drop_pct = float(os.getenv("F1_DROP_PCT", "0.05"))

    client = MlflowClient(tracking_uri=tracking_uri)

    mv_prod = client.get_model_version_by_alias(model_name, alias)
    run_prod = client.get_run(mv_prod.run_id)
    f1_prod = float(run_prod.data.metrics.get("f1", 0.0))

    versions = sorted(
        [mv for mv in client.search_model_versions(f"name='{model_name}'")],
        key=lambda mv: int(mv.version),
    )
    previous = None
    for mv in versions:
        if int(mv.version) == int(mv_prod.version) - 1:
            previous = mv
            break

    if previous is None:
        # No previous version to compare against (first model).
        return

    run_prev = client.get_run(previous.run_id)
    f1_prev = float(run_prev.data.metrics.get("f1", 0.0))
    if f1_prev <= 0:
        return

    drop_pct = (f1_prev - f1_prod) / f1_prev
    if drop_pct > max_drop_pct:
        raise AirflowException(
            f"F1 drop detected: previous={f1_prev:.4f} production={f1_prod:.4f} drop={drop_pct*100:.2f}% "
            f"(threshold={max_drop_pct*100:.2f}%)."
        )


default_args = {
    "owner": "fraudesentinel",
    "depends_on_past": False,
    "retries": 0,
}


with DAG(
    dag_id="dag_monitoring",
    description="Daily monitoring: compare production F1 vs previous version and alert if drop > 5%.",
    default_args=default_args,
    start_date=datetime(2026, 4, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["ml", "monitoring"],
) as dag:
    f1_drift = PythonOperator(
        task_id="check_f1_drop",
        python_callable=check_f1_drop,
    )

    f1_drift

