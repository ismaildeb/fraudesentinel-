FROM apache/airflow:2.9.3-python3.10

USER root
RUN apt-get update \
  && apt-get install -y --no-install-recommends curl \
  && apt-get clean \
  && rm -rf /var/lib/apt/lists/*
USER airflow

# Minimal ML deps for DAGs that execute the local trainer script.
# Note: on some environments, `pip install xgboost` pulls very large optional NVIDIA deps.
# We install xgboost with `--no-deps` to keep the image CPU-only and lightweight.
RUN pip install --no-cache-dir \
  "numpy==1.26.4" \
  "mlflow==2.14.3" \
  "psycopg2-binary==2.9.9" \
  "pandas==2.2.2" \
  "scikit-learn==1.5.1" \
  "imbalanced-learn==0.12.3" \
  "matplotlib==3.9.1" \
  && pip install --no-cache-dir --no-deps "xgboost==2.1.0"
