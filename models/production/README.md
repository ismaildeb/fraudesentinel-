# Production Model Artifacts

This directory is intentionally versioned for the project demo.

It contains the validated Kaggle-trained production artifacts used by the local MLflow import workflow.

Expected files:

```text
fraudesentinel_xgboost.json
metadata.json
metrics.json
threshold_search.csv
confusion_matrix.png
roc_curve.png
precision_recall_curve.png
shap_summary.png
shap_top_features.csv
```

The active validated model is:

```text
FraudeSentinel-XGBoost@production
version: 3
threshold: 0.95
```

To import these artifacts into local MLflow:

```powershell
docker compose build trainer
docker compose run --rm trainer python import_kaggle_model.py
docker compose restart api
```

