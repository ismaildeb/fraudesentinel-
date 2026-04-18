# Kaggle Training Workflow

Use Kaggle only for the heavy model training step.

## In Kaggle

1. Create a new Kaggle notebook.
2. Add the dataset that contains `creditcard.csv`.
3. Copy the content of `notebooks/kaggle_training.py` into a notebook cell.
4. Run the cell.
5. Download `/kaggle/working/fraudesentinel_artifacts.zip`.

The ZIP contains:

- `fraudesentinel_xgboost.json`
- `metadata.json`
- `metrics.json`
- `confusion_matrix.png`
- `roc_curve.png`
- `precision_recall_curve.png`
- `shap_summary.png`
- `shap_top_features.csv`
- `threshold_search.csv`

The training script chooses a decision threshold automatically. It tries to keep recall at least `0.80`, then picks the threshold with the best precision. This helps reduce false alerts without making the model too blind to fraud.

## Back Locally

Extract the ZIP into:

```text
models/production/
```

Then import the Kaggle model into local MLflow:

```powershell
docker compose build trainer
docker compose run --rm trainer python import_kaggle_model.py
docker compose up -d --build api
curl.exe http://127.0.0.1:8000/health
```

Expected API status:

```json
{"status":"ok","model_uri":"models:/FraudeSentinel-XGBoost@production","model_version":"..."}
```
