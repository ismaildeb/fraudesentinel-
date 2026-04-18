# FraudeSentinel

FraudeSentinel est une plateforme locale de détection de fraude bancaire en quasi temps réel.

Le cœur validé du projet est :

```text
Kafka → Dashboard Streamlit → API FastAPI → MLflow Model Registry → XGBoost
```

## État Actuel

- Modèle production : `FraudeSentinel-XGBoost`
- Version MLflow active : `3`
- Alias MLflow : `production`
- Seuil de décision optimisé : `0.95`
- Entraînement : Kaggle GPU
- API : opérationnelle
- Dashboard : opérationnel
- Kafka : opérationnel

Métriques du modèle production :

| Métrique | Valeur |
| --- | ---: |
| AUC-ROC | `0.9839` |
| Average Precision | `0.8447` |
| Precision | `0.4028` |
| Recall | `0.8673` |
| F1 | `0.5502` |
| Threshold | `0.95` |

Le seuil `0.95` a été choisi automatiquement pour réduire les fausses alertes tout en gardant un recall supérieur à `80%`.

## URLs Locales

| Service | URL |
| --- | --- |
| Dashboard Streamlit | http://127.0.0.1:8501 |
| API FastAPI | http://127.0.0.1:8000 |
| API Health | http://127.0.0.1:8000/health |
| API Metrics | http://127.0.0.1:8000/metrics |
| MLflow | http://127.0.0.1:5000 |
| Kafdrop | http://127.0.0.1:9000 |

## Lancement Rapide

Depuis la racine du projet :

```powershell
docker compose up -d postgres zookeeper kafka kafdrop mlflow api dashboard
```

Vérifier l’API :

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/metrics
```

Résultat attendu pour `/health` :

```json
{
  "status": "ok",
  "model_uri": "models:/FraudeSentinel-XGBoost@production",
  "model_version": "3",
  "threshold": 0.95
}
```

## Démo Live

Le script `scripts/run_demo.ps1` injecte des transactions Kafka puis ajoute une vraie fraude de démonstration.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_demo.ps1
```

Dans le dashboard :

1. Ouvrir http://127.0.0.1:8501
2. Désactiver `Replay from beginning` pour voir les nouveaux messages.
3. Cliquer `Fetch now`.
4. Vérifier que l’alerte apparaît dans `Recent alerts`.

## Vidéo De Démonstration

La vidéo de démonstration est disponible dans :

```text
docs/demo/fraudesentinel-demo.mp4
```

Elle est versionnée avec Git LFS car sa taille est d’environ `136 MB`, donc trop grande pour un commit GitHub classique.

## Entraînement Kaggle

Le notebook/script Kaggle se trouve ici :

```text
notebooks/kaggle_training.py
```

Workflow :

1. Uploader le dataset `creditcard.csv` sur Kaggle.
2. Copier le contenu de `notebooks/kaggle_training.py` dans un notebook Kaggle.
3. Lancer l’entraînement.
4. Télécharger `fraudesentinel_artifacts.zip`.
5. Extraire le ZIP dans `models/production/`.
6. Importer dans MLflow :

```powershell
docker compose build trainer
docker compose run --rm trainer python import_kaggle_model.py
docker compose restart api
```

## Structure Principale

| Dossier | Rôle |
| --- | --- |
| `api/` | API FastAPI de prédiction et métriques |
| `dashboard/` | Dashboard Streamlit Kafka → API → alertes |
| `producer/` | Producteur Kafka depuis `creditcard.csv` |
| `ml/` | Entraînement local et import modèle Kaggle vers MLflow |
| `models/production/` | Artifacts du modèle Kaggle exporté, versionnés pour la démo |
| `notebooks/` | Script Kaggle et documentation entraînement |
| `infra/` | Images Docker Kafka, Spark, Hadoop, Airflow, Hive |
| `airflow/` | DAGs monitoring/retraining |
| `spark/` | Jobs Spark streaming/feature engineering |

## Documentation

| Document | Contenu |
| --- | --- |
| `docs/ARCHITECTURE.md` | Architecture validée et flux Kafka → API → MLflow → Dashboard |
| `docs/MODEL_CARD.md` | Dataset, modèle, seuil, métriques, limites |
| `docs/DEMO_GUIDE.md` | Déroulé de démonstration reproductible |
| `docs/PROJECT_STATUS.md` | État actuel réel du projet |
| `docs/demo/README.md` | Note de publication pour la vidéo de démonstration |

## Notes Importantes

- Le dataset est déséquilibré : les fraudes sont très rares.
- La priorité métier est de garder un bon recall sans exploser les fausses alertes.
- Le seuil optimisé `0.95` améliore la precision d’environ `12.6%` à `40.3%` tout en gardant un recall autour de `86.7%`.
- Les artifacts `models/production/` sont volontairement publiés pour rendre la démo reproductible après clonage.
- Hive et Airflow sont présents dans le projet, mais la chaîne validée actuellement est Kafka → API → Dashboard → MLflow.

