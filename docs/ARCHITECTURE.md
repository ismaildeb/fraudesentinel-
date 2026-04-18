# Architecture FraudeSentinel

## Objectif

FraudeSentinel détecte les transactions bancaires suspectes dans un flux quasi temps réel.

L’objectif validé du projet est de montrer une chaîne complète :

```text
Dataset → Kafka → Dashboard Streamlit → API FastAPI → MLflow Model Registry → XGBoost
```

## Composants Validés

| Composant | Rôle |
| --- | --- |
| Kafka | Transporte les transactions sous forme d’événements |
| Producer | Lit `creditcard.csv` et publie les transactions dans Kafka |
| FastAPI | Expose `/predict`, `/health` et `/metrics` |
| MLflow | Stocke le modèle de production et ses métriques |
| XGBoost | Modèle de classification fraude / non fraude |
| Streamlit | Dashboard de suivi, scores, alertes et SHAP |
| Kafdrop | Interface de contrôle du topic Kafka |
| Postgres | Backend de MLflow et services associés |

## Flux De Données

1. Le producteur lit des lignes du dataset `creditcard.csv`.
2. Chaque ligne est envoyée dans Kafka sur le topic `transactions`.
3. Le dashboard Streamlit consomme les messages Kafka.
4. Pour chaque transaction, le dashboard appelle l’API `/predict`.
5. L’API récupère le modèle `FraudeSentinel-XGBoost@production` depuis MLflow.
6. Le modèle calcule un score de fraude entre `0` et `1`.
7. Si le score est supérieur ou égal au seuil `0.95`, la transaction est marquée comme fraude.
8. Le dashboard affiche le score, l’alerte et les explications SHAP.

## Endpoints API

| Endpoint | Rôle |
| --- | --- |
| `GET /health` | Vérifie que l’API charge bien le modèle production |
| `GET /metrics` | Retourne les métriques et paramètres du modèle actif |
| `POST /predict` | Prédit le risque de fraude d’une transaction |

## Services Docker Principaux

```text
postgres
zookeeper
kafka
kafdrop
mlflow
api
dashboard
producer
trainer
```

## Parties Présentes Mais Secondaires

Le projet contient aussi des briques Airflow, Spark, Hadoop et Hive. Elles sont présentes dans l’architecture globale, mais la chaîne validée et prête pour démonstration est :

```text
Kafka → Dashboard → API → MLflow → XGBoost
```

## URLs Locales

| Service | URL |
| --- | --- |
| Dashboard | http://127.0.0.1:8501 |
| API | http://127.0.0.1:8000 |
| MLflow | http://127.0.0.1:5000 |
| Kafdrop | http://127.0.0.1:9000 |

