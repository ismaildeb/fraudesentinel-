# État Du Projet

## Validé

- Docker Desktop fonctionne après nettoyage du stockage.
- Les services principaux tournent :
  - Postgres ;
  - Kafka ;
  - Zookeeper ;
  - Kafdrop ;
  - MLflow ;
  - FastAPI ;
  - Streamlit Dashboard.
- Le modèle Kaggle est importé dans MLflow.
- Les artifacts `models/production/` sont conservés dans le dépôt pour faciliter la démo.
- L’API utilise le modèle `FraudeSentinel-XGBoost@production`.
- La version active du modèle est `3`.
- Le seuil actif est `0.95`.
- Le dashboard consomme Kafka et appelle l’API.
- Une vraie fraude injectée dans Kafka déclenche une alerte.
- Les métriques et SHAP sont visibles.
- Les scripts de vérification et de démo fonctionnent.

## Commandes Validées

Vérification globale :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\check_project.ps1
```

Démo :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_demo.ps1
```

## Résultat Actuel

```text
Project check passed. FraudeSentinel is ready for demo.
```

## Hors Périmètre Validé

Airflow, Spark, Hadoop et Hive sont présents dans le dépôt mais ne sont pas le cœur de la démo finale validée.

Ils peuvent être présentés comme extensions possibles, mais la partie stable du projet est :

```text
Kafka → Dashboard → API → MLflow → XGBoost
```
