# Guide De Démonstration

Ce guide décrit uniquement la démo validée du projet.

## Préparation

Vérifier que Docker Desktop est lancé.

Depuis la racine du projet :

```powershell
docker compose up -d postgres zookeeper kafka kafdrop mlflow api dashboard
```

Puis vérifier l’état global :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\check_project.ps1
```

Résultat attendu :

```text
Project check passed. FraudeSentinel is ready for demo.
```

## URLs À Ouvrir

| Interface | URL |
| --- | --- |
| Dashboard | http://127.0.0.1:8501 |
| MLflow | http://127.0.0.1:5000 |
| Kafdrop | http://127.0.0.1:9000 |
| API Health | http://127.0.0.1:8000/health |
| API Metrics | http://127.0.0.1:8000/metrics |

## Scénario De Démo

1. Ouvrir MLflow.
2. Montrer le modèle `FraudeSentinel-XGBoost`.
3. Montrer que l’alias `production` pointe vers la version `3`.
4. Ouvrir `/metrics`.
5. Expliquer les métriques principales :
   - `AUC-ROC` ;
   - `Average Precision` ;
   - `Precision` ;
   - `Recall` ;
   - `F1` ;
   - `Threshold`.
6. Ouvrir le dashboard Streamlit.
7. Lancer la démo :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run_demo.ps1
```

8. Dans le dashboard :
   - désactiver `Replay from beginning` ;
   - cliquer `Fetch now`.
9. Montrer :
   - le score de fraude ;
   - l’alerte ;
   - le seuil `0.95` ;
   - les métriques ;
   - les explications SHAP.

## Message À Expliquer

La démo montre une chaîne complète :

```text
Transaction Kafka → Dashboard → API → Modèle MLflow → Score → Alerte
```

Le modèle ne se contente pas de prédire une classe. Il retourne aussi :

- un score de fraude ;
- le seuil utilisé ;
- la version du modèle ;
- les valeurs SHAP pour expliquer la prédiction.

## Commandes Utiles

Vérifier l’API :

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/metrics
```

Vérifier l’offset Kafka :

```powershell
docker exec fraudesentinel-kafka-1 kafka-run-class kafka.tools.GetOffsetShell --broker-list localhost:9092 --topic transactions --time -1
```

Rejouer une démo :

```powershell
.\scripts\run_demo.ps1
```

## Points À Mentionner

- Le dataset est très déséquilibré.
- Le seuil `0.95` a été choisi pour réduire les faux positifs.
- Le recall reste élevé, ce qui est important en détection de fraude.
- MLflow permet de gérer la version production du modèle.
- Le dashboard permet de visualiser les alertes et les explications.

