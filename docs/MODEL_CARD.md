# Model Card — FraudeSentinel-XGBoost

## Modèle

- Nom MLflow : `FraudeSentinel-XGBoost`
- Alias actif : `production`
- Version validée : `3`
- Algorithme : XGBoost
- Entraînement : Kaggle GPU
- Format exporté : XGBoost JSON

## Dataset

Le modèle utilise le dataset public de fraude bancaire `creditcard.csv`.

Caractéristiques :

- transactions bancaires anonymisées ;
- variables `V1` à `V28` déjà transformées ;
- variable `Amount` ;
- variable `Time` ;
- cible `Class` :
  - `0` : transaction normale ;
  - `1` : transaction frauduleuse.

## Problème De Déséquilibre

Le dataset est très déséquilibré : les fraudes sont rares.

Conséquence :

- un modèle naïf peut avoir une accuracy élevée en prédisant presque toujours `normal` ;
- l’accuracy seule n’est donc pas une bonne métrique ;
- les métriques importantes sont plutôt `precision`, `recall`, `F1`, `AUC-ROC` et `Average Precision`.

## Préparation Des Données

Features utilisées par l’API et le modèle :

```text
Time
V1 ... V28
Amount
hour_of_day
day_of_week
Amount_scaled
```

Transformations :

- extraction de `hour_of_day` depuis `Time` ;
- extraction de `day_of_week` depuis `Time` ;
- standardisation de `Amount` via `Amount_scaled` ;
- sauvegarde de `amount_mean` et `amount_std` dans MLflow pour garantir la même transformation en production.

## Gestion Du Déséquilibre

Pendant l’entraînement Kaggle :

- SMOTE est utilisé pour rééquilibrer la classe fraude pendant l’apprentissage ;
- `scale_pos_weight` est aussi calculé pour aider XGBoost à tenir compte du déséquilibre ;
- le seuil de décision est optimisé après l’entraînement.

## Seuil Optimisé

Le seuil initial `0.5` donnait un recall élevé mais trop de fausses alertes.

Le script Kaggle teste les seuils de `0.05` à `0.95`, puis choisit le meilleur seuil selon cette règle :

```text
garder recall >= 0.80, puis maximiser precision
```

Seuil final validé :

```text
threshold = 0.95
```

## Métriques Validées

| Métrique | Valeur |
| --- | ---: |
| AUC-ROC | `0.9839` |
| Average Precision | `0.8447` |
| Precision | `0.4028` |
| Recall | `0.8673` |
| F1 | `0.5502` |
| Threshold | `0.95` |

## Interprétation

Avec le seuil optimisé :

- le modèle détecte environ `86.7%` des fraudes ;
- la précision monte à environ `40.3%` ;
- les fausses alertes sont réduites par rapport au seuil `0.5` ;
- le modèle reste volontairement sensible aux fraudes, ce qui est adapté à un cas de détection bancaire.

## Limites

- Le dataset est historique et anonymisé.
- Le modèle n’est pas connecté à un vrai système bancaire.
- Le seuil optimal dépend du coût métier des faux positifs et faux négatifs.
- Les performances doivent être réévaluées sur des données plus récentes avant usage réel.

## Artifacts

Les artifacts Kaggle attendus dans `models/production/` sont :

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

