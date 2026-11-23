"""Charge models:/churn-model@champion et prédit le churn de 3 clients."""

import mlflow
import mlflow.sklearn
import pandas as pd

from src.train import (
    DATA_PATH,
    ID_COL,
    TARGET,
    REGISTRY_NAME,
    TRACKING_URI,
)

# Configuration MLflow
mlflow.set_tracking_uri(TRACKING_URI)

# Chargement du modèle Champion
modele = mlflow.sklearn.load_model(
    f"models:/{REGISTRY_NAME}@champion"
)

# Chargement des données
df = pd.read_csv(DATA_PATH)

# Sélection de 3 clients
echantillon = df.sample(3, random_state=7)

# Préparation des variables explicatives
X = echantillon.drop(columns=[TARGET, ID_COL])

# Prédiction
res = echantillon[[ID_COL]].copy()
res["proba_churn"] = modele.predict_proba(X)[:, 1].round(3)
res["churn_reel"] = echantillon[TARGET].values

print("\n=== PREDICTIONS CHURN ===")
print(res.to_string(index=False))

