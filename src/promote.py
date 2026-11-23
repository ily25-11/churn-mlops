"""TP5 - Registre : alias champion + export du modèle."""
import os

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.train import BASE_DIR, REGISTRY_NAME, TRACKING_URI

EXPORT_PATH = os.path.join(BASE_DIR, "model", "model.joblib")


def promouvoir_meilleur():
    """Donne l'alias 'champion' à la version ayant la meilleure AUC."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
    if not versions:
        raise RuntimeError("Aucune version dans le registre.")
    scores = {v.version: client.get_run(v.run_id).data.metrics["auc"] for v in versions}
    best = max(scores, key=scores.get)
    client.set_registered_model_alias(REGISTRY_NAME, "champion", best)
    print(f"champion -> version {best} (AUC={scores[best]:.4f})")
    return {"version": best, "auc": scores[best]}


def exporter_champion():
    """Sauvegarde le champion dans model/model.joblib."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(f"models:/{REGISTRY_NAME}@champion")
    os.makedirs(os.path.dirname(EXPORT_PATH), exist_ok=True)
    joblib.dump(model, EXPORT_PATH)
    print(f"modèle exporté : {EXPORT_PATH}")
    return EXPORT_PATH


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
