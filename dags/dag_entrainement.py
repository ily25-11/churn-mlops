"""TP5 - DAG mlops_entrainement (déclenchement manuel), suite de dataops_preparation."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task

try:
    from airflow.sdk.exceptions import AirflowFailException
except ImportError:  # anciennes versions d'Airflow 3
    from airflow.exceptions import AirflowFailException

PROJET = Path(__file__).resolve().parents[1]
if str(PROJET) not in sys.path:
    sys.path.insert(0, str(PROJET))

SEUIL_AUC = 0.75
CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,                      # déclenché à la main
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["mlops", "churn"],
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> int:
        import pandas as pd
        import pandera.pandas as pa
        from src import train
        from src.schema import schema
        from mlflow.tracking import MlflowClient

        if not Path(train.DATA_PATH).exists():
            raise AirflowFailException(f"Fichier introuvable : {train.DATA_PATH}")
        df = pd.read_csv(train.DATA_PATH)
        try:
            schema.validate(df, lazy=True)          # contrat de données du TP4
        except pa.errors.SchemaErrors as e:
            raise AirflowFailException("Contrat de données violé") from e
        if df["churn"].nunique() < 2:
            raise AirflowFailException("Une seule classe dans la cible")

        # crée expérience + modèle du registre une seule fois (évite les courses en parallèle)
        train.init_mlflow()
        try:
            MlflowClient().create_registered_model(train.REGISTRY_NAME)
        except Exception:
            pass
        return len(df)

    @task
    def entrainer_modele(config: dict) -> dict:
        from src import train
        return train.entrainer(**config)            # {"run_id": ..., "auc": ...}

    @task
    def porte_qualite(resultats) -> float:
        meilleure = max(r["auc"] for r in resultats)
        print(f"Meilleure AUC = {meilleure:.4f} (seuil {SEUIL_AUC})")
        if meilleure < SEUIL_AUC:
            raise AirflowFailException(
                f"AUC {meilleure:.3f} < {SEUIL_AUC} : promotion refusée")
        return meilleure

    @task
    def promouvoir() -> dict:
        from src import promote
        return promote.promouvoir_meilleur()

    @task
    def exporter() -> str:
        from src import promote
        return promote.exporter_champion()

    verif = verifier_donnees()
    runs = entrainer_modele.expand(config=CONFIGS)
    verif >> runs
    porte_qualite(runs) >> promouvoir() >> exporter()


mlops_entrainement()
