import logging
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
if str(PROJET) not in sys.path:
    sys.path.insert(0, str(PROJET))

RAW = PROJET / "data" / "raw" / "clients.csv"
STAGING = PROJET / "data" / "staging"
CLEAN = PROJET / "data" / "clean"

log = logging.getLogger(__name__)


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,                      # pas de rattrapage des jours passés
    default_args={
        "retries": 2,                   # 2 nouvelles tentatives par tâche
        "retry_delay": timedelta(seconds=10),
    },
    tags=["dataops", "churn"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        """Copie le lot brut dans la zone de travail et renvoie son chemin."""
        STAGING.mkdir(parents=True, exist_ok=True)
        if not RAW.exists():
            raise FileNotFoundError(f"Lot brut introuvable : {RAW}")
        destination = STAGING / "clients_brut.csv"
        shutil.copy(RAW, destination)
        log.info("Lot extrait : %s", destination)
        return str(destination)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        import pandas as pd
        from src.pipeline import nettoyer

        df = pd.read_csv(chemin_brut)
        propre = nettoyer(df)
        log.info("Nettoyage : %d lignes -> %d lignes", len(df), len(propre))
        sortie = STAGING / "clients_propre.csv"
        propre.to_csv(sortie, index=False)
        return str(sortie)

    @task
    def valider_donnees(chemin_propre: str) -> str:
        import pandas as pd
        import pandera.pandas as pa
        from src.schema import schema

        df = pd.read_csv(chemin_propre)
        try:
            schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as e:
            log.error("Contrat de données violé :\n%s",
                      e.failure_cases[["column", "check", "failure_case"]].to_string())
            raise ValueError("Lot refusé : le contrat de données est violé") from e
        log.info("Contrat respecté (%d lignes)", len(df))
        return chemin_propre

    @task
    def publier(chemin_valide: str) -> str:
        CLEAN.mkdir(parents=True, exist_ok=True)
        tmp = CLEAN / "clients_clean.csv.tmp"
        final = CLEAN / "clients_clean.csv"
        shutil.copy(chemin_valide, tmp)
        tmp.replace(final)              # remplacement atomique
        log.info("Lot publié : %s", final)
        return str(final)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
