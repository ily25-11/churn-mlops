from pathlib import Path

import pandas as pd

from src.pipeline import nettoyer
from src.schema import schema

RAW = Path("data/raw/clients.csv")
SORTIE = Path("data/prepared/clients_clean.csv")

df = pd.read_csv(RAW)
propre = nettoyer(df)
schema.validate(propre, lazy=True)   # lève une erreur si le contrat est violé

SORTIE.parent.mkdir(parents=True, exist_ok=True)
propre.to_csv(SORTIE, index=False)
print(f"{len(df)} lignes -> {len(propre)} lignes, écrit dans {SORTIE}")
