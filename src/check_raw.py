import pandas as pd
import pandera.pandas as pa

from src.schema import schema

df = pd.read_csv("data/raw/clients.csv")
try:
    schema.validate(df, lazy=True)
    print("Contrat respecté")
except pa.errors.SchemaErrors as e:
    cas = e.failure_cases[["column", "check", "failure_case"]]
    print("Règles violées :\n")
    print(cas.groupby(["column", "check"]).size().rename("nb_violations"))
