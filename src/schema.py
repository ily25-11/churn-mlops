import pandera.pandas as pa

schema = pa.DataFrameSchema(
    {
        "client_id": pa.Column(str, unique=True, nullable=False),
        "anciennete_mois": pa.Column(int, pa.Check.ge(0), nullable=False, coerce=True),
        "contrat": pa.Column(
            str, pa.Check.isin(["Mensuel", "Annuel", "Biennal"]), nullable=False
        ),
        "forfait": pa.Column(
            str, pa.Check.isin(["Prepaye", "Postpaye", "Pro"]), nullable=False
        ),
        "region": pa.Column(
            str, pa.Check.isin(["Oriental", "Centre", "Sud", "Nord"]), nullable=False
        ),
        "charges_mensuelles": pa.Column(
            float, pa.Check.ge(0), nullable=False, coerce=True
        ),
        "data_go_mois": pa.Column(float, pa.Check.ge(0), nullable=False, coerce=True),
        "nb_appels_service_client": pa.Column(
            int, pa.Check.ge(0), nullable=False, coerce=True
        ),
        "churn": pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=True,  # aucune colonne en trop
)
