"""TP5 - Q5 : consommer le champion via son alias. Lancer : python -m src.consommer"""
import mlflow
import mlflow.sklearn

from src.train import ID_COL, REGISTRY_NAME, TRACKING_URI, DATA_PATH, charger_donnees
import pandas as pd

mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(f"models:/{REGISTRY_NAME}@champion")

ids = pd.read_csv(DATA_PATH)[ID_COL]
X, y = charger_donnees()
clients = X.sample(3, random_state=1)
proba = model.predict_proba(clients)[:, 1]
for idx, p in zip(clients.index, proba):
    print(f"{ids.loc[idx]} | churn réel = {y.loc[idx]} | P(churn) = {p:.3f}")
