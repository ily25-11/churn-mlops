"""TP5 - Entraînement + suivi MLflow (suite du pipeline DataOps du TP4)."""
import argparse
import hashlib
import os
import platform
import subprocess

import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "prepared", "clients_clean.csv")
TARGET = "churn"
ID_COL = "client_id"
TRACKING_URI = f"sqlite:///{BASE_DIR}/mlflow.db"
ARTIFACT_ROOT = f"file://{BASE_DIR}/mlartifacts"
EXPERIMENT = "churn-telecom"
REGISTRY_NAME = "churn-model"
SEED = 42


def init_mlflow():
    """Configure MLflow et crée l'expérience une seule fois (chemin absolu)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        try:
            mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
        except Exception:
            pass  # déjà créée par un autre run parallèle
    mlflow.set_experiment(EXPERIMENT)


def charger_donnees(path=DATA_PATH):
    """Retourne (X, y). Les données sont déjà nettoyées/validées par le TP4."""
    df = pd.read_csv(path)
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET, ID_COL])
    return X, y


def construire_pipeline(X, model, C, n_estimators, max_depth):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=SEED, n_jobs=-1)
    else:
        raise ValueError("model doit valoir 'logreg' ou 'rf'")
    return Pipeline([("prep", prep), ("clf", clf)])


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "inconnu"


def entrainer(data=DATA_PATH, model="logreg", C=1.0, n_estimators=200, max_depth=None):
    init_mlflow()
    X, y = charger_donnees(data)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipe = construire_pipeline(X, model, C, n_estimators, max_depth)
    run_name = f"{model}_C{C}" if model == "logreg" else f"{model}_n{n_estimators}_d{max_depth}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({"model": model, "C": C, "n_estimators": n_estimators,
                           "max_depth": max_depth, "test_size": 0.2, "seed": SEED})
        with open(data, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()   # = hash DVC du fichier
        mlflow.set_tags({
            "data_path": os.path.relpath(data, BASE_DIR),
            "data_md5": md5,
            "n_rows": len(X),
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
        })

        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)
        auc = roc_auc_score(y_te, proba)
        mlflow.log_metrics({"auc": auc,
                            "f1": f1_score(y_te, pred),
                            "accuracy": accuracy_score(y_te, pred)})

        mlflow.sklearn.log_model(pipe, artifact_path="model",
                                 signature=infer_signature(X_te, proba),
                                 input_example=X_te.head(3),
                                 serialization_format="cloudpickle",
                                 registered_model_name=REGISTRY_NAME)
        print(f"[{run_name}] AUC={auc:.4f}  run_id={run.info.run_id}")
        return {"run_id": run.info.run_id, "auc": float(auc)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--model", default="logreg", choices=["logreg", "rf"])
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--max_depth", type=int, default=None)
    a = ap.parse_args()
    entrainer(a.data, a.model, a.C, a.n_estimators, a.max_depth)
