import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from fastapi import FastAPI, HTTPException
MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
META_PATH = MODEL_PATH.with_name("metadata.json")
SEUIL = 0.5
state: dict = {}


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")
    anciennete_mois: int = Field(ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Oriental", "Centre", "Sud", "Nord"]
    charges_mensuelles: float = Field(ge=0, le=2000)
    data_go_mois: float = Field(ge=0, le=500)
    nb_appels_service_client: int = Field(ge=0, le=50)


class Prediction(BaseModel):
    probabilite: float
    classe: Literal[0, 1]
    version_modele: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    version = os.getenv("MODEL_VERSION", "inconnue")
    if META_PATH.exists():
        version = str(json.loads(META_PATH.read_text()).get("version", version))
    state["version"] = version
    yield
    state.clear()


app = FastAPI(title="Churn API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    X = pd.DataFrame([client.model_dump()])
    proba = float(state["model"].predict_proba(X)[0, 1])
    return Prediction(probabilite=proba, classe=int(proba >= SEUIL),
                      version_modele=state["version"])

@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(clients: list[Client]):
    if not 1 <= len(clients) <= 1000:
        raise HTTPException(
            status_code=422,
            detail="Le lot doit contenir entre 1 et 1000 clients.",
        )
    X = pd.DataFrame([c.model_dump() for c in clients])
    probas = state["model"].predict_proba(X)[:, 1]
    return [
        Prediction(probabilite=float(p), classe=int(p >= SEUIL),
                   version_modele=state["version"])
        for p in probas
    ]