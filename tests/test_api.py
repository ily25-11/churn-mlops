from fastapi.testclient import TestClient
from src.app import app

OK = {
    "anciennete_mois": 2,
    "contrat": "Mensuel",
    "forfait": "Prepaye",
    "region": "Oriental",
    "charges_mensuelles": 80.0,
    "data_go_mois": 10.0,
    "nb_appels_service_client": 5,
}

def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_proba_dans_0_1():
    with TestClient(app) as c:
        p = c.post("/predict", json=OK).json()["probabilite"]
        assert 0 <= p <= 1


def test_client_a_risque():
    with TestClient(app) as c:
        assert c.post("/predict", json=OK).json()["classe"] == 0


def test_contrat_inconnu_422():
    with TestClient(app) as c:
        assert c.post("/predict", json={**OK, "contrat": "Inconnu"}).status_code == 422