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
        assert c.post("/predict", json=OK).json()["classe"] == 1


def test_contrat_inconnu_422():
    with TestClient(app) as c:
        assert c.post("/predict", json={**OK, "contrat": "Inconnu"}).status_code == 422

def test_batch_deux_clients():
    with TestClient(app) as c:
        r = c.post("/predict_batch", json=[OK, {**OK, "anciennete_mois": 60, "contrat": "Biennal"}])
        assert r.status_code == 200
        res = r.json()
        assert len(res) == 2
        assert all(0 <= x["probabilite"] <= 1 for x in res)


def test_batch_vide_422():
    with TestClient(app) as c:
        assert c.post("/predict_batch", json=[]).status_code == 422


def test_batch_client_invalide_422():
    with TestClient(app) as c:
        assert c.post("/predict_batch", json=[OK, {**OK, "contrat": "Inconnu"}]).status_code == 422
