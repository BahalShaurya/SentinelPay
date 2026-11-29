"""The FastAPI service. Needs the serving artifacts in models/ (skips otherwise)."""
import numpy as np
import pandas as pd
import pytest
from conftest import needs_data, needs_model

GOOD = {"step": 340, "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "oldbalanceDest": 0.0}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        yield c


@needs_model
def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and len(body["model_version"]) == 12


@needs_model
def test_score_response_shape(client):
    body = client.post("/score", json=GOOD).json()
    assert 0 <= body["probability"] <= 1
    assert body["decision"] in {"approve", "review", "block"}
    assert len(body["drivers"]) == 3
    assert (body["explanation"] is None) == (body["decision"] == "approve")


@needs_model
@pytest.mark.parametrize("bad", [
    {**GOOD, "newbalanceOrig": 0.0},     # post-payment balance: leaks the outcome
    {**GOOD, "newbalanceDest": 181.0},
    {**GOOD, "amount": -5.0},
    {**GOOD, "amount": 0.0},
    {**GOOD, "type": "PAYMENT"},         # model never trained on this type
    {k: v for k, v in GOOD.items() if k != "oldbalanceOrg"},
])
def test_invalid_input_rejected(client, bad):
    assert client.post("/score", json=bad).status_code == 422


@needs_data
def test_no_training_serving_skew(client):
    """API probabilities must match the batch pipeline on real test-period rows."""
    from data_io import load_filtered
    from features import add_features
    from policy import Policy
    from scoring import Scorer

    raw = load_filtered()
    raw = raw[(raw["step"] > 336) & (raw["step"] <= 408)]
    sample = pd.concat([raw[raw["isFraud"] == 1].sample(20, random_state=0),
                        raw[raw["isFraud"] == 0].sample(80, random_state=0)])
    batch_p = Scorer.load().probability(add_features(sample))
    batch_d = Policy.load().decide(batch_p)
    api = [client.post("/score", json={"step": int(r.step), "type": str(r.type), "amount": float(r.amount),
                                       "oldbalanceOrg": float(r.oldbalanceOrg),
                                       "oldbalanceDest": float(r.oldbalanceDest)}).json()
           for r in sample.itertuples()]
    assert np.abs(np.array([a["probability"] for a in api]) - batch_p).max() < 1e-6  # API rounds to 6 d.p.
    assert [a["decision"] for a in api] == batch_d.tolist()


@needs_model
def test_shap_drivers_add_up_to_the_score():
    """Drivers must explain the SAME trees that score (early-stopping regression test)."""
    from scipy.special import logit

    from conftest import raw_rows
    from explain import Explainer
    from features import add_features
    from scoring import Scorer

    scorer = Scorer.load()
    f = add_features(raw_rows([{}, {"amount": 9e6, "oldbalanceOrg": 9e6, "oldbalanceDest": 0.0, "step": 4}]))
    total = Explainer(scorer).contributions(f).sum(axis=1).to_numpy()
    assert np.abs(total - logit(scorer.probability(f))).max() < 1e-2
