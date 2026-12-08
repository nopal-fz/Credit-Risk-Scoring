import json

import pytest
from fastapi.testclient import TestClient


def test_training_finds_signal(trained):
    m = trained["summary"]["metrics"]
    # the fixture plants a real risk factor; a broken join or label leak would show up here
    assert 0.65 < m["lightgbm"]["test"]["auc"] < 0.95
    assert 0.65 < m["scorecard"]["test"]["auc"] < 0.95
    for f in ("lgbm.txt", "scorecard.json", "meta.json", "sample_applicants.parquet"):
        assert (trained["models"] / f).exists()
    assert (trained["reports"] / "report.md").exists()
    assert len(list((trained["reports"] / "figures").glob("*.png"))) == 4


def test_gender_not_a_model_input(trained):
    meta = json.loads((trained["models"] / "meta.json").read_text())
    assert "CODE_GENDER" not in meta["features"]
    assert "TARGET" not in meta["features"]


@pytest.fixture()
def client(trained, monkeypatch):
    import api.main as main
    monkeypatch.setattr(main, "MODEL_DIR", str(trained["models"]))
    main.get_scorer.cache_clear()
    return TestClient(main.app)


def test_score_sample_applicant(client):
    ids = client.get("/applicants").json()
    assert ids
    r = client.get(f"/applicants/{ids[0]}")
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["probability_of_default"] < 1
    assert body["decision"] in ("approve", "refuse")
    assert all(reason["impact"] > 0 for reason in body["risk_reasons"])


def test_score_partial_features_and_monotonic_score(client):
    safe = client.post("/score", json={"features": {"EXT_SOURCE_2": 0.9, "EXT_SOURCE_3": 0.9}}).json()
    risky = client.post("/score", json={"features": {"EXT_SOURCE_2": 0.05, "EXT_SOURCE_3": 0.05}}).json()
    assert risky["probability_of_default"] > safe["probability_of_default"]
    assert risky["score"] < safe["score"]


def test_unknown_feature_rejected(client):
    r = client.post("/score", json={"features": {"NOT_A_FEATURE": 1}})
    assert r.status_code == 422


def test_scorecard_coefficients_all_negative(trained):
    sc = json.loads((trained["models"] / "scorecard.json").read_text())
    assert sc["features"]
    assert all(c < 0 for c in sc["coef"].values())
