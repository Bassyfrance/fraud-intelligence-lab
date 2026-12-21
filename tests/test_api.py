"""API acceptance tests on artificial transactions only."""

import json
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.prediction import EXPECTED_MODEL_SHA256, FROZEN_THRESHOLD, PROJECT_ROOT


@pytest.fixture
def client():
    with TestClient(create_app()) as http:
        yield http


def test_health_info_and_schema(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["model_verified_at_startup"] is True
    info = client.get("/v1/model-info").json()
    assert info["model_sha256"] == EXPECTED_MODEL_SHA256
    assert info["threshold"] == FROZEN_THRESHOLD
    assert info["score_calibrated"] is False
    assert client.get("/docs").status_code == 200
    assert "/v1/predict-batch" in client.get("/openapi.json").json()["paths"]


def test_exact_fixture_equivalence(client):
    fixture = pd.read_csv(
        PROJECT_ROOT / "tests/synthetic_inference_fixture.csv", float_precision="round_trip"
    )
    transactions = fixture[["type", "amount"]].to_dict("records")
    response = client.post("/v1/predict-batch", json={"transactions": transactions})
    assert response.status_code == 200
    output = response.json()
    assert output["threshold"] == FROZEN_THRESHOLD
    assert len(output["predictions"]) == len(fixture)
    for transaction, row, outcome in zip(
        transactions, fixture.itertuples(), output["predictions"], strict=True
    ):
        assert outcome == {"score": row.model_score, "alert": bool(row.alert)}
        single = client.post("/v1/predict", json=transaction)
        assert single.status_code == 200
        assert single.json()["score"] == outcome["score"]
        assert single.json()["alert"] == outcome["alert"]
        assert "uncalibrated" in single.json()["disclaimer"].lower()
        assert "probability" not in single.json()


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "PAYMENT", "amount": 2},
        {"type": "TRANSFER", "amount": -1},
        {"type": "TRANSFER", "amount": True},
        {"type": "TRANSFER", "amount": "200"},
        {"type": "TRANSFER", "amount": None},
        {"type": "TRANSFER", "amount": 1e39},
        {"type": "TRANSFER"},
        {"amount": 1},
        {"type": "CASH_OUT", "amount": 1, "private-value": "secret"},
        [],
    ],
)
def test_invalid_inputs(client, payload):
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422
    assert "secret" not in response.text
    assert "private-value" not in response.text


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite(client, amount):
    response = client.post(
        "/v1/predict",
        content='{"type":"TRANSFER","amount":' + amount + "}",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_bad_json(client):
    response = client.post("/v1/predict", content=b"{private", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "private" not in response.text


def test_batch_limits_and_atomic_validation(client):
    valid = {"type": "CASH_OUT", "amount": 100}
    for values in ([], [valid] * 1001, [valid, {"type": "OTHER", "amount": 3}]):
        assert client.post("/v1/predict-batch", json={"transactions": values}).status_code == 422
    assert client.get("/metrics").json()["scored_transactions"] == 0
    response = client.post("/v1/predict-batch", json={"transactions": [valid] * 1000})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1000


def test_body_size_limit(client):
    response = client.post("/v1/predict", content=b"x" * (128 * 1024 + 1))
    assert response.status_code == 413
    assert client.get("/metrics").json()["prediction_errors"] == 1


def test_metrics_only_aggregates(client, caplog):
    assert client.get("/metrics").json()["observed_alert_rate"] is None
    payload = {"type": "CASH_OUT", "amount": 9876543.21}
    response = client.post("/v1/predict-batch", json={"transactions": [payload] * 2})
    alerts = sum(outcome["alert"] for outcome in response.json()["predictions"])
    client.post("/v1/predict", json={"type": "PRIVATE_SENTINEL", "amount": 1})
    metrics = client.get("/metrics").json()
    assert metrics["prediction_requests"] == 2
    assert metrics["prediction_errors"] == 1
    assert metrics["scored_transactions"] == 2
    assert metrics["alerts"] == alerts
    assert metrics["observed_alert_rate"] == alerts / 2
    assert metrics["mean_response_ms"] >= 0
    for marker in ("9876543", "PRIVATE_SENTINEL"):
        assert marker not in json.dumps(metrics)
        assert marker not in caplog.text


def test_tampered_model_refuses_startup(tmp_path):
    for filename in ("xgboost_v1.json", "model_metadata.json"):
        shutil.copyfile(PROJECT_ROOT / "models" / filename, tmp_path / filename)
    with (tmp_path / "xgboost_v1.json").open("ab") as file:
        file.write(b" ")
    with pytest.raises(RuntimeError, match="SHA-256"), TestClient(create_app(tmp_path)):
        pytest.fail("Tampered model started")


def test_tampered_threshold_refuses_startup(tmp_path):
    for filename in ("xgboost_v1.json", "model_metadata.json"):
        shutil.copyfile(PROJECT_ROOT / "models" / filename, tmp_path / filename)
    metadata = tmp_path / "model_metadata.json"
    contents = json.loads(metadata.read_text())
    contents["frozen_threshold"] = 0.5
    metadata.write_text(json.dumps(contents))
    with pytest.raises(RuntimeError, match="frozen_threshold"), TestClient(create_app(tmp_path)):
        pytest.fail("Tampered metadata started")
