"""Integration tests for FastAPI endpoints."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.35, 0.65]])
    return model


@pytest.fixture
def client(mock_model):
    """TestClient with mocked ModelManager and Predictor via lifespan."""
    with patch("src.api.ModelManager") as MockMM, \
         patch("src.api.Predictor") as MockPred:

        mm = MagicMock()
        mm.models_loaded.return_value = True
        mm.list_models.return_value = ["5m", "15m", "1h"]
        mm.get_model.return_value = mock_model
        MockMM.return_value = mm

        pred = MagicMock()
        pred.redis_healthy.return_value = True
        pred.check_feature_availability.return_value = True
        pred.predict.return_value = {
            "market_id": "btc_5m",
            "timeframe": "5m",
            "outcome": "UP",
            "probability_up": 0.65,
            "confidence": 0.30,
            "suggested_action": "BUY_YES",
            "timestamp": "2026-05-18T12:00:00+00:00",
            "feature_count": 27,
            "fill_ratio": 1.0,
        }
        MockPred.return_value = pred

        from src.api import app
        with TestClient(app) as c:
            yield c


class TestHealthEndpoint:
    def test_health_returns_healthy(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("healthy", "degraded")
        assert data["model_loaded"] is True
        assert data["redis_healthy"] is True

    def test_health_returns_degraded_when_no_models(self, client):
        import src.api as api_mod
        orig = api_mod.model_manager.models_loaded.return_value
        api_mod.model_manager.models_loaded.return_value = False
        api_mod.predictor.redis_healthy.return_value = False

        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"

        api_mod.model_manager.models_loaded.return_value = orig


class TestPredictEndpoint:
    def test_successful_prediction(self, client):
        response = client.post("/predict", json={
            "market_id": "btc_5m", "timeframe": "5m", "outcome": "UP"
        })
        assert response.status_code == 200
        data = response.json()
        assert data["market_id"] == "btc_5m"
        assert data["probability_up"] == 0.65
        assert data["confidence"] == 0.30
        assert data["suggested_action"] == "BUY_YES"
        assert "timestamp" in data

    def test_default_outcome_is_up(self, client):
        response = client.post("/predict", json={
            "market_id": "btc_5m", "timeframe": "5m"
        })
        assert response.status_code == 200
        assert response.json()["outcome"] == "UP"

    def test_rejects_invalid_outcome(self, client):
        response = client.post("/predict", json={
            "market_id": "btc_5m", "timeframe": "5m", "outcome": "SIDEWAYS"
        })
        assert response.status_code == 400

    def test_returns_422_on_value_error(self, client):
        import src.api as api_mod
        api_mod.predictor.predict.side_effect = ValueError("No features available")

        response = client.post("/predict", json={
            "market_id": "btc_5m", "timeframe": "5m"
        })
        assert response.status_code == 422

    def test_returns_500_on_unexpected_error(self, client):
        import src.api as api_mod
        api_mod.predictor.predict.side_effect = RuntimeError("GPU on fire")

        response = client.post("/predict", json={
            "market_id": "btc_5m", "timeframe": "5m"
        })
        assert response.status_code == 500


class TestModelsEndpoint:
    def test_returns_loaded_models(self, client):
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert data["loaded"] is True
        assert "5m" in data["models"]


class TestMetricsEndpoint:
    def test_returns_prometheus_metrics(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "inference_predictions_total" in response.text


class TestFeaturesEndpoint:
    def test_checks_feature_availability(self, client):
        response = client.get("/features/btc_5m?outcome=UP&timeframe=5m")
        assert response.status_code == 200
        data = response.json()
        assert data["market_id"] == "btc_5m"
        assert data["features_available"] is True
