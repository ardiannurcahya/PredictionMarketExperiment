"""Shared test fixtures for inference-service."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


@pytest.fixture
def mock_model():
    """A mock XGBoost/sklearn model that returns predictable probabilities."""
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.35, 0.65]])
    return model


@pytest.fixture
def mock_model_manager(mock_model):
    """Mock ModelManager with all three timeframes loaded."""
    mgr = MagicMock()
    mgr.models_loaded.return_value = True
    mgr.list_models.return_value = ["5m", "15m", "1h"]
    mgr.get_model.return_value = mock_model
    return mgr


@pytest.fixture
def mock_redis():
    """Mock Redis client with feature cache data."""
    redis = MagicMock()
    redis.ping.return_value = True
    redis.exists.return_value = 1

    # Default feature cache data (all 27 features)
    feature_data = {
        "odds_level": "0.65",
        "odds_momentum_1": "0.02",
        "odds_momentum_3": "0.05",
        "odds_momentum_5": "-0.01",
        "odds_volatility_10": "0.03",
        "odds_volatility_20": "0.04",
        "odds_ema": "0.62",
        "odds_ema_fast": "0.64",
        "odds_ema_crossover": "0.02",
        "odds_path_smoothness": "0.85",
        "resolution_convergence": "0.001",
        "effective_spread": "0.02",
        "quoted_spread": "0.015",
        "relative_spread": "0.03",
        "order_flow_imbalance": "0.1",
        "trade_intensity": "5.0",
        "avg_trade_size": "100.0",
        "trade_size_skew": "0.2",
        "orderbook_imbalance": "0.15",
        "quote_intensity": "3.0",
        "price_impact_kyle": "0.001",
        "btc_price": "67000.0",
        "btc_return_1m": "0.001",
        "btc_return_5m": "0.003",
        "btc_volatility_1h": "0.01",
        "up_down_spread": "-0.02",
        "up_down_prob_sum": "1.05",
        "_as_of": "2026-05-18T12:00:00+00:00",
    }
    redis.hgetall.return_value = feature_data
    return redis


@pytest.fixture
def mock_redis_empty():
    """Mock Redis client that returns no features (cache miss)."""
    redis = MagicMock()
    redis.ping.return_value = True
    redis.exists.return_value = 0
    redis.hgetall.return_value = {}
    return redis


@pytest.fixture
def predictor_with_redis(mock_model_manager, mock_redis):
    """Predictor with a healthy Redis connection and all features."""
    from src.predictor import Predictor

    with patch("src.predictor.redis_lib") as mock_redis_lib:
        mock_redis_lib.from_url.return_value = mock_redis
        mock_redis_lib.exceptions = MagicMock()
        p = Predictor(mock_model_manager)
        return p


@pytest.fixture
def predictor_without_redis(mock_model_manager):
    """Predictor with no Redis connection."""
    from src.predictor import Predictor

    with patch("src.predictor.redis_lib") as mock_redis_lib:
        mock_redis_lib.from_url.side_effect = Exception("Connection refused")
        p = Predictor(mock_model_manager)
        return p
