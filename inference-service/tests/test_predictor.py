"""Tests for predictor.py — feature fetching, vector building, inference."""

import numpy as np
import pytest
from unittest.mock import patch


class TestGetLatestFeatures:
    def test_returns_features_from_cache(self, predictor_with_redis):
        features = predictor_with_redis._get_latest_features(
            "btc_5m", "UP", "5m")
        assert features is not None
        assert "odds_level" in features
        assert features["odds_level"] == 0.65
        assert "_as_of" not in features  # internal field filtered

    def test_returns_none_when_redis_down(self, predictor_without_redis):
        features = predictor_without_redis._get_latest_features(
            "btc_5m", "UP", "5m")
        assert features is None

    def test_returns_none_on_empty_cache(self, mock_model_manager, mock_redis_empty):
        with patch("src.predictor.redis_lib") as mock_redis_lib:
            mock_redis_lib.from_url.return_value = mock_redis_empty
            from src.predictor import Predictor
            p = Predictor(mock_model_manager)
            features = p._get_latest_features("btc_5m", "UP", "5m")
            assert features is None

    def test_constructs_correct_cache_key(self, predictor_with_redis):
        predictor_with_redis._get_latest_features("market123", "DOWN", "15m")
        predictor_with_redis.redis.hgetall.assert_called_with(
            "feature:market123:DOWN:15m:v1"
        )


class TestBuildFeatureVector:
    def test_builds_vector_with_all_features(self, predictor_with_redis):
        features = {
            "odds_level": 0.65, "odds_momentum_1": 0.02, "odds_momentum_3": 0.05,
            "odds_momentum_5": -0.01, "odds_volatility_10": 0.03, "odds_volatility_20": 0.04,
            "odds_ema": 0.62, "odds_ema_fast": 0.64, "odds_ema_crossover": 0.02,
            "odds_path_smoothness": 0.85, "resolution_convergence": 0.001,
            "effective_spread": 0.02, "quoted_spread": 0.015, "relative_spread": 0.03,
            "order_flow_imbalance": 0.1, "trade_intensity": 5.0, "avg_trade_size": 100.0,
            "trade_size_skew": 0.2, "orderbook_imbalance": 0.15, "quote_intensity": 3.0,
            "price_impact_kyle": 0.001, "btc_price": 67000.0, "btc_return_1m": 0.001,
            "btc_return_5m": 0.003, "btc_volatility_60m": 0.01, "up_down_spread": -0.02,
            "up_down_prob_sum": 1.05,
        }
        vector, fill_ratio = predictor_with_redis._build_feature_vector(features)
        assert vector is not None
        assert vector.shape == (27,)
        assert vector.dtype == np.float64
        assert fill_ratio == 1.0
        assert vector[0] == 0.65  # odds_level is first

    def test_fill_ratio_with_missing_features(self, predictor_with_redis):
        features = {"odds_level": 0.65, "btc_price": 67000.0}
        vector, fill_ratio = predictor_with_redis._build_feature_vector(features)
        assert vector is not None
        assert vector.shape == (27,)
        assert fill_ratio == 2 / 27
        # Missing features should be 0.0
        assert vector[1] == 0.0  # odds_momentum_1 missing

    def test_none_values_treated_as_missing(self, predictor_with_redis):
        features = {"odds_level": None, "btc_price": 67000.0}
        vector, fill_ratio = predictor_with_redis._build_feature_vector(features)
        assert fill_ratio == 1 / 27  # only btc_price present


class TestPredict:
    def test_successful_prediction_buy_yes(self, predictor_with_redis):
        result = predictor_with_redis.predict("btc_5m", "5m", "UP")
        assert result["probability_up"] == 0.65
        assert result["confidence"] == pytest.approx(0.30)  # abs(0.65 - 0.5) * 2
        assert result["suggested_action"] == "BUY_YES"
        assert result["fill_ratio"] == 1.0
        assert "timestamp" in result

    def test_buy_no_when_probability_low(self, predictor_with_redis):
        predictor_with_redis.model_manager.get_model.return_value.predict_proba.return_value = (
            np.array([[0.65, 0.35]])
        )
        result = predictor_with_redis.predict("btc_5m", "5m", "UP")
        assert result["probability_up"] == 0.35
        assert result["suggested_action"] == "BUY_NO"

    def test_no_trade_when_confidence_low(self, predictor_with_redis):
        predictor_with_redis.model_manager.get_model.return_value.predict_proba.return_value = (
            np.array([[0.48, 0.52]])
        )
        result = predictor_with_redis.predict("btc_5m", "5m", "UP")
        assert result["suggested_action"] == "NO_TRADE"

    def test_raises_when_no_model(self, predictor_with_redis):
        predictor_with_redis.model_manager.get_model.return_value = None
        with pytest.raises(ValueError, match="No model available"):
            predictor_with_redis.predict("btc_5m", "5m")

    def test_raises_when_no_features(self, predictor_with_redis):
        predictor_with_redis.redis.hgetall.return_value = {}
        with pytest.raises(ValueError, match="No features available"):
            predictor_with_redis.predict("btc_5m", "5m")

    def test_raises_when_redis_down(self, predictor_without_redis):
        with pytest.raises(ValueError, match="No features available"):
            predictor_without_redis.predict("btc_5m", "5m")

    def test_publishes_prediction_to_stream(self, predictor_with_redis):
        result = predictor_with_redis.predict("btc_5m", "5m", "UP")
        predictor_with_redis.redis.xadd.assert_called_once()
        args, kwargs = predictor_with_redis.redis.xadd.call_args
        assert args[0] == "market:predictions"
        assert "maxlen" in kwargs


class TestFeatureAvailability:
    def test_returns_true_when_key_exists(self, predictor_with_redis):
        assert predictor_with_redis.check_feature_availability(
            "btc_5m", "UP", "5m") is True

    def test_returns_false_when_redis_down(self, predictor_without_redis):
        assert predictor_without_redis.check_feature_availability(
            "btc_5m", "UP", "5m") is False


class TestRedisHealth:
    def test_healthy(self, predictor_with_redis):
        assert predictor_with_redis.redis_healthy() is True

    def test_unhealthy_when_no_redis(self, predictor_without_redis):
        assert predictor_without_redis.redis_healthy() is False
