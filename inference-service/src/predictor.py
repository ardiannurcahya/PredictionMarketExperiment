"""Prediction logic — fetches features from Redis cache and runs inference."""

import os
from datetime import datetime
from typing import Optional

import numpy as np
import redis as redis_lib
import structlog

from .model import ModelManager

logger = structlog.get_logger()

# Feature order matching the training order (from feature_registry.yaml)
# Updated to include the features actually computed by the feature-computer
FEATURE_ORDER_5M = [
    "odds_level", "odds_momentum_1", "odds_momentum_3", "odds_momentum_5",
    "odds_volatility_10", "odds_volatility_20", "odds_ema", "odds_ema_fast",
    "odds_ema_crossover", "odds_path_smoothness", "resolution_convergence",
    "effective_spread", "quoted_spread", "relative_spread",
    "order_flow_imbalance", "trade_intensity", "avg_trade_size",
    "trade_size_skew", "orderbook_imbalance", "quote_intensity",
    "price_impact_kyle", "btc_price", "btc_return_1m", "btc_return_5m",
    "btc_volatility_1h", "up_down_spread", "up_down_prob_sum",
]

# Same for all timeframes (model was trained on all)
FEATURE_ORDER = {
    "5m": FEATURE_ORDER_5M,
    "15m": FEATURE_ORDER_5M,
    "1h": FEATURE_ORDER_5M,
}


class Predictor:
    def __init__(self, model_manager: ModelManager,
                 redis_url: Optional[str] = None,
                 feature_cache_prefix: str = "feature",
                 feature_cache_version: str = "v1"):
        self.model_manager = model_manager
        self.confidence_threshold = float(
            os.getenv("CONFIDENCE_THRESHOLD", "0.6")
        )
        self.feature_cache_prefix = feature_cache_prefix
        self.feature_cache_version = feature_cache_version

        # Connect to Redis for feature cache reads
        redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        try:
            self.redis = redis_lib.from_url(redis_url, decode_responses=True)
            self.redis.ping()
            logger.info("Connected to Redis for feature cache")
        except Exception as e:
            logger.error("Failed to connect to Redis", error=str(e))
            self.redis = None

    def predict(self, market_id: str, timeframe: str,
                outcome: str = "UP") -> dict:
        model = self.model_manager.get_model(timeframe)
        if model is None:
            raise ValueError(f"No model available for timeframe: {timeframe}")

        features = self._get_latest_features(market_id, outcome, timeframe)
        if features is None:
            raise ValueError(
                f"No features available for market: {market_id} "
                f"({outcome}/{timeframe})"
            )

        feature_vector = self._build_feature_vector(features, timeframe)
        if feature_vector is None:
            raise ValueError(
                f"Could not build feature vector for {market_id} ({timeframe})"
            )

        probability_up = float(
            model.predict_proba(feature_vector.reshape(1, -1))[0][1]
        )

        confidence = abs(probability_up - 0.5) * 2

        if probability_up > self.confidence_threshold:
            suggested_action = "BUY_YES"
        elif probability_up < (1 - self.confidence_threshold):
            suggested_action = "BUY_NO"
        else:
            suggested_action = "NO_TRADE"

        return {
            "market_id": market_id,
            "timeframe": timeframe,
            "probability_up": probability_up,
            "confidence": confidence,
            "suggested_action": suggested_action,
            "timestamp": datetime.utcnow().isoformat(),
            "feature_count": len(features) if features else 0,
        }

    def _get_latest_features(self, market_id: str, outcome: str,
                             timeframe: str) -> Optional[dict[str, float]]:
        """Fetch latest features from Redis Hash cache.

        Key format: feature:{market_id}:{outcome}:{timeframe}:{version}
        """
        if self.redis is None:
            logger.warning("Redis not connected, cannot fetch features")
            return None

        cache_key = (
            f"{self.feature_cache_prefix}:{market_id}:{outcome}:"
            f"{timeframe}:{self.feature_cache_version}"
        )

        try:
            data = self.redis.hgetall(cache_key)
            if not data:
                logger.warning("No features found in cache",
                               cache_key=cache_key)
                return None

            features = {}
            for k, v in data.items():
                if k.startswith("_"):
                    continue
                try:
                    features[k] = float(v)
                except (ValueError, TypeError):
                    continue

            return features
        except Exception as e:
            logger.error("Failed to fetch features from Redis",
                         cache_key=cache_key, error=str(e))
            return None

    def _build_feature_vector(self, features: dict[str, float],
                              timeframe: str) -> Optional[np.ndarray]:
        """Build a numpy feature vector in the order expected by the model."""
        feature_order = FEATURE_ORDER.get(timeframe, FEATURE_ORDER_5M)

        values = []
        for feature_name in feature_order:
            if feature_name in features:
                values.append(features[feature_name])
            else:
                # Feature missing — use 0.0 as default
                values.append(0.0)

        if len(values) == 0:
            return None

        return np.array(values, dtype=np.float64)
