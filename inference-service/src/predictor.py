"""Prediction logic — fetches features from Redis cache and runs inference."""

import json
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import redis as redis_lib
import structlog

from .model import ModelManager

logger = structlog.get_logger()

FEATURE_ORDER = [
    "odds_level", "odds_momentum_1", "odds_momentum_3", "odds_momentum_5",
    "odds_volatility_10", "odds_volatility_20", "odds_ema", "odds_ema_fast",
    "odds_ema_crossover", "odds_path_smoothness", "resolution_convergence",
    "effective_spread", "quoted_spread", "relative_spread",
    "order_flow_imbalance", "trade_intensity", "avg_trade_size",
    "trade_size_skew", "orderbook_imbalance", "quote_intensity",
    "price_impact_kyle", "btc_price", "btc_return_1m", "btc_return_5m",
    "btc_volatility_60m", "up_down_spread", "up_down_prob_sum",
]

FEATURE_COUNT = len(FEATURE_ORDER)


class Predictor:
    def __init__(self, model_manager: ModelManager,
                 redis_url: Optional[str] = None,
                 feature_cache_prefix: Optional[str] = None,
                 feature_cache_version: Optional[str] = None,
                 predictions_stream: Optional[str] = None):
        self.model_manager = model_manager
        self.confidence_threshold = float(
            os.getenv("CONFIDENCE_THRESHOLD", "0.6")
        )
        self.feature_cache_prefix = (
            feature_cache_prefix
            or os.getenv("FEATURE_CACHE_PREFIX", "feature")
        )
        self.feature_cache_version = (
            feature_cache_version
            or os.getenv("FEATURE_CACHE_VERSION", "v1")
        )
        self.predictions_stream = (
            predictions_stream
            or os.getenv("PREDICTIONS_STREAM", "market:predictions")
        )

        redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        try:
            self.redis = redis_lib.from_url(redis_url, decode_responses=True)
            self.redis.ping()
            logger.info("inference.redis.connected", url=redis_url)
        except Exception as e:
            logger.error("inference.redis.failed", error=str(e))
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

        feature_vector, fill_ratio = self._build_feature_vector(features)
        if feature_vector is None:
            raise ValueError(
                f"Could not build feature vector for {market_id} ({timeframe})"
            )

        try:
            proba = model.predict_proba(feature_vector.reshape(1, -1))
            probability_up = float(proba[0][1])
        except Exception as e:
            raise ValueError(f"Model inference failed: {e}") from e

        confidence = abs(probability_up - 0.5) * 2

        if probability_up > self.confidence_threshold:
            suggested_action = "BUY_YES"
        elif probability_up < (1 - self.confidence_threshold):
            suggested_action = "BUY_NO"
        else:
            suggested_action = "NO_TRADE"

        now = datetime.now(timezone.utc)

        result = {
            "market_id": market_id,
            "timeframe": timeframe,
            "outcome": outcome,
            "probability_up": probability_up,
            "confidence": confidence,
            "suggested_action": suggested_action,
            "timestamp": now.isoformat(),
            "feature_count": len(features),
            "fill_ratio": fill_ratio,
        }

        self._publish_prediction(result)

        return result

    def _get_latest_features(self, market_id: str, outcome: str,
                             timeframe: str) -> Optional[dict[str, float]]:
        """Fetch latest features from Redis Hash cache."""
        if self.redis is None:
            logger.warning("inference.redis.not_connected")
            return None

        cache_key = (
            f"{self.feature_cache_prefix}:{market_id}:{outcome}:"
            f"{timeframe}:{self.feature_cache_version}"
        )

        try:
            data = self.redis.hgetall(cache_key)
            if not data:
                logger.warning("inference.cache.miss", cache_key=cache_key)
                return None

            features = {}
            for k, v in data.items():
                if k.startswith("_"):
                    continue
                try:
                    features[k] = float(v)
                except (ValueError, TypeError):
                    continue

            if not features:
                return None

            return features
        except Exception as e:
            logger.error("inference.cache.error", cache_key=cache_key, error=str(e))
            return None

    def _build_feature_vector(self, features: dict[str, float]
                              ) -> tuple[Optional[np.ndarray], float]:
        """Build a numpy feature vector in the order expected by the model.

        Returns (vector, fill_ratio) where fill_ratio is the fraction of
        features that were present in the cache (1.0 = all present).
        """
        values = []
        present = 0

        for feature_name in FEATURE_ORDER:
            val = features.get(feature_name)
            if val is not None:
                values.append(val)
                present += 1
            else:
                values.append(0.0)

        fill_ratio = present / FEATURE_COUNT

        if fill_ratio < 0.5:
            logger.warning("inference.feature.low_fill",
                           fill_ratio=fill_ratio, present=present,
                           total=FEATURE_COUNT)

        return np.array(values, dtype=np.float64), fill_ratio

    def _publish_prediction(self, result: dict) -> None:
        """Publish prediction to Redis stream for downstream consumers."""
        if self.redis is None:
            return

        try:
            payload = {
                "market_id": result["market_id"],
                "timeframe": result["timeframe"],
                "outcome": result["outcome"],
                "probability_up": str(result["probability_up"]),
                "confidence": str(result["confidence"]),
                "suggested_action": result["suggested_action"],
                "timestamp": result["timestamp"],
                "feature_count": str(result["feature_count"]),
                "fill_ratio": str(result["fill_ratio"]),
            }
            self.redis.xadd(self.predictions_stream, payload, maxlen=10000)
        except Exception as e:
            logger.error("inference.publish.failed",
                         stream=self.predictions_stream, error=str(e))

    def check_feature_availability(self, market_id: str,
                                   outcome: str, timeframe: str) -> bool:
        """Check if features exist in cache for a given market."""
        if self.redis is None:
            return False
        cache_key = (
            f"{self.feature_cache_prefix}:{market_id}:{outcome}:"
            f"{timeframe}:{self.feature_cache_version}"
        )
        try:
            return self.redis.exists(cache_key) > 0
        except Exception:
            return False

    def redis_healthy(self) -> bool:
        if self.redis is None:
            return False
        try:
            self.redis.ping()
            return True
        except Exception:
            return False
