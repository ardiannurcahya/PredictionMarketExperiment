"""Prediction logic"""

import time
from datetime import datetime

import numpy as np
import structlog

from .model import ModelManager

logger = structlog.get_logger()


class Predictor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.confidence_threshold = 0.6

    def predict(self, market_id: str, timeframe: str) -> dict:
        model = self.model_manager.get_model(timeframe)
        if model is None:
            raise ValueError(f"No model available for timeframe: {timeframe}")

        features = self._get_latest_features(market_id, timeframe)
        if features is None:
            raise ValueError(f"No features available for market: {market_id}")

        probability_up = model.predict_proba(features.reshape(1, -1))[0][1]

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
            "probability_up": float(probability_up),
            "confidence": float(confidence),
            "suggested_action": suggested_action,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _get_latest_features(self, market_id: str, timeframe: str) -> Optional[np.ndarray]:
        logger.info(f"Getting features for {market_id} ({timeframe})")
        return None


from typing import Optional
