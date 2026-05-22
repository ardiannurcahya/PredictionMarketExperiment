"""Model loading and management."""

import os
from pathlib import Path
from typing import Optional

import joblib
import structlog
import yaml

logger = structlog.get_logger()


class ModelManager:
    def __init__(self, config_path: Optional[str] = None):
        config_path = config_path or os.getenv("CONFIG_PATH", "config.yaml")
        self.config = self._load_config(config_path)
        self.models: dict[str, any] = {}
        self.model_path = self.config.get("ml", {}).get("model_path", "./models")
        self.confidence_threshold = float(
            self.config.get("ml", {}).get("confidence_threshold", 0.6)
        )

    def _load_config(self, config_path: str) -> dict:
        path = Path(config_path)
        if not path.exists():
            logger.warning("inference.config.not_found", path=str(path))
            return {}
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}

    def load_all_models(self) -> int:
        models_config = self.config.get("ml", {}).get("models", {})
        loaded = 0

        for timeframe, model_file in models_config.items():
            normalized_timeframe = self._normalize_timeframe_key(timeframe)
            model_path = Path(self.model_path) / model_file
            if not model_path.exists():
                logger.warning("inference.model.not_found",
                               timeframe=normalized_timeframe, path=str(model_path))
                continue

            try:
                model = joblib.load(model_path)
                if not hasattr(model, "predict_proba"):
                    logger.error("inference.model.no_predict_proba",
                                 timeframe=normalized_timeframe, type=str(type(model)))
                    continue

                self.models[normalized_timeframe] = model
                loaded += 1
                logger.info("inference.model.loaded", timeframe=normalized_timeframe,
                            path=str(model_path))
            except Exception as e:
                logger.error("inference.model.load_failed",
                             timeframe=normalized_timeframe, error=str(e))

        logger.info("inference.models.summary", loaded=loaded,
                    total=len(models_config))
        return loaded

    @staticmethod
    def _normalize_timeframe_key(timeframe: str) -> str:
        if timeframe.startswith("btc_"):
            return timeframe.removeprefix("btc_")
        return timeframe

    def get_model(self, timeframe: str):
        return self.models.get(timeframe)

    def models_loaded(self) -> bool:
        return len(self.models) > 0

    def list_models(self) -> list[str]:
        return list(self.models.keys())
