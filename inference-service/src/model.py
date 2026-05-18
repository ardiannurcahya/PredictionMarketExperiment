"""Model loading and management."""

import os
from pathlib import Path
from typing import Optional

import joblib
import structlog
import yaml

logger = structlog.get_logger()


class ModelManager:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.models: dict[str, any] = {}
        self.model_path = self.config.get("ml", {}).get("model_path", "./models")

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def load_all_models(self):
        models_config = self.config.get("ml", {}).get("models", {})

        for timeframe, model_file in models_config.items():
            model_path = Path(self.model_path) / model_file
            if model_path.exists():
                try:
                    self.models[timeframe] = joblib.load(model_path)
                    logger.info("Loaded model", timeframe=timeframe, path=str(model_path))
                except Exception as e:
                    logger.error("Failed to load model",
                                 timeframe=timeframe, error=str(e))
            else:
                logger.warning("Model file not found",
                               timeframe=timeframe, path=str(model_path))

    def get_model(self, timeframe: str):
        return self.models.get(timeframe)

    def models_loaded(self) -> bool:
        return len(self.models) > 0

    def list_models(self) -> list[str]:
        return list(self.models.keys())
