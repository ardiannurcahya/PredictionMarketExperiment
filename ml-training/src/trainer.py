"""XGBoost model training"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Optional, Any

import structlog

logger = structlog.get_logger()


class XGBoostTrainer:
    def __init__(self, params: Optional[dict[str, Any]] = None):
        self.params = params or self._default_params()
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: Optional[list[str]] = None

    def _default_params(self) -> dict[str, Any]:
        return {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.7,
            "colsample_bytree": 0.7,
            "min_child_weight": 20,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_estimators": 1000,
            "early_stopping_rounds": 50,
        }

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> dict[str, float]:
        """Train XGBoost model"""
        self.feature_names = list(X_train.columns)

        self.model = xgb.XGBClassifier(**self.params)

        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            verbose=100,
        )

        metrics = self._calculate_metrics(X_train, y_train, "train")
        if X_val is not None and y_val is not None:
            val_metrics = self._calculate_metrics(X_val, y_val, "val")
            metrics.update(val_metrics)

        return metrics

    def _calculate_metrics(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        prefix: str,
    ) -> dict[str, float]:
        """Calculate model metrics"""
        from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

        y_pred_proba = self.model.predict_proba(X)[:, 1]
        y_pred = self.model.predict(X)

        metrics = {
            f"{prefix}_auc": roc_auc_score(y, y_pred_proba),
            f"{prefix}_log_loss": log_loss(y, y_pred_proba),
            f"{prefix}_brier": brier_score_loss(y, y_pred_proba),
            f"{prefix}_accuracy": (y_pred == y).mean(),
        }

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained")

        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance"""
        if self.model is None:
            raise ValueError("Model not trained")

        importance = self.model.feature_importances_

        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)

    def save_model(self, path: str):
        """Save model to file"""
        if self.model is None:
            raise ValueError("Model not trained")

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, path)
        logger.info("Model saved", path=str(output))

    def load_model(self, path: str):
        """Load model from file"""
        self.model = joblib.load(path)
        logger.info("Model loaded", path=path)
