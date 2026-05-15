"""Hyperparameter optimization with Optuna"""

import optuna
import pandas as pd
import numpy as np
from typing import Any, Optional

import structlog

from .trainer import XGBoostTrainer
from .validator import WalkForwardValidator

logger = structlog.get_logger()


class HyperparameterOptimizer:
    def __init__(
        self,
        train_size: int,
        val_size: int,
        test_size: int,
        n_trials: int = 100,
        timeout: Optional[int] = None,
    ):
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.n_trials = n_trials
        self.timeout = timeout
        self.study: Optional[optuna.Study] = None
        self.best_params: Optional[dict[str, Any]] = None

    def optimize(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        metric: str = "mean_auc",
    ) -> dict[str, Any]:
        """Run hyperparameter optimization"""

        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.5, 3.0),
                "random_state": 42,
                "n_estimators": 1000,
                "early_stopping_rounds": 50,
            }

            validator = WalkForwardValidator(
                self.train_size,
                self.val_size,
                self.test_size,
            )

            results = validator.validate(X, y, params)

            return results.get(metric, 0.0)

        self.study = optuna.create_study(direction="maximize")
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=True,
        )

        self.best_params = self.study.best_params
        logger.info("Optimization complete", best_value=self.study.best_value, best_params=self.best_params)

        return self.best_params

    def get_best_params(self) -> dict[str, Any]:
        """Get best parameters from optimization"""
        if self.best_params is None:
            raise ValueError("Optimization not run yet")

        return {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "random_state": 42,
            "n_estimators": 1000,
            "early_stopping_rounds": 50,
            **self.best_params,
        }

    def plot_optimization_history(self):
        """Plot optimization history"""
        if self.study is None:
            raise ValueError("Optimization not run yet")

        return optuna.visualization.plot_optimization_history(self.study)

    def plot_param_importances(self):
        """Plot parameter importances"""
        if self.study is None:
            raise ValueError("Optimization not run yet")

        return optuna.visualization.plot_param_importances(self.study)
