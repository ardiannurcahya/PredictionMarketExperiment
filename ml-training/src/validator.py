"""Walk-forward validation"""

from typing import Any, Generator, Optional

import numpy as np
import pandas as pd

import structlog

from .trainer import XGBoostTrainer

logger = structlog.get_logger()


class WalkForwardValidator:
    def __init__(
        self,
        train_size: int,
        val_size: int,
        test_size: int,
        step_size: int = 1,
    ):
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.step_size = step_size
        self.results: list[dict[str, Any]] = []

    def validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, float]:
        """Run walk-forward validation"""
        self.results = []

        for i, (train_idx, val_idx, test_idx) in enumerate(self._split_indices(len(X))):
            logger.info(f"Fold {i + 1}", train=len(train_idx), val=len(val_idx), test=len(test_idx))

            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

            if self._is_single_class(y_train) or self._is_single_class(y_val) or self._is_single_class(y_test):
                logger.warning(
                    "Skipping fold with single-class split",
                    fold=i + 1,
                    train_classes=int(y_train.nunique()),
                    val_classes=int(y_val.nunique()),
                    test_classes=int(y_test.nunique()),
                )
                continue

            trainer = XGBoostTrainer(params)
            train_metrics = trainer.train(X_train, y_train, X_val, y_val)

            test_pred = trainer.predict(X_test)
            test_metrics = self._calculate_test_metrics(y_test, test_pred)

            fold_result = {
                "fold": i + 1,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
            }
            self.results.append(fold_result)

        if not self.results:
            raise ValueError(
                "No walk-forward folds could be created; reduce train/val/test sizes or provide more rows"
            )

        return self._aggregate_results()

    def _split_indices(
        self,
        n: int,
    ) -> Generator[tuple[np.ndarray, np.ndarray, np.ndarray], None, None]:
        """Generate train/val/test indices"""
        start = 0

        while start + self.train_size + self.val_size + self.test_size <= n:
            train_end = start + self.train_size
            val_end = train_end + self.val_size
            test_end = val_end + self.test_size

            train_idx = np.arange(start, train_end)
            val_idx = np.arange(train_end, val_end)
            test_idx = np.arange(val_end, test_end)

            yield train_idx, val_idx, test_idx

            start += self.step_size

    def _calculate_test_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Calculate test metrics"""
        from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

        y_pred_binary = (y_pred > 0.5).astype(int)

        return {
            "auc": roc_auc_score(y_true, y_pred),
            "log_loss": log_loss(y_true, y_pred),
            "brier": brier_score_loss(y_true, y_pred),
            "accuracy": (y_pred_binary == y_true).mean(),
        }

    @staticmethod
    def _is_single_class(y: pd.Series) -> bool:
        return int(y.nunique()) < 2

    def _aggregate_results(self) -> dict[str, float]:
        """Aggregate results across all folds"""
        test_metrics = [r["test_metrics"] for r in self.results]

        aggregated = {}
        for metric in test_metrics[0].keys():
            values = [m[metric] for m in test_metrics]
            aggregated[f"mean_{metric}"] = np.mean(values)
            aggregated[f"std_{metric}"] = np.std(values)

        return aggregated
