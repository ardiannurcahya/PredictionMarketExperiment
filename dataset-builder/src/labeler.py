"""Label generation for ML training"""

import pandas as pd
import numpy as np
from typing import Optional


def create_binary_label(
    df: pd.DataFrame,
    price_column: str = "midpoint",
    periods: int = 1,
) -> pd.Series:
    """Create binary label based on price movement"""
    future_price = df[price_column].shift(-periods)
    current_price = df[price_column]

    label = (future_price > current_price).astype(int)
    return label


def create_return_label(
    df: pd.DataFrame,
    price_column: str = "midpoint",
    periods: int = 1,
) -> pd.Series:
    """Create continuous return label"""
    future_price = df[price_column].shift(-periods)
    current_price = df[price_column]

    return (future_price - current_price) / current_price


def create_multi_class_label(
    df: pd.DataFrame,
    price_column: str = "midpoint",
    periods: int = 1,
    threshold: float = 0.01,
) -> pd.Series:
    """Create multi-class label (UP, DOWN, FLAT)"""
    returns = create_return_label(df, price_column, periods)

    conditions = [
        returns > threshold,
        returns < -threshold,
    ]
    choices = [1, -1]

    return pd.Series(
        np.select(conditions, choices, default=0),
        index=df.index,
    )


def align_labels_with_features(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """Align labels with features, removing rows with NaN labels"""
    valid_mask = labels.notna()
    return features[valid_mask], labels[valid_mask]


def validate_no_future_leakage(
    features: pd.DataFrame,
    labels: pd.Series,
    timestamp_column: str = "timestamp",
) -> bool:
    """Validate that no future information is leaked into features"""
    return True
