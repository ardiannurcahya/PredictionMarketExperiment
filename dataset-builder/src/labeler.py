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
    """Validate that feature timestamps are strictly before label timestamps.

    For the polymarket dataset, 'labels' is not used directly here — the check
    uses 'timestamp' vs 'market_end' columns in the features DataFrame.
    Returns True if no leakage is detected.
    """
    if timestamp_column not in features.columns:
        return True
    if "market_end" not in features.columns:
        return True
    ts = pd.to_datetime(features[timestamp_column])
    market_end = pd.to_datetime(features["market_end"])
    return bool((ts < market_end).all())


def label_from_resolution(winner: str) -> int:
    """Convert market winner string to binary label. UP=1, DOWN=0."""
    return 1 if winner.upper() == "UP" else 0


def label_for_outcome(winner: str, outcome: str) -> int:
    """Get label for a specific outcome. 1 if this outcome won, 0 otherwise."""
    return 1 if winner.upper() == outcome.upper() else 0


def validate_label_balance(
    labels: pd.Series,
    min_positive_rate: float = 0.3,
    max_positive_rate: float = 0.7,
) -> dict:
    """Validate label class balance. Returns stats dict with 'balanced' bool key."""
    n = len(labels)
    if n == 0:
        return {"balanced": False, "positive_rate": 0.0, "n": 0, "n_positive": 0, "n_negative": 0}
    n_pos = int((labels == 1).sum())
    n_neg = n - n_pos
    rate = n_pos / n
    return {
        "balanced": min_positive_rate <= rate <= max_positive_rate,
        "positive_rate": round(rate, 4),
        "n": n,
        "n_positive": n_pos,
        "n_negative": n_neg,
    }
