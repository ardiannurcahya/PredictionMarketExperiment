"""Time-series split utilities for ML training."""
from __future__ import annotations

from datetime import timedelta
from typing import Generator, Optional

import pandas as pd

LEAKAGE_COLUMNS = {
    "timestamp",
    "market_id",
    "outcome",
    "timeframe",
    "market_start",
    "market_end",
    "btc_price_open",
    "btc_price_close",
    "time_to_resolution",
    "hour_of_day",
    "day_of_week",
    "time_normalized",
    "feature_fill_ratio",
}


def walk_forward_split(
    df: pd.DataFrame,
    train_size: int,
    val_size: int,
    test_size: int,
    step_size: int = 1,
) -> Generator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
    """Walk-forward validation split (index-based)."""
    n = len(df)
    start = 0
    while start + train_size + val_size + test_size <= n:
        train_end = start + train_size
        val_end = train_end + val_size
        test_end = val_end + test_size
        yield df.iloc[start:train_end], df.iloc[train_end:val_end], df.iloc[val_end:test_end]
        start += step_size


def expanding_window_split(
    df: pd.DataFrame,
    min_train_size: int,
    val_size: int,
    test_size: int,
    step_size: int = 1,
) -> Generator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
    """Expanding window validation split (index-based)."""
    n = len(df)
    train_end = min_train_size
    while train_end + val_size + test_size <= n:
        val_end = train_end + val_size
        test_end = val_end + test_size
        yield df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:test_end]
        train_end += step_size


def split_features_labels(
    df: pd.DataFrame,
    label_column: str,
    feature_columns: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features (X) and labels (y).

    By default, excludes audit/metadata columns that are useful in exported
    datasets but unsafe as model inputs.
    """
    if feature_columns is None:
        feature_columns = [
            c for c in df.columns
            if c != label_column and c not in LEAKAGE_COLUMNS
        ]
    return df[feature_columns], df[label_column]


def build_time_based_splits(
    df: pd.DataFrame,
    train_days: int = 7,
    val_days: int = 1,
    test_days: int = 1,
    timestamp_col: str = "timestamp",
    min_samples: int = 50,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Walk-forward splits based on calendar dates.

    Advances by ``test_days`` each fold. Each fold contains
    ``train_days`` of training data, ``val_days`` of validation,
    and ``test_days`` of test data.

    Only folds with at least ``min_samples`` training rows are returned.
    """
    if df.empty:
        return []

    df = df.copy()
    df["_ts"] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values("_ts")

    all_dates = df["_ts"].dt.date
    min_date = all_dates.min()
    max_date = all_dates.max()

    results: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    cursor = min_date

    while True:
        train_start = cursor
        train_end = cursor + timedelta(days=train_days)
        val_end = train_end + timedelta(days=val_days)
        test_end = val_end + timedelta(days=test_days)

        if test_end > max_date + timedelta(days=1):
            break

        train = df[
            (df["_ts"].dt.date >= train_start) & (df["_ts"].dt.date < train_end)
        ].drop(columns=["_ts"])
        val = df[
            (df["_ts"].dt.date >= train_end) & (df["_ts"].dt.date < val_end)
        ].drop(columns=["_ts"])
        test = df[
            (df["_ts"].dt.date >= val_end) & (df["_ts"].dt.date < test_end)
        ].drop(columns=["_ts"])

        if len(train) >= min_samples and len(val) > 0 and len(test) > 0:
            results.append((train, val, test))

        cursor += timedelta(days=test_days)

    return results
