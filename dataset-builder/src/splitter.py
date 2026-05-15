"""Time-series split for ML training"""

import pandas as pd
import numpy as np
from typing import Generator


def walk_forward_split(
    df: pd.DataFrame,
    train_size: int,
    val_size: int,
    test_size: int,
    step_size: int = 1,
) -> Generator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
    """Walk-forward validation split"""
    n = len(df)
    start = 0

    while start + train_size + val_size + test_size <= n:
        train_end = start + train_size
        val_end = train_end + val_size
        test_end = val_end + test_size

        train = df.iloc[start:train_end]
        val = df.iloc[train_end:val_end]
        test = df.iloc[val_end:test_end]

        yield train, val, test

        start += step_size


def expanding_window_split(
    df: pd.DataFrame,
    min_train_size: int,
    val_size: int,
    test_size: int,
    step_size: int = 1,
) -> Generator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], None, None]:
    """Expanding window validation split"""
    n = len(df)
    train_end = min_train_size

    while train_end + val_size + test_size <= n:
        val_end = train_end + val_size
        test_end = val_end + test_size

        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]
        test = df.iloc[val_end:test_end]

        yield train, val, test

        train_end += step_size


def split_features_labels(
    df: pd.DataFrame,
    label_column: str,
    feature_columns: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features and labels"""
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != label_column]

    X = df[feature_columns]
    y = df[label_column]

    return X, y


from typing import Optional
