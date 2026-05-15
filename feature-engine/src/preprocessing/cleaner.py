"""Data preprocessing utilities"""

import pandas as pd
import numpy as np
from typing import Optional


def handle_missing_values(
    df: pd.DataFrame,
    method: str = "ffill",
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """Handle missing values in DataFrame"""
    if method == "ffill":
        return df.ffill(limit=limit)
    elif method == "bfill":
        return df.bfill(limit=limit)
    elif method == "interpolate":
        return df.interpolate(method="linear", limit=limit)
    elif method == "drop":
        return df.dropna()
    else:
        raise ValueError(f"Unknown method: {method}")


def remove_outliers(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "zscore",
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Remove outliers from specified columns"""
    df_clean = df.copy()

    for col in columns:
        if method == "zscore":
            z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
            df_clean = df_clean[z_scores < threshold]
        elif method == "iqr":
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]

    return df_clean


def normalize_features(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "zscore",
) -> pd.DataFrame:
    """Normalize features using specified method"""
    df_norm = df.copy()

    for col in columns:
        if method == "zscore":
            mean = df_norm[col].mean()
            std = df_norm[col].std()
            df_norm[col] = (df_norm[col] - mean) / std.replace(0, np.nan)
        elif method == "minmax":
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            df_norm[col] = (df_norm[col] - min_val) / (max_val - min_val).replace(0, np.nan)
        elif method == "robust":
            median = df_norm[col].median()
            q75 = df_norm[col].quantile(0.75)
            q25 = df_norm[col].quantile(0.25)
            iqr = q75 - q25
            df_norm[col] = (df_norm[col] - median) / iqr.replace(0, np.nan)

    return df_norm


def align_features_labels(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """Align features and labels by index"""
    common_index = features.index.intersection(labels.index)
    return features.loc[common_index], labels.loc[common_index]


def create_lagged_features(
    df: pd.DataFrame,
    columns: list[str],
    lags: list[int],
) -> pd.DataFrame:
    """Create lagged features"""
    lagged = pd.DataFrame(index=df.index)

    for col in columns:
        for lag in lags:
            lagged[f"{col}_lag_{lag}"] = df[col].shift(lag)

    return lagged


def create_rolling_features(
    df: pd.DataFrame,
    columns: list[str],
    windows: list[int],
    functions: list[str] = ["mean", "std", "min", "max"],
) -> pd.DataFrame:
    """Create rolling window features"""
    rolling = pd.DataFrame(index=df.index)

    for col in columns:
        for window in windows:
            roller = df[col].rolling(window=window)
            for func in functions:
                if func == "mean":
                    rolling[f"{col}_rolling_mean_{window}"] = roller.mean()
                elif func == "std":
                    rolling[f"{col}_rolling_std_{window}"] = roller.std()
                elif func == "min":
                    rolling[f"{col}_rolling_min_{window}"] = roller.min()
                elif func == "max":
                    rolling[f"{col}_rolling_max_{window}"] = roller.max()

    return rolling
