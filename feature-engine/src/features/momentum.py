"""Momentum features for time series"""

import pandas as pd
import numpy as np


def compute_momentum(series: pd.Series, periods: int = 1) -> pd.Series:
    """Compute momentum as price difference over periods"""
    return series.diff(periods)


def compute_momentum_pct(series: pd.Series, periods: int = 1) -> pd.Series:
    """Compute momentum as percentage change over periods"""
    return series.pct_change(periods)


def compute_roc(series: pd.Series, periods: int = 1) -> pd.Series:
    """Compute Rate of Change (ROC)"""
    shifted = series.shift(periods)
    return ((series - shifted) / shifted.replace(0, np.nan)) * 100


def compute_rsi(series: pd.Series, periods: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI)"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()

    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Compute MACD (Moving Average Convergence Divergence)"""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame({
        "macd": macd_line,
        "macd_signal": signal_line,
        "macd_hist": histogram,
    })


def compute_all_momentum_features(
    series: pd.Series,
    periods: list[int] = [1, 3, 5, 10],
) -> pd.DataFrame:
    """Compute all momentum features"""
    features = pd.DataFrame()

    for p in periods:
        features[f"momentum_{p}"] = compute_momentum(series, p)
        features[f"momentum_pct_{p}"] = compute_momentum_pct(series, p)
        features[f"roc_{p}"] = compute_roc(series, p)

    features["rsi_14"] = compute_rsi(series, 14)

    macd_df = compute_macd(series)
    features = pd.concat([features, macd_df], axis=1)

    return features
