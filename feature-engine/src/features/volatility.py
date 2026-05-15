"""Volatility features for time series"""

import pandas as pd
import numpy as np


def compute_returns(series: pd.Series, method: str = "log") -> pd.Series:
    """Compute returns (log or simple)"""
    if method == "log":
        return np.log(series / series.shift(1))
    else:
        return series.pct_change()


def compute_realized_volatility(series: pd.Series, window: int = 20) -> pd.Series:
    """Compute realized volatility (rolling std of returns)"""
    returns = compute_returns(series)
    return returns.rolling(window=window).std() * np.sqrt(252)


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    periods: int = 14,
) -> pd.Series:
    """Compute Average True Range (ATR)"""
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periods).mean()

    return atr


def compute_bollinger_bands(
    series: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Compute Bollinger Bands"""
    sma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()

    upper = sma + (std * num_std)
    lower = sma - (std * num_std)
    width = (upper - lower) / sma
    position = (series - lower) / (upper - lower)

    return pd.DataFrame({
        "bb_upper": upper,
        "bb_lower": lower,
        "bb_sma": sma,
        "bb_width": width,
        "bb_position": position,
    })


def compute_volatility_ratio(series: pd.Series, short_window: int = 5, long_window: int = 20) -> pd.Series:
    """Compute volatility ratio (short/long)"""
    returns = compute_returns(series)
    short_vol = returns.rolling(window=short_window).std()
    long_vol = returns.rolling(window=long_window).std()

    return short_vol / long_vol.replace(0, np.nan)


def compute_parkinson_volatility(
    high: pd.Series,
    low: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Compute Parkinson volatility estimator"""
    log_hl = np.log(high / low)
    squared = log_hl ** 2

    return np.sqrt(squared.rolling(window=window).mean() / (4 * np.log(2)))


def compute_all_volatility_features(
    series: pd.Series,
    high: Optional[pd.Series] = None,
    low: Optional[pd.Series] = None,
    windows: list[int] = [5, 10, 20],
) -> pd.DataFrame:
    """Compute all volatility features"""
    features = pd.DataFrame()

    for w in windows:
        features[f"volatility_{w}"] = compute_realized_volatility(series, w)

    features["volatility_ratio"] = compute_volatility_ratio(series)

    if high is not None and low is not None:
        features["parkinson_volatility"] = compute_parkinson_volatility(high, low)

        bb = compute_bollinger_bands(series)
        features = pd.concat([features, bb], axis=1)

    return features


from typing import Optional
