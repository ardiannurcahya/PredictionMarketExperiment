"""Spread analysis features"""

import pandas as pd
import numpy as np


def compute_spread(bid: pd.Series, ask: pd.Series) -> pd.Series:
    """Compute absolute spread"""
    return ask - bid


def compute_relative_spread(bid: pd.Series, ask: pd.Series) -> pd.Series:
    """Compute relative spread (spread / midpoint)"""
    spread = compute_spread(bid, ask)
    midpoint = (bid + ask) / 2
    return spread / midpoint.replace(0, np.nan)


def compute_spread_bps(bid: pd.Series, ask: pd.Series) -> pd.Series:
    """Compute spread in basis points"""
    relative = compute_relative_spread(bid, ask)
    return relative * 10000


def compute_midpoint(bid: pd.Series, ask: pd.Series) -> pd.Series:
    """Compute midpoint price"""
    return (bid + ask) / 2


def compute_micro_price(bid: pd.Series, ask: pd.Series, bid_size: pd.Series, ask_size: pd.Series) -> pd.Series:
    """Compute micro price (size-weighted midpoint)"""
    total_size = bid_size + ask_size
    return (bid * ask_size + ask * bid_size) / total_size.replace(0, np.nan)


def compute_spread_imbalance(bid_size: pd.Series, ask_size: pd.Series) -> pd.Series:
    """Compute spread imbalance"""
    total = bid_size + ask_size
    return (bid_size - ask_size) / total.replace(0, np.nan)


def compute_spread_volatility(bid: pd.Series, ask: pd.Series, window: int = 20) -> pd.Series:
    """Compute rolling volatility of spread"""
    spread = compute_spread(bid, ask)
    return spread.rolling(window=window).std()


def compute_spread_mean_reversion(bid: pd.Series, ask: pd.Series, window: int = 20) -> pd.Series:
    """Compute spread mean reversion indicator"""
    spread = compute_spread(bid, ask)
    sma = spread.rolling(window=window).mean()
    std = spread.rolling(window=window).std()

    return (spread - sma) / std.replace(0, np.nan)


def compute_all_spread_features(
    bid: pd.Series,
    ask: pd.Series,
    bid_size: pd.Series,
    ask_size: pd.Series,
    windows: list[int] = [5, 10, 20],
) -> pd.DataFrame:
    """Compute all spread features"""
    features = pd.DataFrame()

    features["spread"] = compute_spread(bid, ask)
    features["relative_spread"] = compute_relative_spread(bid, ask)
    features["spread_bps"] = compute_spread_bps(bid, ask)
    features["midpoint"] = compute_midpoint(bid, ask)
    features["micro_price"] = compute_micro_price(bid, ask, bid_size, ask_size)
    features["spread_imbalance"] = compute_spread_imbalance(bid_size, ask_size)

    for w in windows:
        features[f"spread_volatility_{w}"] = compute_spread_volatility(bid, ask, w)
        features[f"spread_mean_reversion_{w}"] = compute_spread_mean_reversion(bid, ask, w)

    return features
