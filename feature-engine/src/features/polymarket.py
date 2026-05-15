"""Polymarket-specific features for prediction markets"""

import pandas as pd
import numpy as np
from typing import Optional


def compute_odds_momentum(df: pd.DataFrame, periods: int = 1) -> pd.Series:
    """Compute momentum of odds over specified periods"""
    return df["close_odds"].diff(periods)


def compute_odds_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Compute rolling volatility of odds"""
    returns = df["close_odds"].pct_change()
    return returns.rolling(window=window).std()


def compute_odds_range(df: pd.DataFrame) -> pd.Series:
    """Compute the range of odds in each period"""
    return df["high_odds"] - df["low_odds"]


def compute_spread(df: pd.DataFrame) -> pd.Series:
    """Compute bid-ask spread"""
    return df["best_ask"] - df["best_bid"]


def compute_spread_mean(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """Compute rolling mean of spread"""
    spread = compute_spread(df)
    return spread.rolling(window=window).mean()


def compute_spread_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Compute rolling volatility of spread"""
    spread = compute_spread(df)
    return spread.rolling(window=window).std()


def compute_imbalance(df: pd.DataFrame) -> pd.Series:
    """Compute orderbook imbalance"""
    numerator = df["bid_size"] - df["ask_size"]
    denominator = df["bid_size"] + df["ask_size"]
    return numerator / denominator.replace(0, np.nan)


def compute_imbalance_momentum(df: pd.DataFrame, periods: int = 1) -> pd.Series:
    """Compute momentum of orderbook imbalance"""
    imbalance = compute_imbalance(df)
    return imbalance.diff(periods)


def compute_imbalance_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Compute rolling volatility of imbalance"""
    imbalance = compute_imbalance(df)
    return imbalance.rolling(window=window).std()


def compute_volume_momentum(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """Compute volume momentum relative to rolling average"""
    volume_avg = df["volume_shares"].rolling(window=window).mean()
    return df["volume_shares"] / volume_avg.replace(0, np.nan)


def compute_trade_intensity(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """Compute trades per minute"""
    return df["trade_count"].rolling(window=window).sum() / window


def compute_avg_trade_size(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """Compute average trade size"""
    return df["volume_shares"].rolling(window=window).mean() / df["trade_count"].rolling(window=window).mean().replace(0, np.nan)


def compute_buy_sell_ratio(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """Compute buy/sell volume ratio"""
    buy_volume = df[df["side"] == "BUY"]["volume_shares"].rolling(window=window).sum()
    sell_volume = df[df["side"] == "SELL"]["volume_shares"].rolling(window=window).sum()
    return buy_volume / sell_volume.replace(0, np.nan)


def compute_all_features(
    df: pd.DataFrame,
    momentum_periods: list[int] = [1, 3, 5],
    volatility_window: int = 20,
) -> pd.DataFrame:
    """Compute all Polymarket features"""
    features = pd.DataFrame(index=df.index)

    for period in momentum_periods:
        features[f"odds_momentum_{period}"] = compute_odds_momentum(df, period)

    features["odds_volatility"] = compute_odds_volatility(df, volatility_window)
    features["odds_range"] = compute_odds_range(df)
    features["spread"] = compute_spread(df)
    features["spread_mean"] = compute_spread_mean(df)
    features["spread_volatility"] = compute_spread_volatility(df, volatility_window)
    features["imbalance"] = compute_imbalance(df)
    features["imbalance_momentum"] = compute_imbalance_momentum(df)
    features["imbalance_volatility"] = compute_imbalance_volatility(df, volatility_window)
    features["volume_momentum"] = compute_volume_momentum(df)

    return features
