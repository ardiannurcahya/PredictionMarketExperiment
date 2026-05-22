"""Tests for src/labeler.py"""
import numpy as np
import pandas as pd
import pytest

from src.labeler import (
    align_labels_with_features,
    create_binary_label,
    create_multi_class_label,
    create_return_label,
    label_for_outcome,
    label_from_resolution,
    validate_label_balance,
    validate_no_future_leakage,
)


# ── create_binary_label ────────────────────────────────────────────────────────

def _price_df(prices: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"midpoint": prices})


def test_binary_label_upward_trend():
    df = _price_df([0.4, 0.5, 0.6, 0.7, 0.8])
    labels = create_binary_label(df)
    # Trend up: all 1 except last (NaN → 0 via astype)
    assert labels.iloc[0] == 1
    assert labels.iloc[3] == 1


def test_binary_label_downward_trend():
    df = _price_df([0.8, 0.7, 0.6, 0.5, 0.4])
    labels = create_binary_label(df)
    assert labels.iloc[0] == 0
    assert labels.iloc[3] == 0


def test_binary_label_length():
    df = _price_df([0.5, 0.6, 0.7])
    labels = create_binary_label(df)
    assert len(labels) == 3


# ── create_return_label ────────────────────────────────────────────────────────

def test_return_label_positive():
    df = _price_df([1.0, 1.1, 1.2])
    returns = create_return_label(df)
    assert returns.iloc[0] == pytest.approx(0.1, rel=1e-5)


def test_return_label_negative():
    df = _price_df([1.2, 1.1, 1.0])
    returns = create_return_label(df)
    assert returns.iloc[0] < 0


# ── create_multi_class_label ───────────────────────────────────────────────────

def test_multi_class_up():
    df = _price_df([1.0, 1.02, 1.04])
    labels = create_multi_class_label(df, threshold=0.01)
    assert labels.iloc[0] == 1  # +2% > threshold


def test_multi_class_down():
    df = _price_df([1.0, 0.98, 0.96])
    labels = create_multi_class_label(df, threshold=0.01)
    assert labels.iloc[0] == -1  # -2% < -threshold


def test_multi_class_flat():
    df = _price_df([1.0, 1.005, 1.0])
    labels = create_multi_class_label(df, threshold=0.01)
    assert labels.iloc[0] == 0  # +0.5% < threshold


# ── align_labels_with_features ─────────────────────────────────────────────────

def test_align_drops_nan_labels():
    features = pd.DataFrame({"f1": [1, 2, 3, 4]})
    labels = pd.Series([1, np.nan, 0, 1])
    X, y = align_labels_with_features(features, labels)
    assert len(X) == 3
    assert len(y) == 3
    assert y.isna().sum() == 0


def test_align_preserves_order():
    features = pd.DataFrame({"f1": [10, 20, 30]})
    labels = pd.Series([1, np.nan, 0])
    X, y = align_labels_with_features(features, labels)
    assert list(X["f1"]) == [10, 30]


# ── label_from_resolution ─────────────────────────────────────────────────────

def test_label_from_resolution_up():
    assert label_from_resolution("UP") == 1
    assert label_from_resolution("up") == 1


def test_label_from_resolution_down():
    assert label_from_resolution("DOWN") == 0
    assert label_from_resolution("down") == 0


# ── label_for_outcome ─────────────────────────────────────────────────────────

def test_label_for_outcome_match():
    assert label_for_outcome("UP", "UP") == 1
    assert label_for_outcome("DOWN", "DOWN") == 1


def test_label_for_outcome_mismatch():
    assert label_for_outcome("UP", "DOWN") == 0
    assert label_for_outcome("DOWN", "UP") == 0


# ── validate_label_balance ────────────────────────────────────────────────────

def test_balanced_labels():
    labels = pd.Series([0, 1, 0, 1, 0, 1])
    stats = validate_label_balance(labels)
    assert stats["balanced"] is True
    assert stats["positive_rate"] == pytest.approx(0.5)


def test_imbalanced_labels():
    labels = pd.Series([0] * 9 + [1])  # 10% positive
    stats = validate_label_balance(labels)
    assert stats["balanced"] is False


def test_empty_labels():
    stats = validate_label_balance(pd.Series([], dtype=int))
    assert stats["balanced"] is False
    assert stats["n"] == 0


# ── validate_no_future_leakage ────────────────────────────────────────────────

def test_no_leakage():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01 00:01:00", "2024-01-01 00:04:00"]),
        "market_end": pd.to_datetime(["2024-01-01 00:05:00", "2024-01-01 00:05:00"]),
    })
    assert validate_no_future_leakage(df, pd.Series([1, 0])) is True


def test_leakage_detected():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01 00:05:01"]),  # AFTER market_end
        "market_end": pd.to_datetime(["2024-01-01 00:05:00"]),
    })
    assert validate_no_future_leakage(df, pd.Series([1])) is False
