"""Tests for src/splitter.py"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.splitter import (
    build_time_based_splits,
    expanding_window_split,
    split_features_labels,
    walk_forward_split,
)


def _make_df(n: int) -> pd.DataFrame:
    return pd.DataFrame({"x": range(n), "y": range(n, 2 * n)})


def _make_time_df(n_days: int, rows_per_day: int = 10) -> pd.DataFrame:
    timestamps = []
    base = pd.Timestamp("2024-01-01")
    for day in range(n_days):
        for _ in range(rows_per_day):
            timestamps.append(base + timedelta(days=day))
    return pd.DataFrame({
        "timestamp": timestamps,
        "x": np.random.rand(n_days * rows_per_day),
        "label": np.random.randint(0, 2, n_days * rows_per_day),
    })


# ── walk_forward_split ────────────────────────────────────────────────────────

def test_walk_forward_sizes():
    df = _make_df(10)
    splits = list(walk_forward_split(df, train_size=5, val_size=2, test_size=2, step_size=1))
    assert len(splits) > 0
    train, val, test = splits[0]
    assert len(train) == 5
    assert len(val) == 2
    assert len(test) == 2


def test_walk_forward_no_overlap():
    df = _make_df(20)
    for train, val, test in walk_forward_split(df, train_size=5, val_size=2, test_size=2):
        train_idx = set(train.index)
        val_idx = set(val.index)
        test_idx = set(test.index)
        assert train_idx.isdisjoint(val_idx)
        assert val_idx.isdisjoint(test_idx)
        assert train_idx.isdisjoint(test_idx)


def test_walk_forward_advances_by_step():
    df = _make_df(20)
    splits = list(walk_forward_split(df, train_size=5, val_size=2, test_size=2, step_size=3))
    if len(splits) >= 2:
        first_train_start = splits[0][0].index[0]
        second_train_start = splits[1][0].index[0]
        assert second_train_start - first_train_start == 3


def test_walk_forward_insufficient_data():
    df = _make_df(5)
    splits = list(walk_forward_split(df, train_size=10, val_size=2, test_size=2))
    assert splits == []


# ── expanding_window_split ────────────────────────────────────────────────────

def test_expanding_window_grows():
    df = _make_df(30)
    splits = list(expanding_window_split(df, min_train_size=10, val_size=2, test_size=2, step_size=5))
    train_sizes = [len(tr) for tr, _, _ in splits]
    # Each train set should be 5 larger than the previous
    for i in range(1, len(train_sizes)):
        assert train_sizes[i] > train_sizes[i - 1]


def test_expanding_window_val_test_fixed():
    df = _make_df(30)
    for _, val, test in expanding_window_split(df, min_train_size=10, val_size=3, test_size=3):
        assert len(val) == 3
        assert len(test) == 3


# ── split_features_labels ─────────────────────────────────────────────────────

def test_split_features_labels_basic():
    df = pd.DataFrame({"f1": [1, 2], "f2": [3, 4], "label": [0, 1]})
    X, y = split_features_labels(df, "label")
    assert "label" not in X.columns
    assert list(X.columns) == ["f1", "f2"]
    assert list(y) == [0, 1]


def test_split_features_labels_excludes_audit_columns_by_default():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=2),
        "market_id": ["m1", "m2"],
        "btc_price_close": [50010.0, 49990.0],
        "odds_level": [0.4, 0.6],
        "label": [0, 1],
    })
    X, _ = split_features_labels(df, "label")
    assert list(X.columns) == ["odds_level"]


def test_split_features_labels_custom_cols():
    df = pd.DataFrame({"f1": [1], "f2": [2], "f3": [3], "label": [0]})
    X, y = split_features_labels(df, "label", feature_columns=["f1", "f3"])
    assert list(X.columns) == ["f1", "f3"]


# ── build_time_based_splits ───────────────────────────────────────────────────

def test_time_based_splits_returns_list():
    df = _make_time_df(n_days=20, rows_per_day=10)
    splits = build_time_based_splits(df, train_days=7, val_days=1, test_days=1, min_samples=1)
    assert isinstance(splits, list)


def test_time_based_splits_no_overlap():
    df = _make_time_df(n_days=20, rows_per_day=5)
    splits = build_time_based_splits(df, train_days=7, val_days=1, test_days=1, min_samples=1)
    for train, val, test in splits:
        if len(train) > 0 and len(val) > 0 and len(test) > 0:
            t_max = pd.to_datetime(train["timestamp"]).max()
            v_min = pd.to_datetime(val["timestamp"]).min()
            v_max = pd.to_datetime(val["timestamp"]).max()
            te_min = pd.to_datetime(test["timestamp"]).min()
            assert t_max < v_min or t_max.date() < v_min.date()
            assert v_max < te_min or v_max.date() < te_min.date()


def test_time_based_empty_df():
    df = pd.DataFrame({"timestamp": [], "x": [], "label": []})
    splits = build_time_based_splits(df)
    assert splits == []


def test_time_based_insufficient_data():
    df = _make_time_df(n_days=5, rows_per_day=3)
    splits = build_time_based_splits(df, train_days=7, val_days=2, test_days=2, min_samples=1)
    assert splits == []
