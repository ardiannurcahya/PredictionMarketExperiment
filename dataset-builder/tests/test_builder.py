"""Tests for src/builder.py"""

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.builder import DatasetBuilder
from src.config import FEATURE_NAMES, Config


def _make_labels_df(n: int = 3, timeframe: str = "5m") -> pd.DataFrame:
    """Create a synthetic labels DataFrame."""
    base = datetime(2024, 1, 1, 12, 0)
    rows = []
    for i in range(n):
        start = base + timedelta(minutes=i * 5)
        end = start + timedelta(minutes=5)
        rows.append(
            {
                "market_id": f"market_{i:03d}",
                "timeframe": timeframe,
                "market_start": start,
                "market_end": end,
                "btc_price_open": 50000.0 + i * 10,
                "btc_price_close": 50000.0 + i * 10 + (5 if i % 2 == 0 else -5),
                "label": 1 if i % 2 == 0 else 0,
            }
        )
    df = pd.DataFrame(rows)
    df["market_start"] = pd.to_datetime(df["market_start"])
    df["market_end"] = pd.to_datetime(df["market_end"])
    return df


def _make_features_df(
    market_ids: list[str],
    timeframe: str = "5m",
    snapshot_offset_seconds: int = 60,  # features captured 1m before end
    n_features: int = len(FEATURE_NAMES),
) -> pd.DataFrame:
    """Create a synthetic features_eav DataFrame."""
    base = datetime(2024, 1, 1, 12, 0)
    rows = []
    feature_subset = FEATURE_NAMES[:n_features]
    for i, mid in enumerate(market_ids):
        # market ends at base + (i+1)*5min, features at end - offset
        market_end = base + timedelta(minutes=(i + 1) * 5)
        as_of = market_end - timedelta(seconds=snapshot_offset_seconds)
        for outcome in ("UP", "DOWN"):
            for fname in feature_subset:
                rows.append(
                    {
                        "as_of": as_of,
                        "market_id": mid,
                        "outcome": outcome,
                        "timeframe": timeframe,
                        "feature_name": fname,
                        "feature_value": float(np.random.uniform(0, 1)),
                    }
                )
    df = pd.DataFrame(rows)
    df["as_of"] = pd.to_datetime(df["as_of"])
    return df


def _make_builder(labels_df: pd.DataFrame, features_df: pd.DataFrame, config: Config = None) -> DatasetBuilder:
    """Create a DatasetBuilder with a mocked fetcher."""
    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = labels_df
    fetcher.fetch_features_eav.return_value = features_df
    cfg = config or Config()
    return DatasetBuilder(fetcher, cfg)


# ── build_dataset ─────────────────────────────────────────────────────────────


def test_build_dataset_returns_dataframe():
    labels = _make_labels_df(3)
    features = _make_features_df([f"market_{i:03d}" for i in range(3)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_build_dataset_columns_present():
    labels = _make_labels_df(3)
    features = _make_features_df([f"market_{i:03d}" for i in range(3)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    for col in (
        "timestamp",
        "market_id",
        "outcome",
        "timeframe",
        "time_to_resolution",
        "hour_of_day",
        "day_of_week",
        "time_normalized",
        "feature_fill_ratio",
        "label",
    ):
        assert col in df.columns, f"Missing column: {col}"


def test_build_dataset_two_rows_per_market():
    n = 4
    labels = _make_labels_df(n)
    features = _make_features_df([f"market_{i:03d}" for i in range(n)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    # Each market has UP and DOWN outcomes → 2 rows per market
    assert len(df) == n * 2


def test_build_dataset_empty_on_no_labels():
    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = pd.DataFrame()
    builder = DatasetBuilder(fetcher, Config())
    df = builder.build_dataset("5m")
    assert df.empty


def test_build_dataset_empty_on_no_features():
    labels = _make_labels_df(2)
    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = labels
    fetcher.fetch_features_eav.return_value = pd.DataFrame()
    builder = DatasetBuilder(fetcher, Config())
    df = builder.build_dataset("5m")
    assert df.empty


# ── no future leakage ─────────────────────────────────────────────────────────


def test_no_future_leakage():
    labels = _make_labels_df(5)
    features = _make_features_df([f"market_{i:03d}" for i in range(5)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    ts = pd.to_datetime(df["timestamp"])
    me = pd.to_datetime(df["market_end"])
    assert (ts < me).all(), "Future leakage detected!"


def test_features_after_resolution_excluded():
    """Features with as_of >= market_end must not appear in dataset."""
    labels = _make_labels_df(2)
    # Create features AFTER market ends (future leakage scenario)
    features = _make_features_df(["market_000", "market_001"], snapshot_offset_seconds=-10)
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    # Should be empty — no valid pre-resolution features exist
    assert df.empty


# ── label correctness ─────────────────────────────────────────────────────────


def test_label_up_outcome():
    """For a market where UP wins (label=1), UP outcome row should have label=1."""
    labels = pd.DataFrame(
        {
            "market_id": ["m001"],
            "timeframe": ["5m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [pd.Timestamp("2024-01-01 12:05:00")],
            "btc_price_open": [50000.0],
            "btc_price_close": [50100.0],
            "label": [1],  # UP wins
        }
    )
    features = _make_features_df(["m001"])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    up_row = df[df["outcome"] == "UP"]
    down_row = df[df["outcome"] == "DOWN"]
    assert up_row["label"].iloc[0] == 1
    assert down_row["label"].iloc[0] == 0


def test_label_down_outcome():
    """For a market where DOWN wins (label=0), DOWN outcome row should have label=1."""
    labels = pd.DataFrame(
        {
            "market_id": ["m001"],
            "timeframe": ["5m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [pd.Timestamp("2024-01-01 12:05:00")],
            "btc_price_open": [50000.0],
            "btc_price_close": [49900.0],
            "label": [0],  # DOWN wins
        }
    )
    features = _make_features_df(["m001"])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    up_row = df[df["outcome"] == "UP"]
    down_row = df[df["outcome"] == "DOWN"]
    assert up_row["label"].iloc[0] == 0
    assert down_row["label"].iloc[0] == 1


# ── time features ─────────────────────────────────────────────────────────────


def test_time_features_range():
    labels = _make_labels_df(5)
    features = _make_features_df([f"market_{i:03d}" for i in range(5)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    assert df["hour_of_day"].between(0, 23).all()
    assert df["day_of_week"].between(0, 6).all()
    assert df["time_normalized"].between(0.0, 1.0).all()


def test_time_to_resolution_positive():
    labels = _make_labels_df(3)
    features = _make_features_df([f"market_{i:03d}" for i in range(3)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    assert (df["time_to_resolution"] > 0).all()


def test_to_training_frame_contains_only_features_and_label():
    labels = _make_labels_df(2)
    features = _make_features_df(["market_000", "market_001"])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    train_df = builder.to_training_frame(df)

    assert list(train_df.columns) == FEATURE_NAMES + ["label"]
    assert "btc_price_close" not in train_df.columns
    assert "market_end" not in train_df.columns


def test_feature_order_matches_config():
    labels = _make_labels_df(1)
    features = _make_features_df(["market_000"])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    train_df = builder.to_training_frame(df)

    assert list(train_df.columns[:-1]) == builder.config.dataset.feature_names


def test_low_feature_coverage_skipped():
    labels = _make_labels_df(1)
    features = _make_features_df(["market_000"], n_features=5)
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")

    assert df.empty


# ── validate_dataset ──────────────────────────────────────────────────────────


def test_validate_returns_stats():
    labels = _make_labels_df(4)
    features = _make_features_df([f"market_{i:03d}" for i in range(4)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    stats = builder._validate_dataset(df)
    assert "total_samples" in stats
    assert "label_0" in stats
    assert "label_1" in stats
    assert stats["leakage_rows"] == 0


# ── multiple snapshots (vectorized correctness) ───────────────────────────────


def _make_multi_snapshot_features(
    market_id: str,
    market_end: pd.Timestamp,
    snapshot_offsets_seconds: list[int],
    timeframe: str = "5m",
) -> pd.DataFrame:
    """Create features with multiple snapshots per market — all before market_end."""
    rows = []
    for offset in snapshot_offsets_seconds:
        as_of = market_end - pd.Timedelta(seconds=offset)
        for outcome in ("UP", "DOWN"):
            for fname in FEATURE_NAMES:
                rows.append(
                    {
                        "as_of": as_of,
                        "market_id": market_id,
                        "outcome": outcome,
                        "timeframe": timeframe,
                        "feature_name": fname,
                        "feature_value": float(offset),  # value == offset for easy assertion
                    }
                )
    df = pd.DataFrame(rows)
    df["as_of"] = pd.to_datetime(df["as_of"])
    return df


def test_last_snapshot_before_resolution_is_used():
    """When a market has multiple snapshots, only the latest before market_end is used."""
    market_end = pd.Timestamp("2024-01-01 12:05:00")
    labels = pd.DataFrame(
        {
            "market_id": ["m001"],
            "timeframe": ["5m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [market_end],
            "btc_price_open": [50000.0],
            "btc_price_close": [50100.0],
            "label": [1],
        }
    )
    # Three snapshots: 300s, 120s, 60s before market_end
    # The last (60s offset) should be used → all feature values == 60
    features = _make_multi_snapshot_features("m001", market_end, [300, 120, 60])

    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = labels
    fetcher.fetch_features_eav.return_value = features
    builder = DatasetBuilder(fetcher, Config())
    df = builder.build_dataset("5m")

    assert not df.empty
    up_row = df[df["outcome"] == "UP"].iloc[0]
    # All feature values should be 60 (the latest snapshot offset)
    for feat in FEATURE_NAMES:
        assert up_row[feat] == pytest.approx(60.0), f"Feature {feat} not from latest snapshot"


def test_snapshot_at_market_end_excluded():
    """A snapshot exactly at market_end (not strictly before) must be excluded."""
    market_end = pd.Timestamp("2024-01-01 12:05:00")
    labels = pd.DataFrame(
        {
            "market_id": ["m001"],
            "timeframe": ["5m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [market_end],
            "btc_price_open": [50000.0],
            "btc_price_close": [50100.0],
            "label": [1],
        }
    )
    # One snapshot exactly AT market_end (offset=0 → as_of == market_end)
    # One snapshot 60s before → this is the only valid one
    features_at_end = _make_multi_snapshot_features("m001", market_end, [0])
    features_before = _make_multi_snapshot_features("m001", market_end, [60])
    features = pd.concat([features_at_end, features_before], ignore_index=True)

    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = labels
    fetcher.fetch_features_eav.return_value = features
    builder = DatasetBuilder(fetcher, Config())
    df = builder.build_dataset("5m")

    assert not df.empty
    # Feature values should be 60 (the valid snapshot), NOT 0 (the at-resolution snapshot)
    up_row = df[df["outcome"] == "UP"].iloc[0]
    assert up_row[FEATURE_NAMES[0]] == pytest.approx(60.0)


# ── write_manifest ────────────────────────────────────────────────────────────


def test_write_manifest_creates_file(tmp_path):
    labels = _make_labels_df(4)
    features = _make_features_df([f"market_{i:03d}" for i in range(4)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")

    manifest_path = builder.write_manifest(df, str(tmp_path), "5m", folds=2)
    assert manifest_path.exists()
    assert manifest_path.name == "manifest.json"


def test_write_manifest_contents(tmp_path):
    labels = _make_labels_df(4)
    features = _make_features_df([f"market_{i:03d}" for i in range(4)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    builder.write_manifest(df, str(tmp_path), "5m", folds=3)

    import json

    with open(tmp_path / "manifest.json") as f:
        m = json.load(f)

    assert m["timeframe"] == "5m"
    assert m["total_samples"] == len(df)
    assert m["folds"] == 3
    assert m["leakage_rows"] == 0
    assert "built_at" in m
    assert "config" in m
    assert m["config"]["min_feature_fill_ratio"] == 0.8


def test_write_manifest_empty_dataset(tmp_path):
    """write_manifest on empty df should still create a valid file."""
    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = pd.DataFrame()
    builder = DatasetBuilder(fetcher, Config())
    manifest_path = builder.write_manifest(pd.DataFrame(), str(tmp_path), "5m")
    assert manifest_path.exists()
    import json

    with open(manifest_path) as f:
        m = json.load(f)
    assert m["total_samples"] == 0


# ── describe ──────────────────────────────────────────────────────────────────


def test_describe_returns_expected_keys():
    labels = _make_labels_df(4)
    features = _make_features_df([f"market_{i:03d}" for i in range(4)])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    info = builder.describe(df)

    for key in (
        "total_samples",
        "markets",
        "positive_rate",
        "date_min",
        "date_max",
        "days_covered",
        "avg_fill_ratio",
        "min_fill_ratio",
        "feature_columns_present",
        "feature_columns_expected",
    ):
        assert key in info, f"Missing key: {key}"


def test_describe_empty_df():
    fetcher = MagicMock()
    builder = DatasetBuilder(fetcher, Config())
    info = builder.describe(pd.DataFrame())
    assert info == {"status": "empty"}


# ── to_training_frame edge cases ──────────────────────────────────────────────


def test_to_training_frame_no_nulls():
    labels = _make_labels_df(2)
    features = _make_features_df(["market_000", "market_001"])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    train_df = builder.to_training_frame(df)
    assert not train_df[FEATURE_NAMES].isnull().any().any()


def test_to_training_frame_raises_on_missing_column():
    labels = _make_labels_df(1)
    features = _make_features_df(["market_000"])
    builder = _make_builder(labels, features)
    df = builder.build_dataset("5m")
    df = df.drop(columns=[FEATURE_NAMES[0]])  # remove one feature
    with pytest.raises(ValueError, match="missing required feature columns"):
        builder.to_training_frame(df)


def test_build_dataset_backfills_from_raw_history_when_eav_missing(monkeypatch):
    labels = pd.DataFrame(
        {
            "market_id": ["m15"],
            "timeframe": ["15m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [pd.Timestamp("2024-01-01 12:15:00")],
            "btc_price_open": [50000.0],
            "btc_price_close": [50100.0],
            "label": [1],
        }
    )
    candles = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2024-01-01 12:05:00"),
                pd.Timestamp("2024-01-01 12:10:00"),
            ],
            "market_id": ["m15", "m15"],
            "outcome": ["UP", "DOWN"],
            "timeframe": ["15m", "15m"],
            "open_odds": [0.55, 0.45],
            "high_odds": [0.60, 0.50],
            "low_odds": [0.50, 0.40],
            "close_odds": [0.58, 0.42],
            "volume_shares": [100.0, 120.0],
            "midpoint": [0.58, 0.42],
        }
    )
    orderbook = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2024-01-01 12:06:00"),
                pd.Timestamp("2024-01-01 12:06:00"),
            ],
            "market_id": ["m15", "m15"],
            "outcome": ["UP", "DOWN"],
            "best_bid": [0.57, 0.41],
            "best_ask": [0.59, 0.43],
            "bid_size": [1000.0, 900.0],
            "ask_size": [800.0, 1100.0],
            "midpoint": [0.58, 0.42],
            "spread": [0.02, 0.02],
        }
    )
    trades = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2024-01-01 12:07:00"),
                pd.Timestamp("2024-01-01 12:08:00"),
            ],
            "market_id": ["m15", "m15"],
            "outcome": ["UP", "DOWN"],
            "price": [0.58, 0.42],
            "size": [50.0, 60.0],
            "side": ["BUY", "SELL"],
        }
    )
    btc_prices = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 11:59:00",
                    "2024-01-01 12:00:00",
                    "2024-01-01 12:05:00",
                    "2024-01-01 12:10:00",
                ]
            ),
            "close": [50000.0, 50010.0, 50050.0, 50100.0],
        }
    )

    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = labels
    fetcher.fetch_features_eav.return_value = pd.DataFrame()
    fetcher.fetch_candles.return_value = candles
    fetcher.fetch_orderbook.return_value = orderbook
    fetcher.fetch_trades.return_value = trades
    fetcher.fetch_btc_prices.return_value = btc_prices
    builder = DatasetBuilder(fetcher, Config())

    monkeypatch.setattr("src.builder.compute_feature", lambda *args, **kwargs: 1.0)

    df = builder.build_dataset("15m")

    assert not df.empty
    assert set(df["outcome"]) == {"UP", "DOWN"}
    assert list(builder.to_training_frame(df).columns) == FEATURE_NAMES + ["label"]


def test_pre_window_filtering_limits_features():
    """If pre_window_offset_seconds is set, features must be strictly before market_start - offset."""
    labels = pd.DataFrame(
        {
            "market_id": ["m001"],
            "timeframe": ["5m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [pd.Timestamp("2024-01-01 12:05:00")],
            "btc_price_open": [50000.0],
            "btc_price_close": [50100.0],
            "label": [1],
        }
    )

    # We have two snapshots:
    # 1. 12 minutes before market start (11:48:00)
    # 2. 5 minutes before market start (11:55:00)
    # With pre_window_offset_seconds = 600 (10 minutes), the snapshot at 11:55:00
    # is excluded, and the snapshot at 11:48:00 should be selected.
    features = pd.DataFrame(
        {
            "as_of": [
                pd.Timestamp("2024-01-01 11:48:00"),
                pd.Timestamp("2024-01-01 11:48:00"),
                pd.Timestamp("2024-01-01 11:55:00"),
                pd.Timestamp("2024-01-01 11:55:00"),
            ],
            "market_id": ["m001", "m001", "m001", "m001"],
            "outcome": ["UP", "DOWN", "UP", "DOWN"],
            "timeframe": ["5m", "5m", "5m", "5m"],
            "feature_name": ["odds_level", "odds_level", "odds_level", "odds_level"],
            "feature_value": [0.55, 0.45, 0.60, 0.40],
            "feature_version": ["v1", "v1", "v1", "v1"],
            "feature_group": ["odds", "odds", "odds", "odds"],
        }
    )

    config = Config()
    config.dataset.pre_window_offset_seconds = 600
    config.dataset.min_feature_fill_ratio = 0.0

    builder = _make_builder(labels, features, config=config)
    df = builder.build_dataset("5m")

    assert not df.empty
    assert len(df) == 2
    assert (pd.to_datetime(df["timestamp"]) == pd.Timestamp("2024-01-01 11:48:00")).all()


def test_min_elapsed_seconds_filtering():
    """If min_elapsed_seconds is set, features must be at least min_elapsed_seconds after market_start."""
    labels = pd.DataFrame(
        {
            "market_id": ["m001"],
            "timeframe": ["5m"],
            "market_start": [pd.Timestamp("2024-01-01 12:00:00")],
            "market_end": [pd.Timestamp("2024-01-01 12:05:00")],
            "btc_price_open": [50000.0],
            "btc_price_close": [50100.0],
            "label": [1],
        }
    )

    # We have three snapshots:
    # 1. 30 seconds after market start (12:00:30)
    # 2. 90 seconds after market start (12:01:30)
    # 3. 200 seconds after market start (12:03:20)
    # With min_elapsed_seconds = 60, the snapshot at 12:00:30 is excluded.
    # The latest snapshot that fits remaining rules will be taken.
    features = pd.DataFrame(
        {
            "as_of": [
                pd.Timestamp("2024-01-01 12:00:30"),
                pd.Timestamp("2024-01-01 12:00:30"),
                pd.Timestamp("2024-01-01 12:01:30"),
                pd.Timestamp("2024-01-01 12:01:30"),
                pd.Timestamp("2024-01-01 12:03:20"),
                pd.Timestamp("2024-01-01 12:03:20"),
            ],
            "market_id": ["m001", "m001", "m001", "m001", "m001", "m001"],
            "outcome": ["UP", "DOWN", "UP", "DOWN", "UP", "DOWN"],
            "timeframe": ["5m", "5m", "5m", "5m", "5m", "5m"],
            "feature_name": ["odds_level", "odds_level", "odds_level", "odds_level", "odds_level", "odds_level"],
            "feature_value": [0.55, 0.45, 0.60, 0.40, 0.65, 0.35],
            "feature_version": ["v1", "v1", "v1", "v1", "v1", "v1"],
            "feature_group": ["odds", "odds", "odds", "odds", "odds", "odds"],
        }
    )

    config = Config()
    config.dataset.min_elapsed_seconds = 60
    config.dataset.min_feature_fill_ratio = 0.0

    # Without any other filters, it should select the latest snapshot: 12:03:20
    builder = _make_builder(labels, features, config=config)
    df = builder.build_dataset("5m")

    assert not df.empty
    assert len(df) == 2
    assert (pd.to_datetime(df["timestamp"]) == pd.Timestamp("2024-01-01 12:03:20")).all()

    # Now let's combine with gap_seconds = 120 (remaining seconds must be >= 120).
    # Since market ends at 12:05:00:
    # 12:03:20 leaves 100 seconds (too small, excluded)
    # 12:01:30 leaves 210 seconds (>= 120, valid)
    # 12:00:30 is valid for gap_seconds, but excluded by min_elapsed_seconds = 60.
    # So 12:01:30 should be selected.
    config.dataset.gap_seconds = 120
    builder2 = _make_builder(labels, features, config=config)
    df2 = builder2.build_dataset("5m")

    assert not df2.empty
    assert len(df2) == 2
    assert (pd.to_datetime(df2["timestamp"]) == pd.Timestamp("2024-01-01 12:01:30")).all()
