"""Shared test fixtures for dataset-builder tests."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.builder import DatasetBuilder
from src.config import FEATURE_NAMES, Config

# ── Data fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def sample_labels_df() -> pd.DataFrame:
    """Three resolved markets with alternating UP/DOWN winners."""
    base = datetime(2024, 1, 1, 12, 0)
    rows = []
    for i in range(3):
        start = base + timedelta(minutes=i * 5)
        end = start + timedelta(minutes=5)
        rows.append(
            {
                "market_id": f"market_{i:03d}",
                "timeframe": "5m",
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


@pytest.fixture
def sample_features_df(sample_labels_df: pd.DataFrame) -> pd.DataFrame:
    """One snapshot per market/outcome — all 27 features, 60s before resolution."""
    base = datetime(2024, 1, 1, 12, 0)
    rows = []
    for i in range(len(sample_labels_df)):
        market_end = base + timedelta(minutes=(i + 1) * 5)
        as_of = market_end - timedelta(seconds=60)
        for outcome in ("UP", "DOWN"):
            for fname in FEATURE_NAMES:
                rows.append(
                    {
                        "as_of": as_of,
                        "market_id": f"market_{i:03d}",
                        "outcome": outcome,
                        "timeframe": "5m",
                        "feature_name": fname,
                        "feature_value": float(np.random.uniform(0.01, 0.99)),
                    }
                )
    df = pd.DataFrame(rows)
    df["as_of"] = pd.to_datetime(df["as_of"])
    return df


@pytest.fixture
def sample_config() -> Config:
    """Config with default settings (min_days_for_training=1)."""
    return Config()


@pytest.fixture
def mock_fetcher(sample_labels_df: pd.DataFrame, sample_features_df: pd.DataFrame) -> MagicMock:
    """A mock ClickHouseFetcher pre-loaded with sample data."""
    fetcher = MagicMock()
    fetcher.fetch_labels.return_value = sample_labels_df
    fetcher.fetch_features_eav.return_value = sample_features_df
    return fetcher


@pytest.fixture
def sample_builder(mock_fetcher: MagicMock, sample_config: Config) -> DatasetBuilder:
    """DatasetBuilder wired with mock fetcher and default config."""
    return DatasetBuilder(mock_fetcher, sample_config)


@pytest.fixture
def sample_dataset(sample_builder: DatasetBuilder) -> pd.DataFrame:
    """Pre-built dataset from sample fixtures."""
    return sample_builder.build_dataset("5m")
