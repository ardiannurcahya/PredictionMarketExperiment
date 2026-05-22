"""Tests for src/exporter.py"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.exporter import (
    export_dataset,
    export_to_feather,
    export_to_parquet,
    load_from_feather,
    load_from_parquet,
)


def _sample_df(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min"),
        "market_id": [f"m{i:03d}" for i in range(n)],
        "feature_a": np.random.rand(n),
        "feature_b": np.random.rand(n),
        "label": np.random.randint(0, 2, n),
    })


# ── parquet ───────────────────────────────────────────────────────────────────

def test_export_parquet_creates_file():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_to_parquet(df, f"{tmp}/test.parquet")
        assert path.exists()
        assert path.suffix == ".parquet"


def test_parquet_round_trip():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_to_parquet(df, f"{tmp}/test.parquet")
        loaded = load_from_parquet(str(path))
        assert len(loaded) == len(df)
        assert set(loaded.columns) == set(df.columns)


def test_parquet_column_subset():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_to_parquet(df, f"{tmp}/test.parquet")
        loaded = load_from_parquet(str(path), columns=["market_id", "label"])
        assert list(loaded.columns) == ["market_id", "label"]


# ── feather ───────────────────────────────────────────────────────────────────

def test_export_feather_creates_file():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_to_feather(df, f"{tmp}/test.feather")
        assert path.exists()


def test_feather_round_trip():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_to_feather(df, f"{tmp}/test.feather")
        loaded = load_from_feather(str(path))
        assert len(loaded) == len(df)


# ── export_dataset ─────────────────────────────────────────────────────────────

def test_export_dataset_parquet():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        paths = export_dataset(df, tmp, "train", format="parquet")
        assert len(paths) == 1
        assert paths[0].exists()


def test_export_dataset_feather():
    df = _sample_df()
    with tempfile.TemporaryDirectory() as tmp:
        paths = export_dataset(df, tmp, "val", format="feather")
        assert len(paths) == 1
        assert paths[0].exists()


def test_export_dataset_partitioned():
    df = _sample_df()
    df["timeframe"] = ["5m"] * 10 + ["15m"] * 10
    with tempfile.TemporaryDirectory() as tmp:
        paths = export_dataset(df, tmp, "dataset", format="parquet", partition_by="timeframe")
        assert len(paths) == 2
        partition_names = {p.parent.name for p in paths}
        assert "timeframe=5m" in partition_names
        assert "timeframe=15m" in partition_names


def test_export_creates_parent_dirs():
    df = _sample_df(5)
    with tempfile.TemporaryDirectory() as tmp:
        nested = f"{tmp}/deep/nested/dir"
        paths = export_dataset(df, nested, "test", format="parquet")
        assert paths[0].exists()
