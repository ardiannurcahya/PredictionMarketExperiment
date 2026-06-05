"""Dataset builder configuration.

Pydantic models for ClickHouse + dataset settings.

Config is resolved in this priority order (highest wins):
  1. Environment variables (CLICKHOUSE_HOST, CLICKHOUSE_PORT, etc.)
  2. config.yaml file
  3. Pydantic defaults

Environment variables:
  CLICKHOUSE_HOST          ClickHouse server hostname
  CLICKHOUSE_PORT          ClickHouse HTTP port (default 8123)
  CLICKHOUSE_DB            Database name (default 'polymarket')
  CLICKHOUSE_USER          Username (default 'default')
  CLICKHOUSE_PASSWORD      Password (default '')
  DATASET_OUTPUT_DIR       Output directory for built datasets
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

FEATURE_NAMES: list[str] = [
    # odds group (11)
    "odds_level",
    "odds_momentum_1",
    "odds_momentum_3",
    "odds_momentum_5",
    "odds_volatility_10",
    "odds_volatility_20",
    "odds_ema",
    "odds_ema_fast",
    "odds_ema_crossover",
    "odds_path_smoothness",
    "resolution_convergence",
    # microstructure group (10)
    "effective_spread",
    "quoted_spread",
    "relative_spread",
    "order_flow_imbalance",
    "trade_intensity",
    "avg_trade_size",
    "trade_size_skew",
    "orderbook_imbalance",
    "quote_intensity",
    "price_impact_kyle",
    # btc group (4)
    "btc_price",
    "btc_return_1m",
    "btc_return_5m",
    "btc_volatility_60m",
    # cross_market group (2)
    "up_down_spread",
    "up_down_prob_sum",
]

AUDIT_COLUMNS: list[str] = [
    "timestamp",
    "market_id",
    "outcome",
    "timeframe",
    "market_start",
    "market_end",
    "time_to_resolution",
    "hour_of_day",
    "day_of_week",
    "time_normalized",
    "btc_price_open",
    "btc_price_close",
    "feature_fill_ratio",
]

TIMEFRAME_DURATIONS: dict[str, int] = {"5m": 300, "15m": 900}


class ClickHouseConfig(BaseModel):
    host: str = "localhost"
    port: int = 8123
    database: str = "polymarket"
    username: str = "default"
    password: str = ""


class SplitConfig(BaseModel):
    train_days: int = 7
    val_days: int = 1
    test_days: int = 1
    min_samples: int = 50


class DatasetConfig(BaseModel):
    output_dir: str = "data/datasets"
    timeframes: list[str] = Field(default_factory=lambda: ["5m", "15m"])
    min_samples_for_training: int = 100
    # Set min_days_for_training=30 in production once 30 days of data accumulate
    min_days_for_training: int = 1
    min_feature_fill_ratio: float = 0.8
    gap_seconds: int = 0
    pre_window_offset_seconds: int = 0
    min_elapsed_seconds: int = 0
    feature_names: list[str] = Field(default_factory=lambda: FEATURE_NAMES)
    audit_columns: list[str] = Field(default_factory=lambda: AUDIT_COLUMNS)
    split: SplitConfig = Field(default_factory=SplitConfig)
    formats: list[str] = Field(default_factory=lambda: ["parquet", "feather"])


class Config(BaseModel):
    clickhouse: ClickHouseConfig = Field(default_factory=ClickHouseConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)


def load_config(path: Optional[str] = None) -> Config:
    """Load config from YAML file, then apply environment variable overrides.

    Environment variables always take precedence over the config file.
    If no file is found at ``path``, defaults are used.
    """
    data: dict = {}

    # Resolve file path
    if path is None:
        default = Path(__file__).parent.parent / "config.yaml"
        if default.exists():
            path = str(default)

    if path:
        with open(path) as f:
            data = yaml.safe_load(f) or {}

    # Deep-merge environment variable overrides into the clickhouse section
    ch: dict = dict(data.get("clickhouse", {}))
    if v := os.getenv("CLICKHOUSE_HOST"):
        ch["host"] = v
    if v := os.getenv("CLICKHOUSE_PORT"):
        ch["port"] = int(v)
    if v := os.getenv("CLICKHOUSE_DB"):
        ch["database"] = v
    if v := os.getenv("CLICKHOUSE_USER"):
        ch["username"] = v
    if v := os.getenv("CLICKHOUSE_PASSWORD"):
        ch["password"] = v
    if ch:
        data["clickhouse"] = ch

    # Dataset overrides
    ds: dict = dict(data.get("dataset", {}))
    if v := os.getenv("DATASET_OUTPUT_DIR"):
        ds["output_dir"] = v
    if ds:
        data["dataset"] = ds

    return Config(**data)
