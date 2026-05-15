"""Configuration module for candle engine."""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class RedisConfig(BaseModel):
    """Redis configuration."""
    url: str = "redis://localhost:6379"
    streams: dict[str, str] = Field(default_factory=lambda: {
        "trades": "market:trades",
        "orderbook": "market:orderbook",
        "candles": "market:candles",
        "market_state": "market:state",
    })
    consumer_group: str = "candle-engine"
    consumer_name: str = "candle-engine-1"


class ClickHouseConfig(BaseModel):
    """ClickHouse configuration."""
    url: str = "http://localhost:8123"
    database: str = "polymarket"
    username: str = "default"
    password: str = ""
    batch_size: int = 100
    flush_interval_seconds: int = 5


class TimeframeConfig(BaseModel):
    """Timeframe configuration."""
    interval_seconds: int
    description: str


class AggregationConfig(BaseModel):
    """Aggregation settings."""
    buffer_size: int = 100
    check_interval: int = 10
    stale_timeout: int = 300
    publish_realtime: bool = True


class MarketStateConfig(BaseModel):
    """Market state tracking settings."""
    update_interval: int = 30
    track_open_interest: bool = True
    track_volume_24h: bool = True
    track_time_to_resolution: bool = True


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "info"
    format: str = "json"
    output: str = "stdout"


class MonitoringConfig(BaseModel):
    """Monitoring configuration."""
    enabled: bool = True
    metrics_port: int = 9101


class CandleConfig(BaseModel):
    """Main candle engine configuration."""
    timeframes: dict[str, TimeframeConfig] = Field(default_factory=lambda: {
        "5m": TimeframeConfig(interval_seconds=300, description="5-minute candles"),
        "15m": TimeframeConfig(interval_seconds=900, description="15-minute candles"),
        "1h": TimeframeConfig(interval_seconds=3600, description="1-hour candles"),
    })
    redis: RedisConfig = Field(default_factory=RedisConfig)
    clickhouse: ClickHouseConfig = Field(default_factory=ClickHouseConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    market_state: MarketStateConfig = Field(default_factory=MarketStateConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


def load_config(config_path: str | None = None) -> CandleConfig:
    """Load configuration from YAML file and environment variables."""
    load_dotenv()

    if config_path is None:
        config_path = os.getenv(
            "CANDLE_CONFIG_PATH",
            str(Path(__file__).parent.parent.parent / "config" / "candle_config.yaml")
        )

    config_data: dict[str, Any] = {}
    
    if Path(config_path).exists():
        with open(config_path, "r") as f:
            config_data = yaml.safe_load(f) or {}

    # Override with environment variables
    if redis_url := os.getenv("REDIS_URL"):
        config_data.setdefault("redis", {})["url"] = redis_url

    if ch_url := os.getenv("CLICKHOUSE_URL"):
        config_data.setdefault("clickhouse", {})["url"] = ch_url

    if ch_db := os.getenv("CLICKHOUSE_DATABASE"):
        config_data.setdefault("clickhouse", {})["database"] = ch_db

    if ch_user := os.getenv("CLICKHOUSE_USERNAME"):
        config_data.setdefault("clickhouse", {})["username"] = ch_user

    if ch_pass := os.getenv("CLICKHOUSE_PASSWORD"):
        config_data.setdefault("clickhouse", {})["password"] = ch_pass

    if log_level := os.getenv("LOG_LEVEL"):
        config_data.setdefault("logging", {})["level"] = log_level

    return CandleConfig(**config_data)
