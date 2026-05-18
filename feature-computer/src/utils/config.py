"""Configuration loading with environment variable substitution."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _resolve_env(value: str) -> str:
    """Resolve ${VAR:-default} patterns in a string value."""

    def _replace(match):
        expr = match.group(1)
        if ":-" in expr:
            var, default = expr.split(":-", 1)
            return os.getenv(var, default)
        return os.getenv(expr, "")

    return _ENV_VAR_RE.sub(_replace, value)


def _resolve_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _resolve_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_dict(v) for v in obj]
    if isinstance(obj, str):
        return _resolve_env(obj)
    return obj


@dataclass
class RedisConfig:
    url: str = "redis://localhost:6379"
    streams: dict = field(default_factory=lambda: {
        "trades": "market:trades",
        "orderbook": "market:orderbook",
        "candles": "market:candles",
    })
    consumer_group: str = "feature-computer"
    consumer_name: str = "feature-computer-1"
    feature_cache_prefix: str = "feature"
    feature_cache_ttl_seconds: int = 7200
    checkpoint_stream: str = "market:feature_checkpoint"


@dataclass
class ClickHouseConfig:
    url: str = "http://localhost:8123"
    database: str = "polymarket"
    username: str = "default"
    password: str = ""
    batch_size: int = 100
    flush_interval_seconds: int = 5
    features_table: str = "features_eav"


@dataclass
class BTCConfig:
    enabled: bool = True
    source: str = "binance"
    symbol: str = "BTCUSDT"
    interval: str = "1m"
    poll_interval_seconds: int = 60
    base_url: str = "https://api.binance.com"
    fallback_url: str = "https://api.coinbase.com"
    chainlink_oracle: str = "0xF4030086522a5bEEa4988F8cA5B36dbC97BeE88c"
    btc_prices_table: str = "btc_prices"


@dataclass
class LabelingConfig:
    enabled: bool = True
    poll_interval_seconds: int = 60
    labels_table: str = "labels"
    min_oracle_confirmations: int = 1


@dataclass
class ComputationConfig:
    stream_batch_size: int = 100
    stream_block_ms: int = 5000
    checkpoint_interval_seconds: int = 30
    metrics_log_interval_seconds: int = 60
    stale_state_timeout_seconds: int = 7200


@dataclass
class MonitoringConfig:
    enabled: bool = True
    metrics_port: int = 9105
    health_check_interval_seconds: int = 10


@dataclass
class LoggingConfig:
    level: str = "info"
    format: str = "json"
    output: str = "stdout"


@dataclass
class FeatureComputerConfig:
    redis: RedisConfig = field(default_factory=RedisConfig)
    clickhouse: ClickHouseConfig = field(default_factory=ClickHouseConfig)
    btc: BTCConfig = field(default_factory=BTCConfig)
    labeling: LabelingConfig = field(default_factory=LabelingConfig)
    computation: ComputationConfig = field(default_factory=ComputationConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def load_config(config_path: Optional[str] = None) -> FeatureComputerConfig:
    if config_path is None:
        config_path = os.getenv("FEATURE_CONFIG_PATH", "config/feature_config.yaml")

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    resolved = _resolve_dict(raw)

    return FeatureComputerConfig(
        redis=RedisConfig(**resolved.get("redis", {})),
        clickhouse=ClickHouseConfig(**resolved.get("clickhouse", {})),
        btc=BTCConfig(**resolved.get("btc", {})),
        labeling=LabelingConfig(**resolved.get("labeling", {})),
        computation=ComputationConfig(**resolved.get("computation", {})),
        monitoring=MonitoringConfig(**resolved.get("monitoring", {})),
        logging=LoggingConfig(**resolved.get("logging", {})),
    )
