"""Data models for the feature computer."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Outcome(str, Enum):
    UP = "UP"
    DOWN = "DOWN"


class Timeframe(str, Enum):
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class TradeEvent:
    market_id: str
    outcome: str
    price: float
    size: float
    side: str
    trade_id: str
    timestamp: datetime


@dataclass
class OrderbookEvent:
    market_id: str
    outcome: str
    best_bid: float
    best_ask: float
    bid_size: float
    ask_size: float
    midpoint: float
    spread: float
    timestamp: datetime


@dataclass
class CandleEvent:
    market_id: str
    outcome: str
    timeframe: str
    open_odds: float
    high_odds: float
    low_odds: float
    close_odds: float
    volume_shares: float
    midpoint: float
    timestamp: datetime


@dataclass
class ComputedFeature:
    name: str
    value: float
    version: str
    group: str
    as_of: datetime


@dataclass
class FeatureSet:
    """A set of computed features for one market/outcome/timeframe at one point in time."""
    market_id: str
    outcome: str
    timeframe: str
    as_of: datetime
    features: dict[str, ComputedFeature] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {name: f.value for name, f in self.features.items()}

    def to_eav_rows(self) -> list[dict]:
        return [
            {
                "as_of": self.as_of,
                "market_id": self.market_id,
                "outcome": self.outcome,
                "timeframe": self.timeframe,
                "feature_name": f.name,
                "feature_value": f.value,
                "feature_version": f.version,
                "feature_group": f.group,
            }
            for f in self.features.values()
        ]


@dataclass
class BTCCandle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    source: str


@dataclass
class MarketLabel:
    market_id: str
    timeframe: str
    market_start: datetime
    market_end: datetime
    btc_price_open: float
    btc_price_close: float
    btc_price_source: str
    label: int  # 0 or 1
    resolution_confirmed_at: datetime
    oracle_delay_seconds: int
    label_generated_at: datetime


@dataclass
class FeatureDefinition:
    name: str
    version: str
    group: str
    description: str
    inputs: list[str]
    computation: str
    params: dict = field(default_factory=dict)
    output_type: str = "float64"
    valid_range: list = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
