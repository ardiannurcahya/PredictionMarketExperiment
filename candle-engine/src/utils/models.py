"""Data models for candle engine."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Timeframe(str, Enum):
    """Timeframe enum matching ClickHouse schema."""
    FIVE_MIN = "5m"
    FIFTEEN_MIN = "15m"
    ONE_HOUR = "1h"

    @property
    def seconds(self) -> int:
        """Get timeframe in seconds."""
        mapping = {
            Timeframe.FIVE_MIN: 300,
            Timeframe.FIFTEEN_MIN: 900,
            Timeframe.ONE_HOUR: 3600,
        }
        return mapping[self]

    @property
    def clickhouse_value(self) -> int:
        """Get ClickHouse enum value."""
        mapping = {
            Timeframe.FIVE_MIN: 1,
            Timeframe.FIFTEEN_MIN: 2,
            Timeframe.ONE_HOUR: 3,
        }
        return mapping[self]


class Outcome(str, Enum):
    """Outcome enum."""
    UP = "UP"
    DOWN = "DOWN"

    @property
    def clickhouse_value(self) -> int:
        """Get ClickHouse enum value."""
        return 1 if self == Outcome.UP else 0


@dataclass
class TradeEvent:
    """Trade event from Redis stream."""
    market_id: str
    outcome: str
    price: float
    size: float
    side: str
    trade_id: str
    timestamp: datetime


@dataclass
class OrderbookEvent:
    """Orderbook event from Redis stream."""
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
class Candle:
    """OHLCV candle data."""
    timestamp: datetime
    market_id: str
    outcome: str
    timeframe: str
    open_odds: float
    high_odds: float
    low_odds: float
    close_odds: float
    volume_shares: float
    midpoint: float
    trade_count: int = 0
    is_complete: bool = False

    def update_with_trade(self, trade: TradeEvent) -> None:
        """Update candle with new trade data."""
        self.high_odds = max(self.high_odds, trade.price)
        self.low_odds = min(self.low_odds, trade.price)
        self.close_odds = trade.price
        self.volume_shares += trade.size
        self.trade_count += 1

    def update_with_orderbook(self, orderbook: OrderbookEvent) -> None:
        """Update candle with orderbook data."""
        self.midpoint = orderbook.midpoint


@dataclass
class MarketState:
    """Market state tracking data."""
    market_id: str
    outcome: str
    current_odds: float = 0.0
    midpoint: float = 0.0
    spread: float = 0.0
    volume_24h: float = 0.0
    open_interest: float = 0.0
    time_to_resolution: Optional[float] = None
    last_trade_time: Optional[datetime] = None
    last_update: datetime = field(default_factory=datetime.utcnow)

    def update_from_trade(self, trade: TradeEvent) -> None:
        """Update state from trade event."""
        self.current_odds = trade.price
        self.last_trade_time = trade.timestamp
        self.last_update = datetime.utcnow()

    def update_from_orderbook(self, orderbook: OrderbookEvent) -> None:
        """Update state from orderbook event."""
        self.midpoint = orderbook.midpoint
        self.spread = orderbook.spread
        self.best_bid = orderbook.best_bid
        self.best_ask = orderbook.best_ask
        self.last_update = datetime.utcnow()


@dataclass
class AggregatedCandle:
    """Candle ready for ClickHouse insertion."""
    timestamp: datetime
    market_id: str
    outcome: str
    timeframe: str
    open_odds: float
    high_odds: float
    low_odds: float
    close_odds: float
    volume_shares: float
    midpoint: float

    def to_clickhouse_tuple(self) -> tuple:
        """Convert to ClickHouse insert tuple."""
        return (
            self.timestamp,
            self.market_id,
            self.outcome,
            self.timeframe,
            self.open_odds,
            self.high_odds,
            self.low_odds,
            self.close_odds,
            self.volume_shares,
            self.midpoint,
        )
