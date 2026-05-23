"""Midprice calculator for orderbook data."""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from ..utils.logger import get_logger
from ..utils.models import OrderbookEvent

logger = get_logger(__name__)


@dataclass
class MidpriceData:
    """Calculated midprice data."""
    market_id: str
    outcome: str
    midpoint: float
    spread: float
    spread_pct: float
    best_bid: float
    best_ask: float
    bid_size: float
    ask_size: float
    imbalance: float
    timestamp: datetime


class MidpriceCalculator:
    """Calculate midprice and spread metrics from orderbook data."""

    def __init__(self) -> None:
        # Latest orderbook state per market
        self.latest_orderbooks: dict[tuple[str, str], OrderbookEvent] = {}
        # Historical spreads for volatility calculation
        self.spread_history: dict[tuple[str, str], list[float]] = {}
        self.max_history_size: int = 100

    def calculate(self, orderbook: OrderbookEvent) -> MidpriceData:
        """Calculate midprice and related metrics from orderbook."""
        key = (orderbook.market_id, orderbook.outcome)
        
        # Update latest orderbook
        self.latest_orderbooks[key] = orderbook
        
        # Calculate midpoint
        midpoint = round((orderbook.best_bid + orderbook.best_ask) / 2.0, 10)
        
        # Calculate spread
        spread = round(orderbook.best_ask - orderbook.best_bid, 10)
        
        # Calculate spread percentage
        spread_pct = (spread / midpoint * 100) if midpoint > 0 else 0.0
        
        # Calculate order imbalance
        total_size = orderbook.bid_size + orderbook.ask_size
        imbalance = (
            (orderbook.bid_size - orderbook.ask_size) / total_size
            if total_size > 0
            else 0.0
        )
        
        # Track spread history
        if key not in self.spread_history:
            self.spread_history[key] = []
        self.spread_history[key].append(spread)
        if len(self.spread_history[key]) > self.max_history_size:
            self.spread_history[key].pop(0)

        return MidpriceData(
            market_id=orderbook.market_id,
            outcome=orderbook.outcome,
            midpoint=midpoint,
            spread=spread,
            spread_pct=spread_pct,
            best_bid=orderbook.best_bid,
            best_ask=orderbook.best_ask,
            bid_size=orderbook.bid_size,
            ask_size=orderbook.ask_size,
            imbalance=imbalance,
            timestamp=orderbook.timestamp,
        )

    def get_latest_midpoint(self, market_id: str, outcome: str) -> Optional[float]:
        """Get latest midpoint for a market."""
        key = (market_id, outcome)
        if key in self.latest_orderbooks:
            orderbook = self.latest_orderbooks[key]
            return round((orderbook.best_bid + orderbook.best_ask) / 2.0, 10)
        return None

    def get_spread_volatility(self, market_id: str, outcome: str) -> Optional[float]:
        """Calculate spread volatility (standard deviation)."""
        import numpy as np
        
        key = (market_id, outcome)
        if key not in self.spread_history or not self.spread_history[key]:
            return None
        
        return float(np.std(self.spread_history[key]))

    def get_avg_spread(self, market_id: str, outcome: str) -> Optional[float]:
        """Calculate average spread."""
        key = (market_id, outcome)
        if key not in self.spread_history or not self.spread_history[key]:
            return None
        
        return sum(self.spread_history[key]) / len(self.spread_history[key])

    def get_latest_orderbook(self, market_id: str, outcome: str) -> Optional[OrderbookEvent]:
        """Get latest orderbook for a market."""
        key = (market_id, outcome)
        return self.latest_orderbooks.get(key)

    def clear_history(self, market_id: Optional[str] = None, outcome: Optional[str] = None) -> None:
        """Clear spread history."""
        if market_id and outcome:
            key = (market_id, outcome)
            self.spread_history.pop(key, None)
        else:
            self.spread_history.clear()
