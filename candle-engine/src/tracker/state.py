"""Market state tracker for monitoring market conditions."""

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

from ..utils.config import CandleConfig
from ..utils.logger import get_logger
from ..utils.models import MarketState, OrderbookEvent, TradeEvent

logger = get_logger(__name__)


class MarketStateTracker:
    """Track market state including volume, open interest, and time to resolution."""

    def __init__(self, config: CandleConfig) -> None:
        self.config = config
        # Market states: {(market_id, outcome): MarketState}
        self.states: dict[tuple[str, str], MarketState] = {}
        # Volume tracking
        self.volume_24h: dict[tuple[str, str], list[tuple[datetime, float]]] = defaultdict(list)
        # Trade counts for intensity calculation
        self.trade_counts: dict[tuple[str, str], list[tuple[datetime, int]]] = defaultdict(list)

    def update_from_trade(self, trade: TradeEvent) -> MarketState:
        """Update market state from trade event."""
        key = (trade.market_id, trade.outcome)
        
        if key not in self.states:
            self.states[key] = MarketState(
                market_id=trade.market_id,
                outcome=trade.outcome,
            )
        
        state = self.states[key]
        state.update_from_trade(trade)
        
        # Update volume tracking
        self._update_volume(key, trade.timestamp, trade.size)
        
        return state

    def update_from_orderbook(self, orderbook: OrderbookEvent) -> MarketState:
        """Update market state from orderbook event."""
        key = (orderbook.market_id, orderbook.outcome)
        
        if key not in self.states:
            self.states[key] = MarketState(
                market_id=orderbook.market_id,
                outcome=orderbook.outcome,
            )
        
        state = self.states[key]
        state.update_from_orderbook(orderbook)
        
        return state

    def get_state(self, market_id: str, outcome: str) -> Optional[MarketState]:
        """Get current market state."""
        key = (market_id, outcome)
        return self.states.get(key)

    def get_all_states(self) -> dict[tuple[str, str], MarketState]:
        """Get all market states."""
        return self.states.copy()

    def get_volume_24h(self, market_id: str, outcome: str) -> float:
        """Calculate 24-hour volume for a market."""
        key = (market_id, outcome)
        if key not in self.volume_24h:
            return 0.0
        
        cutoff = datetime.utcnow() - timedelta(hours=24)
        total_volume = sum(
            vol for ts, vol in self.volume_24h[key]
            if ts >= cutoff
        )
        
        return total_volume

    def get_trade_intensity(self, market_id: str, outcome: str, window_minutes: int = 5) -> float:
        """Calculate trade intensity (trades per minute) over a window."""
        key = (market_id, outcome)
        if key not in self.trade_counts:
            return 0.0
        
        cutoff = datetime.utcnow() - timedelta(minutes=window_minutes)
        recent_trades = sum(
            count for ts, count in self.trade_counts[key]
            if ts >= cutoff
        )
        
        return recent_trades / window_minutes if window_minutes > 0 else 0.0

    def _update_volume(self, key: tuple[str, str], timestamp: datetime, size: float) -> None:
        """Update volume tracking."""
        self.volume_24h[key].append((timestamp, size))
        
        # Clean old entries (older than 25 hours to have some buffer)
        cutoff = datetime.utcnow() - timedelta(hours=25)
        self.volume_24h[key] = [
            (ts, vol) for ts, vol in self.volume_24h[key]
            if ts >= cutoff
        ]
        
        # Update trade count
        self.trade_counts[key].append((timestamp, 1))
        self.trade_counts[key] = [
            (ts, count) for ts, count in self.trade_counts[key]
            if ts >= cutoff
        ]

    def estimate_time_to_resolution(self, market_id: str) -> Optional[float]:
        """Estimate time to resolution in seconds based on market ID pattern."""
        market_id_lower = market_id.lower()
        
        # Try to parse timeframe from market ID
        if "5m" in market_id_lower:
            return 300.0  # 5 minutes
        elif "15m" in market_id_lower:
            return 900.0  # 15 minutes
        elif "1h" in market_id_lower:
            return 3600.0  # 1 hour
        
        return None

    def cleanup_old_states(self, max_age_hours: int = 48) -> int:
        """Clean up old market states."""
        cutoff = datetime.utcnow() - timedelta(hours=max_age_hours)
        keys_to_remove = []
        
        for key, state in self.states.items():
            if state.last_update < cutoff:
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            del self.states[key]
            self.volume_24h.pop(key, None)
            self.trade_counts.pop(key, None)
        
        return len(keys_to_remove)
