"""In-memory feature state per market/outcome/timeframe.

Uses running statistics (EMA, Welford) for O(1) updates instead of full-window recomputation.
State can be serialized for checkpointing and restored after restart.
"""

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class RunningEMA:
    """Exponentially-weighted moving average with variance (O(1) per update)."""
    alpha: float = 0.1
    value: float = 0.0
    variance: float = 0.0
    initialized: bool = False

    def update(self, x: float) -> None:
        if not self.initialized:
            self.value = x
            self.initialized = True
        else:
            delta = x - self.value
            self.value += self.alpha * delta
            self.variance = (1 - self.alpha) * (self.variance + self.alpha * delta * delta)

    @property
    def std(self) -> float:
        import math
        return math.sqrt(max(self.variance, 0.0))


@dataclass
class RunningWelford:
    """Welford's online algorithm for exact mean and variance (O(1) per update)."""
    count: int = 0
    mean: float = 0.0
    M2: float = 0.0

    def update(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def variance(self) -> float:
        return self.M2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def std(self) -> float:
        import math
        return math.sqrt(max(self.variance, 0.0))

    def to_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean, "M2": self.M2}

    @classmethod
    def from_dict(cls, d: dict) -> "RunningWelford":
        return cls(count=d.get("count", 0), mean=d.get("mean", 0.0), M2=d.get("M2", 0.0))


@dataclass
class MarketFeatureState:
    """All feature state for one (market_id, outcome, timeframe) combination."""

    market_id: str
    outcome: str
    timeframe: str

    # Running statistics for key series
    midpoint_ema: RunningEMA = field(default_factory=lambda: RunningEMA(alpha=0.1))
    midpoint_ema_fast: RunningEMA = field(default_factory=lambda: RunningEMA(alpha=0.3))
    volume_ema: RunningEMA = field(default_factory=lambda: RunningEMA(alpha=0.05))
    spread_welford: RunningWelford = field(default_factory=RunningWelford)

    # Rolling windows (deques with maxlen)
    midpoint_history: deque = field(default_factory=lambda: deque(maxlen=30))
    return_history: deque = field(default_factory=lambda: deque(maxlen=30))
    trade_size_history: deque = field(default_factory=lambda: deque(maxlen=30))
    trade_side_history: deque = field(default_factory=lambda: deque(maxlen=30))
    volume_history: deque = field(default_factory=lambda: deque(maxlen=30))

    # Last-seen values
    last_midpoint: float = 0.5
    last_best_bid: float = 0.5
    last_best_ask: float = 0.5
    last_bid_size: float = 0.0
    last_ask_size: float = 0.0
    last_spread: float = 0.0
    last_trade_price: float = 0.5
    last_trade_side: str = "BUY"
    last_trade_size: float = 0.0

    # Accumulators for windowed features
    buy_volume_total: float = 0.0
    sell_volume_total: float = 0.0
    trade_count: int = 0
    orderbook_count: int = 0
    last_buy_avg_size: float = 0.0
    last_sell_avg_size: float = 0.0
    buy_trade_sizes: deque = field(default_factory=lambda: deque(maxlen=30))
    sell_trade_sizes: deque = field(default_factory=lambda: deque(maxlen=30))

    # Market lifecycle
    created_at: Optional[datetime] = None
    last_event_at: Optional[datetime] = None
    resolution_time: Optional[datetime] = None
    time_to_resolution: float = 300.0

    # Checkpoint
    last_checkpoint_at: Optional[datetime] = None

    def update_midpoint(self, midpoint: float, ts: datetime) -> None:
        self.midpoint_history.append(midpoint)
        self.midpoint_ema.update(midpoint)
        self.midpoint_ema_fast.update(midpoint)
        self.last_midpoint = midpoint

        # Compute return
        if len(self.midpoint_history) >= 2:
            prev = self.midpoint_history[-2]
            if prev != 0:
                ret = (midpoint - prev) / prev
                self.return_history.append(ret)

        self.last_event_at = ts

    def update_orderbook(self, best_bid: float, best_ask: float,
                         bid_size: float, ask_size: float, spread: float, ts: datetime) -> None:
        self.last_best_bid = best_bid
        self.last_best_ask = best_ask
        self.last_bid_size = bid_size
        self.last_ask_size = ask_size
        self.last_spread = spread
        self.spread_welford.update(spread)
        self.orderbook_count += 1
        self.last_event_at = ts

    def update_trade(self, price: float, size: float, side: str, ts: datetime) -> None:
        self.last_trade_price = price
        self.last_trade_side = side
        self.last_trade_size = size
        self.volume_ema.update(size)
        self.trade_size_history.append(size)
        self.trade_side_history.append(side)
        self.trade_count += 1

        if side == "BUY":
            self.buy_volume_total += size
            self.buy_trade_sizes.append(size)
            if len(self.buy_trade_sizes) > 0:
                self.last_buy_avg_size = sum(self.buy_trade_sizes) / len(self.buy_trade_sizes)
        else:
            self.sell_volume_total += size
            self.sell_trade_sizes.append(size)
            if len(self.sell_trade_sizes) > 0:
                self.last_sell_avg_size = sum(self.sell_trade_sizes) / len(self.sell_trade_sizes)

        self.last_event_at = ts

    def set_market_info(self, created_at: datetime, resolution_time: datetime) -> None:
        self.created_at = created_at
        self.resolution_time = resolution_time
        if resolution_time:
            remaining = (resolution_time - datetime.utcnow()).total_seconds()
            self.time_to_resolution = max(remaining, 0)

    def is_stale(self, timeout_seconds: int) -> bool:
        if self.last_event_at is None:
            return False
        age = (datetime.utcnow() - self.last_event_at).total_seconds()
        return age > timeout_seconds

    def to_checkpoint_dict(self) -> dict:
        return {
            "market_id": self.market_id,
            "outcome": self.outcome,
            "timeframe": self.timeframe,
            "midpoint_ema": {
                "alpha": self.midpoint_ema.alpha,
                "value": self.midpoint_ema.value,
                "variance": self.midpoint_ema.variance,
                "initialized": self.midpoint_ema.initialized,
            },
            "midpoint_ema_fast": {
                "alpha": self.midpoint_ema_fast.alpha,
                "value": self.midpoint_ema_fast.value,
                "variance": self.midpoint_ema_fast.variance,
                "initialized": self.midpoint_ema_fast.initialized,
            },
            "volume_ema": {
                "alpha": self.volume_ema.alpha,
                "value": self.volume_ema.value,
                "variance": self.volume_ema.variance,
                "initialized": self.volume_ema.initialized,
            },
            "spread_welford": self.spread_welford.to_dict(),
            "midpoint_history": list(self.midpoint_history),
            "trade_size_history": list(self.trade_size_history),
            "trade_side_history": list(self.trade_side_history),
            "volume_history": list(self.volume_history),
            "last_midpoint": self.last_midpoint,
            "last_best_bid": self.last_best_bid,
            "last_best_ask": self.last_best_ask,
            "last_bid_size": self.last_bid_size,
            "last_ask_size": self.last_ask_size,
            "last_spread": self.last_spread,
            "last_trade_price": self.last_trade_price,
            "last_trade_side": self.last_trade_side,
            "last_trade_size": self.last_trade_size,
            "buy_volume_total": self.buy_volume_total,
            "sell_volume_total": self.sell_volume_total,
            "trade_count": self.trade_count,
            "orderbook_count": self.orderbook_count,
            "last_buy_avg_size": self.last_buy_avg_size,
            "last_sell_avg_size": self.last_sell_avg_size,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_event_at": self.last_event_at.isoformat() if self.last_event_at else None,
            "resolution_time": self.resolution_time.isoformat() if self.resolution_time else None,
            "time_to_resolution": self.time_to_resolution,
        }

    @classmethod
    def from_checkpoint_dict(cls, d: dict) -> "MarketFeatureState":
        state = cls(
            market_id=d["market_id"],
            outcome=d["outcome"],
            timeframe=d["timeframe"],
        )
        e = d.get("midpoint_ema", {})
        state.midpoint_ema = RunningEMA(
            alpha=e.get("alpha", 0.1), value=e.get("value", 0.0),
            variance=e.get("variance", 0.0), initialized=e.get("initialized", False)
        )
        e = d.get("midpoint_ema_fast", {})
        state.midpoint_ema_fast = RunningEMA(
            alpha=e.get("alpha", 0.3), value=e.get("value", 0.0),
            variance=e.get("variance", 0.0), initialized=e.get("initialized", False)
        )
        e = d.get("volume_ema", {})
        state.volume_ema = RunningEMA(
            alpha=e.get("alpha", 0.05), value=e.get("value", 0.0),
            variance=e.get("variance", 0.0), initialized=e.get("initialized", False)
        )
        state.spread_welford = RunningWelford.from_dict(d.get("spread_welford", {}))
        state.midpoint_history = deque(d.get("midpoint_history", []), maxlen=30)
        state.trade_size_history = deque(d.get("trade_size_history", []), maxlen=30)
        state.trade_side_history = deque(d.get("trade_side_history", []), maxlen=30)
        state.volume_history = deque(d.get("volume_history", []), maxlen=30)
        state.last_midpoint = d.get("last_midpoint", 0.5)
        state.last_best_bid = d.get("last_best_bid", 0.5)
        state.last_best_ask = d.get("last_best_ask", 0.5)
        state.last_bid_size = d.get("last_bid_size", 0.0)
        state.last_ask_size = d.get("last_ask_size", 0.0)
        state.last_spread = d.get("last_spread", 0.0)
        state.last_trade_price = d.get("last_trade_price", 0.5)
        state.last_trade_side = d.get("last_trade_side", "BUY")
        state.last_trade_size = d.get("last_trade_size", 0.0)
        state.buy_volume_total = d.get("buy_volume_total", 0.0)
        state.sell_volume_total = d.get("sell_volume_total", 0.0)
        state.trade_count = d.get("trade_count", 0)
        state.orderbook_count = d.get("orderbook_count", 0)
        state.last_buy_avg_size = d.get("last_buy_avg_size", 0.0)
        state.last_sell_avg_size = d.get("last_sell_avg_size", 0.0)

        ca = d.get("created_at")
        state.created_at = datetime.fromisoformat(ca) if ca else None
        le = d.get("last_event_at")
        state.last_event_at = datetime.fromisoformat(le) if le else None
        rt = d.get("resolution_time")
        state.resolution_time = datetime.fromisoformat(rt) if rt else None
        state.time_to_resolution = d.get("time_to_resolution", 300.0)

        return state


class StateManager:
    """Manages in-memory feature states for all active markets."""

    def __init__(self, stale_timeout_seconds: int = 7200):
        self._states: dict[str, MarketFeatureState] = {}
        self._stale_timeout = stale_timeout_seconds

    @staticmethod
    def _key(market_id: str, outcome: str, timeframe: str) -> str:
        return f"{market_id}:{outcome}:{timeframe}"

    def get_or_create(self, market_id: str, outcome: str, timeframe: str) -> MarketFeatureState:
        key = self._key(market_id, outcome, timeframe)
        if key not in self._states:
            self._states[key] = MarketFeatureState(
                market_id=market_id, outcome=outcome, timeframe=timeframe
            )
        return self._states[key]

    def get(self, market_id: str, outcome: str, timeframe: str) -> Optional[MarketFeatureState]:
        return self._states.get(self._key(market_id, outcome, timeframe))

    def remove(self, market_id: str, outcome: str, timeframe: str) -> None:
        key = self._key(market_id, outcome, timeframe)
        self._states.pop(key, None)

    def clean_stale(self) -> int:
        stale_keys = [
            k for k, s in self._states.items()
            if s.is_stale(self._stale_timeout)
        ]
        for k in stale_keys:
            self._states.pop(k, None)
        return len(stale_keys)

    def checkpoint_all(self) -> list[dict]:
        return [s.to_checkpoint_dict() for s in self._states.values()]

    def restore_all(self, checkpoints: list[dict]) -> int:
        count = 0
        for cp in checkpoints:
            try:
                state = MarketFeatureState.from_checkpoint_dict(cp)
                key = self._key(state.market_id, state.outcome, state.timeframe)
                self._states[key] = state
                count += 1
            except Exception:
                continue
        return count

    @property
    def active_count(self) -> int:
        return len(self._states)

    def get_oldest_age_seconds(self) -> float:
        now = datetime.utcnow()
        oldest = 0.0
        for state in self._states.values():
            if state.last_event_at:
                age = (now - state.last_event_at).total_seconds()
                if age > oldest:
                    oldest = age
        return oldest
