"""Tests for market state tracker."""

from datetime import datetime, timedelta

import pytest

from src.tracker.state import MarketStateTracker
from src.utils.config import CandleConfig, TimeframeConfig
from src.utils.models import OrderbookEvent, TradeEvent


@pytest.fixture
def config() -> CandleConfig:
    """Create test configuration."""
    return CandleConfig(
        timeframes={
            "5m": TimeframeConfig(interval_seconds=300, description="5-minute candles"),
        }
    )


@pytest.fixture
def tracker(config: CandleConfig) -> MarketStateTracker:
    """Create test tracker."""
    return MarketStateTracker(config)


def test_update_from_trade(tracker: MarketStateTracker) -> None:
    """Test updating state from trade."""
    trade = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.55,
        size=100.0,
        side="BUY",
        trade_id="trade_1",
        timestamp=datetime.utcnow(),
    )
    
    state = tracker.update_from_trade(trade)
    
    assert state.market_id == "btc_5m_up"
    assert state.outcome == "UP"
    assert state.current_odds == 0.55
    assert state.last_trade_time == trade.timestamp


def test_update_from_orderbook(tracker: MarketStateTracker) -> None:
    """Test updating state from orderbook."""
    orderbook = OrderbookEvent(
        market_id="btc_5m_up",
        outcome="UP",
        best_bid=0.49,
        best_ask=0.51,
        bid_size=1000.0,
        ask_size=800.0,
        midpoint=0.50,
        spread=0.02,
        timestamp=datetime.utcnow(),
    )
    
    state = tracker.update_from_orderbook(orderbook)
    
    assert state.midpoint == 0.50
    assert state.spread == 0.02


def test_get_volume_24h(tracker: MarketStateTracker) -> None:
    """Test 24h volume calculation."""
    base_time = datetime.utcnow()
    
    # Add trades over last 24 hours
    for i in range(10):
        trade = TradeEvent(
            market_id="btc_5m_up",
            outcome="UP",
            price=0.50,
            size=100.0,
            side="BUY",
            trade_id=f"trade_{i}",
            timestamp=base_time - timedelta(hours=i),
        )
        tracker.update_from_trade(trade)
    
    volume = tracker.get_volume_24h("btc_5m_up", "UP")
    assert volume == 1000.0  # 10 trades * 100 size


def test_get_trade_intensity(tracker: MarketStateTracker) -> None:
    """Test trade intensity calculation."""
    base_time = datetime.utcnow()
    
    # Add recent trades
    for i in range(5):
        trade = TradeEvent(
            market_id="btc_5m_up",
            outcome="UP",
            price=0.50,
            size=100.0,
            side="BUY",
            trade_id=f"trade_{i}",
            timestamp=base_time - timedelta(minutes=i),
        )
        tracker.update_from_trade(trade)
    
    intensity = tracker.get_trade_intensity("btc_5m_up", "UP", window_minutes=5)
    assert intensity == 1.0  # 5 trades / 5 minutes


def test_estimate_time_to_resolution(tracker: MarketStateTracker) -> None:
    """Test time to resolution estimation."""
    ttr = tracker.estimate_time_to_resolution("btc_5m_up")
    assert ttr == 300.0  # 5 minutes
    
    ttr = tracker.estimate_time_to_resolution("btc_15m_up")
    assert ttr == 900.0  # 15 minutes
    
    ttr = tracker.estimate_time_to_resolution("btc_1h_up")
    assert ttr == 3600.0  # 1 hour
    
    ttr = tracker.estimate_time_to_resolution("unknown_market")
    assert ttr is None


def test_cleanup_old_states(tracker: MarketStateTracker) -> None:
    """Test cleanup of old states."""
    # Add an old state
    old_trade = TradeEvent(
        market_id="old_market",
        outcome="UP",
        price=0.50,
        size=100.0,
        side="BUY",
        trade_id="old_trade",
        timestamp=datetime.utcnow() - timedelta(hours=49),
    )
    tracker.update_from_trade(old_trade)
    
    # Add a recent state
    recent_trade = TradeEvent(
        market_id="new_market",
        outcome="UP",
        price=0.55,
        size=100.0,
        side="BUY",
        trade_id="recent_trade",
        timestamp=datetime.utcnow(),
    )
    tracker.update_from_trade(recent_trade)
    
    # Cleanup states older than 48 hours
    removed = tracker.cleanup_old_states(max_age_hours=48)
    
    assert removed == 1
    assert tracker.get_state("old_market", "UP") is None
    assert tracker.get_state("new_market", "UP") is not None
