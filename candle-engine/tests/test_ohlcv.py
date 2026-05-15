"""Tests for OHLCV generator."""

from datetime import datetime, timedelta

import pytest

from src.generator.ohlcv import OHLCVGenerator
from src.utils.config import CandleConfig, TimeframeConfig
from src.utils.models import OrderbookEvent, TradeEvent


@pytest.fixture
def config() -> CandleConfig:
    """Create test configuration."""
    return CandleConfig(
        timeframes={
            "5m": TimeframeConfig(interval_seconds=300, description="5-minute candles"),
            "15m": TimeframeConfig(interval_seconds=900, description="15-minute candles"),
            "1h": TimeframeConfig(interval_seconds=3600, description="1-hour candles"),
        }
    )


@pytest.fixture
def generator(config: CandleConfig) -> OHLCVGenerator:
    """Create test generator."""
    return OHLCVGenerator(config)


def test_process_trade_creates_candle(generator: OHLCVGenerator) -> None:
    """Test that processing a trade creates a candle."""
    trade = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.55,
        size=100.0,
        side="BUY",
        trade_id="trade_1",
        timestamp=datetime.utcnow(),
    )
    
    completed = generator.process_trade(trade)
    
    # No candles should be completed yet
    assert len(completed) == 0
    
    # Should have active candles
    assert generator.get_active_candle_count() > 0


def test_trade_updates_candle_ohlcv(generator: OHLCVGenerator) -> None:
    """Test that trades update candle OHLCV values."""
    base_time = datetime.utcnow()
    
    # First trade
    trade1 = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.50,
        size=100.0,
        side="BUY",
        trade_id="trade_1",
        timestamp=base_time,
    )
    generator.process_trade(trade1)
    
    # Second trade with higher price
    trade2 = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.60,
        size=50.0,
        side="BUY",
        trade_id="trade_2",
        timestamp=base_time + timedelta(seconds=10),
    )
    generator.process_trade(trade2)
    
    # Third trade with lower price
    trade3 = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.45,
        size=75.0,
        side="SELL",
        trade_id="trade_3",
        timestamp=base_time + timedelta(seconds=20),
    )
    generator.process_trade(trade3)
    
    # Get the active candle
    key = ("btc_5m_up", "UP", "5m")
    candle = generator.active_candles.get(key)
    
    assert candle is not None
    assert candle.open_odds == 0.50  # First trade price
    assert candle.high_odds == 0.60  # Highest price
    assert candle.low_odds == 0.45   # Lowest price
    assert candle.close_odds == 0.45  # Last trade price
    assert candle.volume_shares == 225.0  # 100 + 50 + 75
    assert candle.trade_count == 3


def test_orderbook_updates_midpoint(generator: OHLCVGenerator) -> None:
    """Test that orderbook updates candle midpoint."""
    base_time = datetime.utcnow()
    
    # Create a candle first
    trade = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.50,
        size=100.0,
        side="BUY",
        trade_id="trade_1",
        timestamp=base_time,
    )
    generator.process_trade(trade)
    
    # Update with orderbook
    orderbook = OrderbookEvent(
        market_id="btc_5m_up",
        outcome="UP",
        best_bid=0.49,
        best_ask=0.51,
        bid_size=1000.0,
        ask_size=800.0,
        midpoint=0.50,
        spread=0.02,
        timestamp=base_time,
    )
    generator.process_orderbook(orderbook)
    
    # Get the active candle
    key = ("btc_5m_up", "UP", "5m")
    candle = generator.active_candles.get(key)
    
    assert candle is not None
    assert candle.midpoint == 0.50


def test_candle_rotation_on_new_period(generator: OHLCVGenerator) -> None:
    """Test that candles rotate when a new period starts."""
    base_time = datetime(2024, 1, 1, 10, 0, 0)
    
    # Trade in first period
    trade1 = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.50,
        size=100.0,
        side="BUY",
        trade_id="trade_1",
        timestamp=base_time,
    )
    completed1 = generator.process_trade(trade1)
    assert len(completed1) == 0  # No candles completed yet
    
    # Trade in next period (5 minutes later)
    trade2 = TradeEvent(
        market_id="btc_5m_up",
        outcome="UP",
        price=0.55,
        size=50.0,
        side="BUY",
        trade_id="trade_2",
        timestamp=base_time + timedelta(minutes=5),
    )
    completed2 = generator.process_trade(trade2)
    
    # Should have completed the first candle
    assert len(completed2) > 0
    assert completed2[0].close_odds == 0.50
    assert completed2[0].is_complete is True


def test_flush_all_candles(generator: OHLCVGenerator) -> None:
    """Test flushing all active candles."""
    base_time = datetime.utcnow()
    
    # Create some candles
    for i in range(3):
        trade = TradeEvent(
            market_id=f"btc_5m_{i}",
            outcome="UP",
            price=0.50,
            size=100.0,
            side="BUY",
            trade_id=f"trade_{i}",
            timestamp=base_time,
        )
        generator.process_trade(trade)
    
    # Flush all
    candles = generator.flush_all()
    
    assert len(candles) > 0
    assert generator.get_active_candle_count() == 0
    assert all(c.is_complete for c in candles)
