"""Tests for midprice calculator."""

from datetime import datetime

import pytest

from src.generator.midprice import MidpriceCalculator
from src.utils.models import OrderbookEvent


@pytest.fixture
def calculator() -> MidpriceCalculator:
    """Create test calculator."""
    return MidpriceCalculator()


def test_calculate_midpoint(calculator: MidpriceCalculator) -> None:
    """Test midpoint calculation."""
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
    
    result = calculator.calculate(orderbook)
    
    assert result.midpoint == 0.50
    assert result.spread == 0.02
    assert result.spread_pct == pytest.approx(4.0, rel=1e-2)  # 0.02/0.50 * 100


def test_calculate_imbalance(calculator: MidpriceCalculator) -> None:
    """Test order imbalance calculation."""
    orderbook = OrderbookEvent(
        market_id="btc_5m_up",
        outcome="UP",
        best_bid=0.50,
        best_ask=0.52,
        bid_size=1200.0,
        ask_size=800.0,
        midpoint=0.51,
        spread=0.02,
        timestamp=datetime.utcnow(),
    )
    
    result = calculator.calculate(orderbook)
    
    # Imbalance = (bid - ask) / (bid + ask) = (1200 - 800) / (1200 + 800) = 0.2
    assert result.imbalance == pytest.approx(0.2, rel=1e-2)


def test_get_latest_midpoint(calculator: MidpriceCalculator) -> None:
    """Test getting latest midpoint."""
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
    
    calculator.calculate(orderbook)
    
    midpoint = calculator.get_latest_midpoint("btc_5m_up", "UP")
    assert midpoint == 0.50


def test_get_latest_midpoint_unknown_market(calculator: MidpriceCalculator) -> None:
    """Test getting midpoint for unknown market."""
    midpoint = calculator.get_latest_midpoint("unknown", "UP")
    assert midpoint is None


def test_spread_history(calculator: MidpriceCalculator) -> None:
    """Test spread history tracking."""
    for i in range(5):
        orderbook = OrderbookEvent(
            market_id="btc_5m_up",
            outcome="UP",
            best_bid=0.49,
            best_ask=0.51 + (i * 0.01),
            bid_size=1000.0,
            ask_size=800.0,
            midpoint=0.50 + (i * 0.005),
            spread=0.02 + (i * 0.01),
            timestamp=datetime.utcnow(),
        )
        calculator.calculate(orderbook)
    
    volatility = calculator.get_spread_volatility("btc_5m_up", "UP")
    assert volatility is not None
    assert volatility > 0
    
    avg_spread = calculator.get_avg_spread("btc_5m_up", "UP")
    assert avg_spread is not None
    assert avg_spread > 0.02


def test_clear_history(calculator: MidpriceCalculator) -> None:
    """Test clearing spread history."""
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
    
    calculator.calculate(orderbook)
    assert calculator.get_spread_volatility("btc_5m_up", "UP") is not None
    
    calculator.clear_history("btc_5m_up", "UP")
    assert calculator.get_spread_volatility("btc_5m_up", "UP") is None
