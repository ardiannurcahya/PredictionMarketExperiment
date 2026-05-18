"""Tests for feature computation functions."""

import pytest
from datetime import datetime
from pathlib import Path

from src.computer.features import (
    compute_odds_level,
    compute_odds_momentum,
    compute_odds_volatility,
    compute_order_flow_imbalance,
    compute_orderbook_imbalance,
    compute_effective_spread,
    compute_feature,
)
from src.computer.state import MarketFeatureState
from src.registry.registry import FeatureRegistry

# Path to the actual registry for tests
_REGISTRY_PATH = str(Path(__file__).parent.parent / "feature_registry.yaml")


@pytest.fixture
def registry():
    return FeatureRegistry(_REGISTRY_PATH)


@pytest.fixture
def state():
    state = MarketFeatureState("test_market", "UP", "5m")
    now = datetime.utcnow()
    for p in [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60]:
        state.update_midpoint(p, now)
    state.update_orderbook(0.55, 0.61, 1000, 800, 0.06, now)
    state.update_trade(0.58, 100, "BUY", now)
    state.update_trade(0.59, 50, "SELL", now)
    state.update_trade(0.60, 75, "BUY", now)
    return state


class TestOddsFeatures:
    def test_odds_level(self, state, registry):
        val = compute_odds_level(state, registry, datetime.utcnow())
        assert val == 0.60

    def test_odds_momentum_1(self, state, registry):
        val = compute_odds_momentum(state, registry, datetime.utcnow(), periods=1)
        expected = state.midpoint_history[-1] - state.midpoint_history[-2]
        assert val == pytest.approx(expected)

    def test_odds_momentum_3(self, state, registry):
        val = compute_odds_momentum(state, registry, datetime.utcnow(), periods=3)
        expected = state.midpoint_history[-1] - state.midpoint_history[-4]
        assert val == pytest.approx(expected)

    def test_odds_momentum_insufficient_history(self, state, registry):
        empty_state = MarketFeatureState("new", "UP", "5m")
        val = compute_odds_momentum(empty_state, registry, datetime.utcnow(), periods=5)
        assert val == 0.0

    def test_odds_volatility(self, state, registry):
        val = compute_odds_volatility(state, registry, datetime.utcnow(), window=5)
        assert val >= 0.0  # volatility is non-negative

    def test_odds_volatility_empty(self, registry):
        empty = MarketFeatureState("new", "UP", "5m")
        val = compute_odds_volatility(empty, registry, datetime.utcnow(), window=5)
        assert val == 0.0


class TestMicrostructureFeatures:
    def test_order_flow_imbalance(self, state, registry):
        val = compute_order_flow_imbalance(state, registry, datetime.utcnow())
        # buy: 175, sell: 50 → OFI = (175-50)/(175+50) = 125/225 ≈ 0.556
        assert val == pytest.approx(0.556, abs=0.01)

    def test_order_flow_imbalance_zero(self, registry):
        empty = MarketFeatureState("new", "UP", "5m")
        val = compute_order_flow_imbalance(empty, registry, datetime.utcnow())
        assert val == 0.0

    def test_orderbook_imbalance(self, state, registry):
        val = compute_orderbook_imbalance(state, registry, datetime.utcnow())
        # (1000 - 800) / (1000 + 800) = 200/1800 ≈ 0.111
        assert val == pytest.approx(0.111, abs=0.01)

    def test_effective_spread(self, state, registry):
        val = compute_effective_spread(state, registry, datetime.utcnow())
        # 2 * |0.60 - 0.60| = 0 (last midpoint == last trade price in our fixture... wait, no)
        # Actually last_midpoint is 0.60, last_trade_price is 0.60
        assert val == pytest.approx(0.0, abs=0.01)

    def test_effective_spread_nonzero(self, registry):
        state = MarketFeatureState("m1", "UP", "5m")
        state.last_midpoint = 0.55
        state.last_trade_price = 0.52
        val = compute_effective_spread(state, registry, datetime.utcnow())
        assert val == pytest.approx(0.06, abs=0.01)


class TestFeatureDispatch:
    def test_compute_feature_from_registry(self, state, registry):
        """Test that compute_feature works for all registered features."""
        now = datetime.utcnow()
        for feature_name in registry.feature_names:
            val = compute_feature(feature_name, state, registry, now)
            # Every feature should return a float
            assert isinstance(val, float), f"{feature_name} returned {type(val)}"
            # Should not be NaN
            assert val == val, f"{feature_name} returned NaN"

    def test_unknown_feature_raises(self, registry):
        with pytest.raises(KeyError):
            compute_feature("nonexistent_feature", state, registry, datetime.utcnow())
