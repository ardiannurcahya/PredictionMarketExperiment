"""Tests for in-memory feature state management."""

import pytest
from datetime import datetime

from src.computer.state import (
    RunningEMA,
    RunningWelford,
    MarketFeatureState,
    StateManager,
)


class TestRunningEMA:
    def test_initial_state(self):
        ema = RunningEMA(alpha=0.1)
        assert ema.initialized is False
        assert ema.value == 0.0

    def test_first_update_sets_value(self):
        ema = RunningEMA(alpha=0.1)
        ema.update(0.5)
        assert ema.initialized is True
        assert ema.value == 0.5

    def test_convergence(self):
        ema = RunningEMA(alpha=0.1)
        for _ in range(50):
            ema.update(0.6)
        assert abs(ema.value - 0.6) < 0.01

    def test_variance_computation(self):
        ema = RunningEMA(alpha=0.1)
        for v in [0.5, 0.55, 0.5, 0.55]:
            ema.update(v)
        assert ema.variance > 0
        assert ema.std > 0

    def test_serialization_roundtrip(self):
        ema = RunningEMA(alpha=0.1)
        ema.update(0.5)
        ema.update(0.6)
        # Serialize via checkpoint
        state = MarketFeatureState("test", "UP", "5m")
        state.midpoint_ema = ema
        checkpoint = state.to_checkpoint_dict()
        restored = MarketFeatureState.from_checkpoint_dict(checkpoint)
        assert restored.midpoint_ema.value == ema.value
        assert restored.midpoint_ema.alpha == ema.alpha


class TestRunningWelford:
    def test_mean(self):
        w = RunningWelford()
        for x in [1, 2, 3, 4, 5]:
            w.update(x)
        assert w.mean == pytest.approx(3.0)
        assert w.count == 5

    def test_variance(self):
        w = RunningWelford()
        for x in [1, 2, 3, 4, 5]:
            w.update(x)
        assert w.variance == pytest.approx(2.5)

    def test_single_value_zero_var(self):
        w = RunningWelford()
        w.update(5)
        assert w.variance == 0.0
        assert w.count == 1

    def test_roundtrip(self):
        w = RunningWelford()
        for x in [1, 2, 3]:
            w.update(x)
        d = w.to_dict()
        restored = RunningWelford.from_dict(d)
        assert restored.count == w.count
        assert restored.mean == w.mean
        assert restored.M2 == w.M2


class TestStateManager:
    def test_get_or_create(self):
        sm = StateManager()
        s1 = sm.get_or_create("m1", "UP", "5m")
        s2 = sm.get_or_create("m1", "UP", "5m")
        assert s1 is s2  # same instance
        assert sm.active_count == 1

    def test_distinct_states(self):
        sm = StateManager()
        sm.get_or_create("m1", "UP", "5m")
        sm.get_or_create("m1", "DOWN", "5m")
        sm.get_or_create("m1", "UP", "15m")
        assert sm.active_count == 3

    def test_remove(self):
        sm = StateManager()
        sm.get_or_create("m1", "UP", "5m")
        sm.remove("m1", "UP", "5m")
        assert sm.active_count == 0

    def test_checkpoint_roundtrip(self):
        sm = StateManager()
        state = sm.get_or_create("m1", "UP", "5m")
        state.update_midpoint(0.65, datetime.utcnow())
        state.update_trade(0.64, 100, "BUY", datetime.utcnow())

        checkpoints = sm.checkpoint_all()
        assert len(checkpoints) == 1

        sm2 = StateManager()
        count = sm2.restore_all(checkpoints)
        assert count == 1
        assert sm2.active_count == 1
        restored = sm2.get("m1", "UP", "5m")
        assert restored is not None
        assert restored.last_midpoint == pytest.approx(0.65, abs=0.01)
        assert restored.trade_count == 1


class TestMarketFeatureState:
    def test_update_midpoint_builds_history(self):
        state = MarketFeatureState("m1", "UP", "5m")
        for p in [0.5, 0.52, 0.55, 0.53]:
            state.update_midpoint(p, datetime.utcnow())
        assert len(state.midpoint_history) == 4
        assert state.last_midpoint == 0.53

    def test_update_trade_accumulates_volume(self):
        state = MarketFeatureState("m1", "UP", "5m")
        state.update_trade(0.5, 100, "BUY", datetime.utcnow())
        state.update_trade(0.51, 50, "SELL", datetime.utcnow())
        assert state.buy_volume_total == 100
        assert state.sell_volume_total == 50
        assert state.trade_count == 2

    def test_is_stale(self):
        state = MarketFeatureState("m1", "UP", "5m")
        state.last_event_at = datetime(2020, 1, 1)
        assert state.is_stale(3600) is True  # very stale

        state.last_event_at = datetime.utcnow()
        assert state.is_stale(3600) is False  # just updated
