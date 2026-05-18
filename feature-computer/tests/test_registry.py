"""Tests for the feature registry."""

import pytest
from pathlib import Path

from src.registry.registry import FeatureRegistry

_REGISTRY_PATH = str(Path(__file__).parent.parent / "feature_registry.yaml")


@pytest.fixture
def registry():
    return FeatureRegistry(_REGISTRY_PATH)


class TestFeatureRegistry:
    def test_loads_all_features(self, registry):
        assert len(registry) > 0
        assert "odds_level" in registry
        assert "order_flow_imbalance" in registry
        assert "btc_price" in registry

    def test_computation_order(self, registry):
        order = registry.computation_order
        # Snapshots should come before derived
        if "odds_level" in order and "odds_ema_crossover" in order:
            assert order.index("odds_level") < order.index("odds_ema_crossover")

    def test_get_feature(self, registry):
        feat = registry.get("odds_momentum_3")
        assert feat.name == "odds_momentum_3"
        assert feat.group == "odds"
        assert feat.computation == "momentum"
        assert feat.params.get("periods") == 3

    def test_get_group(self, registry):
        odds = registry.get_group("odds")
        assert len(odds) > 0
        names = [f.name for f in odds]
        assert "odds_level" in names

    def test_validate_value_in_range(self, registry):
        assert registry.validate_value("odds_level", 0.5) is True
        assert registry.validate_value("odds_level", 1.5) is False  # > 1.0
        assert registry.validate_value("odds_level", -0.5) is False  # < 0.0

    def test_validate_value_no_range(self, registry):
        # avg_trade_size has [0.0, null] range — null means no upper bound
        assert registry.validate_value("avg_trade_size", 100.0) is True
        assert registry.validate_value("avg_trade_size", -1.0) is False

    def test_derived_features_have_dependencies(self, registry):
        crossover = registry.get("odds_ema_crossover")
        assert len(crossover.depends_on) > 0
        assert "odds_ema_fast" in crossover.depends_on
