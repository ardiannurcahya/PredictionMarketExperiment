"""Feature computation functions.

Every function signature: (state, registry, timestamp) → float

Two computation paths share these functions:
  - Streaming: called with in-memory MarketFeatureState (O(1) updates)
  - Batch/replay: called with pandas DataFrame (full window)

The feature registry drives which functions are called and with what parameters.
"""

import math
from datetime import datetime
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..registry.registry import FeatureRegistry
    from .state import MarketFeatureState


# ── Odds features ────────────────────────────────────────────────────────────

def compute_odds_level(state: "MarketFeatureState", _registry: "FeatureRegistry",
                       _ts: datetime) -> float:
    return state.last_midpoint


def compute_odds_momentum(state: "MarketFeatureState", _registry: "FeatureRegistry",
                          _ts: datetime, periods: int = 1) -> float:
    if len(state.midpoint_history) < periods + 1:
        return 0.0
    return state.midpoint_history[-1] - state.midpoint_history[-(periods + 1)]


def compute_odds_volatility(state: "MarketFeatureState", _registry: "FeatureRegistry",
                            _ts: datetime, window: int = 20) -> float:
    if len(state.return_history) < max(window, 2):
        return 0.0
    returns = list(state.return_history)[-window:]
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1) if len(returns) > 1 else 0.0
    return math.sqrt(max(variance, 0.0))


def compute_odds_ema(state: "MarketFeatureState", _registry: "FeatureRegistry",
                     _ts: datetime, alpha: float = 0.1) -> float:
    if alpha == 0.1:
        return state.midpoint_ema.value
    if alpha == 0.3:
        return state.midpoint_ema_fast.value
    return state.midpoint_ema.value


def compute_odds_ema_crossover(state: "MarketFeatureState", _registry: "FeatureRegistry",
                               _ts: datetime) -> float:
    return state.midpoint_ema_fast.value - state.midpoint_ema.value


def compute_odds_path_smoothness(state: "MarketFeatureState", _registry: "FeatureRegistry",
                                 _ts: datetime, window: int = 10) -> float:
    history = list(state.midpoint_history)
    if len(history) < window + 1:
        return 0.5
    recent = history[-(window + 1):]
    same_direction = sum(
        1 for i in range(1, len(recent))
        if (recent[i] - recent[i - 1]) * (recent[1] - recent[0]) > 0
    )
    return same_direction / max(len(recent) - 1, 1)


def compute_resolution_convergence(state: "MarketFeatureState", _registry: "FeatureRegistry",
                                   _ts: datetime, window: int = 20) -> float:
    history = list(state.midpoint_history)
    if len(history) < window:
        return 0.0
    recent = history[-window:]
    deviations = [abs(p - 0.5) for p in recent]
    if len(deviations) < 2:
        return 0.0
    n = len(deviations)
    x_mean = (n - 1) / 2
    y_mean = sum(deviations) / n
    num = sum((i - x_mean) * (deviations[i] - y_mean) for i in range(n))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den if den != 0 else 0.0


# ── Microstructure features ──────────────────────────────────────────────────

def compute_effective_spread(state: "MarketFeatureState", _registry: "FeatureRegistry",
                             _ts: datetime) -> float:
    return 2.0 * abs(state.last_midpoint - state.last_trade_price)


def compute_quoted_spread(state: "MarketFeatureState", _registry: "FeatureRegistry",
                          _ts: datetime) -> float:
    return state.last_spread


def compute_relative_spread(state: "MarketFeatureState", _registry: "FeatureRegistry",
                            _ts: datetime) -> float:
    denom = max(state.last_midpoint, 0.001)
    return state.last_spread / denom


def compute_order_flow_imbalance(state: "MarketFeatureState", _registry: "FeatureRegistry",
                                 _ts: datetime, window: int = 20) -> float:
    total = state.buy_volume_total + state.sell_volume_total
    if total == 0:
        return 0.0
    return (state.buy_volume_total - state.sell_volume_total) / total


def compute_trade_intensity(state: "MarketFeatureState", _registry: "FeatureRegistry",
                            _ts: datetime, window_seconds: int = 300) -> float:
    if state.last_event_at is None or state.created_at is None:
        return 0.0
    elapsed = max((_ts - state.created_at).total_seconds(), 1.0)
    minutes = elapsed / 60.0
    return state.trade_count / max(minutes, 0.1)


def compute_avg_trade_size(state: "MarketFeatureState", _registry: "FeatureRegistry",
                           _ts: datetime, window: int = 20) -> float:
    sizes = list(state.trade_size_history)[-window:]
    if not sizes:
        return 0.0
    return sum(sizes) / len(sizes)


def compute_trade_size_skew(state: "MarketFeatureState", _registry: "FeatureRegistry",
                            _ts: datetime, window: int = 20) -> float:
    buy_sizes = list(state.buy_trade_sizes)[-window:]
    sell_sizes = list(state.sell_trade_sizes)[-window:]

    buy_avg = sum(buy_sizes) / len(buy_sizes) if buy_sizes else 0.0
    sell_avg = sum(sell_sizes) / len(sell_sizes) if sell_sizes else 0.0
    avg = (buy_avg + sell_avg) / 2

    if avg == 0:
        return 0.0
    return (buy_avg - sell_avg) / avg


def compute_orderbook_imbalance(state: "MarketFeatureState", _registry: "FeatureRegistry",
                                _ts: datetime) -> float:
    total = state.last_bid_size + state.last_ask_size
    if total == 0:
        return 0.0
    return (state.last_bid_size - state.last_ask_size) / total


def compute_quote_intensity(state: "MarketFeatureState", _registry: "FeatureRegistry",
                            _ts: datetime, window_seconds: int = 300) -> float:
    if state.last_event_at is None or state.created_at is None:
        return 0.0
    elapsed = max((_ts - state.created_at).total_seconds(), 1.0)
    minutes = elapsed / 60.0
    return state.orderbook_count / max(minutes, 0.1)


def compute_price_impact_kyle(state: "MarketFeatureState", _registry: "FeatureRegistry",
                              _ts: datetime, window: int = 20) -> float:
    sizes = list(state.trade_size_history)[-window:]
    mids = list(state.midpoint_history)[-window:]
    if len(sizes) < 2 or len(mids) < 2:
        return 0.0

    delta_p = abs(mids[-1] - mids[0])
    signed_volume = sum(sizes)
    if signed_volume == 0:
        return 0.0
    return delta_p / signed_volume


# ── BTC features ─────────────────────────────────────────────────────────────

def compute_btc_price(_state: "MarketFeatureState", _registry: "FeatureRegistry",
                      _ts: datetime, btc_data: Optional[dict] = None) -> float:
    if btc_data is None:
        return 0.0
    return btc_data.get("close", 0.0)


def compute_btc_return(_state: "MarketFeatureState", _registry: "FeatureRegistry",
                       _ts: datetime, periods: int = 1,
                       btc_data: Optional[dict] = None) -> float:
    if btc_data is None:
        return 0.0
    returns = btc_data.get("returns", [])
    if len(returns) < periods:
        return 0.0
    recent = returns[-periods:]
    cumulative = 1.0
    for r in recent:
        cumulative *= (1 + r)
    return cumulative - 1.0


def compute_btc_volatility(_state: "MarketFeatureState", _registry: "FeatureRegistry",
                           _ts: datetime, window: int = 60,
                           btc_data: Optional[dict] = None) -> float:
    if btc_data is None:
        return 0.0
    returns = btc_data.get("returns", [])
    if len(returns) < window:
        return 0.0
    recent = returns[-window:]
    mean = sum(recent) / len(recent)
    variance = sum((r - mean) ** 2 for r in recent) / (len(recent) - 1) if len(recent) > 1 else 0.0
    return math.sqrt(max(variance, 0.0))


# ── Cross-market features ────────────────────────────────────────────────────

def compute_up_down_spread(_state: "MarketFeatureState", _registry: "FeatureRegistry",
                           _ts: datetime, counterpart_midpoint: float = 0.5) -> float:
    return _state.last_midpoint - counterpart_midpoint


def compute_up_down_prob_sum(_state: "MarketFeatureState", _registry: "FeatureRegistry",
                             _ts: datetime, counterpart_midpoint: float = 0.5) -> float:
    return _state.last_midpoint + counterpart_midpoint


# ── Feature computation dispatch ─────────────────────────────────────────────

# Maps computation type → function
_COMPUTATION_DISPATCH = {
    "snapshot": None,  # handled generically
    "momentum": compute_odds_momentum,
    "rolling_std": compute_odds_volatility,
    "ema": compute_odds_ema,
    "derived": None,  # special-cased by name
    "serial_correlation": compute_odds_path_smoothness,
    "convergence_rate": compute_resolution_convergence,
    "effective_spread": compute_effective_spread,
    "spread": compute_quoted_spread,
    "ofi": compute_order_flow_imbalance,
    "arrival_rate": None,  # differentiated by input
    "size_skew": compute_trade_size_skew,
    "imbalance": compute_orderbook_imbalance,
    "kyle_lambda": compute_price_impact_kyle,
    "cross_outcome": compute_up_down_spread,
    "cross_outcome_sum": compute_up_down_prob_sum,
    "rolling_mean": compute_avg_trade_size,
    "btc_return": compute_btc_return,
    "btc_volatility": compute_btc_volatility,
}


def compute_feature(feature_name: str, state: "MarketFeatureState",
                    registry: "FeatureRegistry", ts: datetime,
                    btc_data: Optional[dict] = None,
                    counterpart_state: Optional["MarketFeatureState"] = None) -> float:
    """Compute a single feature value from in-memory state.

    This is THE central computation function. Both streaming and batch paths
    call this. The feature registry defines what to compute; the state
    provides the data.
    """
    feat = registry.get(feature_name)
    comp_type = feat.computation

    # Snapshot features: just return the last value from state
    if comp_type == "snapshot":
        if feat.name == "odds_level":
            return compute_odds_level(state, registry, ts)
        if feat.name == "btc_price":
            return compute_btc_price(state, registry, ts, btc_data)
        return state.last_midpoint

    # Derived features: computed from other features (dependencies already computed)
    if comp_type == "derived":
        if feat.name == "odds_ema_crossover":
            return compute_odds_ema_crossover(state, registry, ts)
        if feat.name == "relative_spread":
            return compute_relative_spread(state, registry, ts)
        return 0.0

    # Dispatch to computation function
    func = _COMPUTATION_DISPATCH.get(comp_type)
    if func is None:
        # Generic fallback: try params-based dispatch
        if comp_type == "arrival_rate":
            if "trade" in str(feat.inputs).lower():
                return compute_trade_intensity(state, registry, ts, **feat.params)
            return compute_quote_intensity(state, registry, ts, **feat.params)
        return 0.0

    # Call with params from registry
    try:
        kwargs = dict(feat.params)
        if feat.name.startswith("btc_") and btc_data:
            kwargs["btc_data"] = btc_data
        if comp_type == "cross_outcome" and counterpart_state:
            kwargs["counterpart_midpoint"] = counterpart_state.last_midpoint
        if comp_type == "cross_outcome_sum" and counterpart_state:
            kwargs["counterpart_midpoint"] = counterpart_state.last_midpoint
        return func(state, registry, ts, **kwargs)
    except Exception:
        return 0.0
