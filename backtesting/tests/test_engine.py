from pathlib import Path

import pandas as pd

from src.engine import BacktestConfig, BacktestEngine
from src.simulator import SimulationConfig


def _dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 12:00:00", "2024-01-01 12:01:00"]),
            "market_id": ["m1", "m2"],
            "outcome": ["UP", "DOWN"],
            "market_end": pd.to_datetime(["2024-01-01 12:05:00", "2024-01-01 12:06:00"]),
            "odds_level": [0.40, 0.35],
            "quoted_spread": [0.02, 0.02],
            "orderbook_imbalance": [0.1, -0.1],
            "avg_trade_size": [100.0, 100.0],
            "label": [1, 1],
        }
    )


def test_backtest_engine_generates_trades_and_metrics(tmp_path):
    engine = BacktestEngine(
        config=BacktestConfig(initial_capital=1000.0, confidence_threshold=0.6, min_confidence=0.1),
        simulation=SimulationConfig(trading_fee=0.0, slippage_base=0.0, slippage_factor=0.0),
    )
    probabilities = pd.Series([0.8, 0.7])

    report = engine.run(_dataset(), probabilities, "5m")

    assert report["timeframe"] == "5m"
    assert report["total_pnl"] != 0
    assert len(report["trades"]) == 2
    assert report["final_equity"] != 1000.0

    paths = engine.save_report(report, tmp_path, "backtest_5m")
    assert paths["metrics"].exists()
    assert paths["trades"].exists()
    assert paths["equity"].exists()


def test_backtest_engine_skips_low_confidence_signals():
    engine = BacktestEngine(
        config=BacktestConfig(initial_capital=1000.0, confidence_threshold=0.6, min_confidence=0.4),
        simulation=SimulationConfig(trading_fee=0.0, slippage_base=0.0, slippage_factor=0.0),
    )
    probabilities = pd.Series([0.55, 0.45])

    report = engine.run(_dataset(), probabilities, "15m")

    assert report["trades"] == []
    assert report["final_equity"] == 1000.0


def test_backtest_costs_are_dollar_amounts_and_not_double_counted():
    engine = BacktestEngine(
        config=BacktestConfig(
            initial_capital=1000.0,
            position_size_fraction=0.1,
            max_position_per_market=0.1,
            confidence_threshold=0.6,
            min_confidence=0.1,
        ),
        simulation=SimulationConfig(trading_fee=0.02, slippage_base=0.0, slippage_factor=0.0),
    )

    report = engine.run(_dataset().iloc[[0]], pd.Series([0.8]), "5m")
    trade = report["trades"][0]

    assert trade["stake"] == 100.0
    assert 0.0 < trade["total_cost"] < trade["stake"]
    assert trade["entry_price_effective"] < 1.0
    assert report["final_equity"] > 1000.0
