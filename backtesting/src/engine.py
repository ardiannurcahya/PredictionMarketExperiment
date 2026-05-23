"""Backtesting engine for Polymarket prediction-market strategies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import structlog

from .metrics import generate_metrics_report
from .simulator import SimulationConfig, TradeSimulator

logger = structlog.get_logger()


@dataclass
class BacktestConfig:
    initial_capital: float = 10000.0
    position_size_fraction: float = 0.02
    max_position_per_market: float = 0.05
    max_total_exposure: float = 0.20
    confidence_threshold: float = 0.6
    min_confidence: float = 0.1


@dataclass
class BacktestTrade:
    market_id: str
    timeframe: str
    outcome: str
    action: str
    entry_timestamp: str
    resolve_timestamp: str
    entry_price_raw: float
    fill_price: float
    entry_price_effective: float
    stake: float
    shares: float
    won: bool
    gross_pnl: float
    net_pnl: float
    spread_cost: float
    slippage: float
    trading_fee: float
    total_cost: float
    holding_seconds: float
    probability_up: float
    confidence: float


class BacktestEngine:
    def __init__(
        self,
        config: Optional[BacktestConfig] = None,
        simulation: Optional[SimulationConfig] = None,
    ):
        self.config = config or BacktestConfig()
        self.simulator = TradeSimulator(simulation or SimulationConfig())
        self._reset()

    def _reset(self) -> None:
        self.capital = self.config.initial_capital
        self.trades: list[BacktestTrade] = []
        self.equity_curve: list[dict[str, Any]] = []

    def run(
        self,
        dataset: pd.DataFrame,
        probability_up: pd.Series,
        timeframe: str,
    ) -> dict[str, Any]:
        """Run a resolved-market backtest over one timeframe dataset.

        The dataset contains one row per (market_id, outcome) snapshot before
        resolution. We simulate an entry at snapshot time and settle at market
        resolution using the row label.
        """
        self._reset()
        df = dataset.copy().reset_index(drop=True)
        probs = probability_up.reset_index(drop=True)

        logger.info("backtest.start", timeframe=timeframe, rows=len(df))

        for i, row in df.iterrows():
            proba = float(probs.iloc[i])
            confidence = abs(proba - 0.5) * 2
            action = self._signal_for_row(row, proba, confidence)
            if action == "NO_TRADE":
                self._record_equity(row)
                continue

            trade = self._simulate_trade(row, timeframe, action, proba, confidence)
            if trade is None:
                self._record_equity(row)
                continue

            self.trades.append(trade)
            self.capital += trade.net_pnl
            self._record_equity(row)

        trade_records = [asdict(trade) for trade in self.trades]
        equity_df = pd.DataFrame(self.equity_curve)
        report = generate_metrics_report(
            trade_records,
            equity_df["equity"] if not equity_df.empty else pd.Series(dtype=float),
        )
        report.update(
            {
                "timeframe": timeframe,
                "initial_capital": self.config.initial_capital,
                "final_equity": self.capital,
                "return_pct": ((self.capital - self.config.initial_capital) / self.config.initial_capital) * 100,
                "trades": trade_records,
                "equity_curve": self.equity_curve,
            }
        )
        logger.info(
            "backtest.complete",
            timeframe=timeframe,
            trades=len(self.trades),
            final_equity=self.capital,
        )
        return report

    def save_report(self, report: dict[str, Any], output_dir: Path, prefix: str) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / f"{prefix}_metrics.json"
        trades_path = output_dir / f"{prefix}_trades.csv"
        equity_path = output_dir / f"{prefix}_equity.csv"

        metrics_only = {k: v for k, v in report.items() if k not in {"trades", "equity_curve"}}
        metrics_path.write_text(pd.Series(metrics_only).to_json(indent=2), encoding="utf-8")
        pd.DataFrame(report.get("trades", [])).to_csv(trades_path, index=False)
        pd.DataFrame(report.get("equity_curve", [])).to_csv(equity_path, index=False)

        return {
            "metrics": metrics_path,
            "trades": trades_path,
            "equity": equity_path,
        }

    def _signal_for_row(self, row: pd.Series, probability_up: float, confidence: float) -> str:
        if confidence < self.config.min_confidence:
            return "NO_TRADE"

        if row["outcome"] == "UP" and probability_up >= self.config.confidence_threshold:
            return "BUY_YES"
        if row["outcome"] == "DOWN" and probability_up <= (1 - self.config.confidence_threshold):
            return "BUY_NO"
        return "NO_TRADE"

    def _simulate_trade(
        self,
        row: pd.Series,
        timeframe: str,
        action: str,
        probability_up: float,
        confidence: float,
    ) -> Optional[BacktestTrade]:
        stake = min(
            self.capital * self.config.position_size_fraction,
            self.capital * self.config.max_position_per_market,
        )
        if stake <= 0:
            return None

        orderbook = self._build_orderbook_snapshot(row)
        fill = self.simulator.simulate_fill(
            order_price=float(row.get("odds_level", 0.5)),
            order_size=stake,
            side="BUY",
            orderbook=orderbook,
        )

        actual_outcome = row["outcome"] if int(row["label"]) == 1 else ("DOWN" if row["outcome"] == "UP" else "UP")
        resolution = self.simulator.simulate_resolution(
            position_price=float(fill["fill_price"]),
            position_size=float(fill["shares"]),
            outcome=row["outcome"],
            actual_outcome=actual_outcome,
            cash_cost=float(fill["cash_cost"]),
        )

        net_pnl = float(resolution["pnl"])
        total_cost = float(fill["total_cost"])
        gross_pnl = net_pnl + total_cost
        timestamp = pd.to_datetime(row["timestamp"])
        market_end = pd.to_datetime(row["market_end"])

        return BacktestTrade(
            market_id=str(row["market_id"]),
            timeframe=timeframe,
            outcome=str(row["outcome"]),
            action=action,
            entry_timestamp=timestamp.isoformat(),
            resolve_timestamp=market_end.isoformat(),
            entry_price_raw=float(row.get("odds_level", 0.5)),
            fill_price=float(fill["fill_price"]),
            entry_price_effective=float(fill["effective_price"]),
            stake=stake,
            shares=float(fill["shares"]),
            won=bool(resolution["won"]),
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            spread_cost=float(fill["spread_cost"]),
            slippage=float(fill["slippage"]),
            trading_fee=float(fill["trading_fee"]),
            total_cost=total_cost,
            holding_seconds=max((market_end - timestamp).total_seconds(), 0.0),
            probability_up=probability_up,
            confidence=confidence,
        )

    def _build_orderbook_snapshot(self, row: pd.Series) -> dict[str, float]:
        midpoint = float(np.clip(row.get("odds_level", 0.5), 0.001, 0.999))
        quoted_spread = abs(float(row.get("quoted_spread", 0.02)))
        max_spread = max(self.simulator.config.spread_cost * 2, 0.01)
        spread = quoted_spread if np.isfinite(quoted_spread) and quoted_spread > 0 else max_spread
        spread = float(np.clip(spread, 0.001, max_spread))

        best_bid = max(0.001, midpoint - spread / 2)
        best_ask = min(0.999, midpoint + spread / 2)
        if best_ask <= best_bid:
            best_bid = max(0.001, midpoint - 0.01)
            best_ask = min(0.999, midpoint + 0.01)

        base_depth = max(float(row.get("avg_trade_size", 100.0)) * 10, 100.0)
        imbalance = float(np.clip(row.get("orderbook_imbalance", 0.0), -1.0, 1.0))
        bid_size = max(base_depth * (1 + imbalance), 1.0)
        ask_size = max(base_depth * (1 - imbalance), 1.0)

        return {
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_size": bid_size,
            "ask_size": ask_size,
        }

    def _record_equity(self, row: pd.Series) -> None:
        self.equity_curve.append(
            {
                "timestamp": pd.to_datetime(row["timestamp"]).isoformat(),
                "market_id": str(row["market_id"]),
                "capital": self.capital,
                "equity": self.capital,
            }
        )
