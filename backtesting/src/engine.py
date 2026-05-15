"""Backtesting engine"""

import pandas as pd
import numpy as np
from typing import Optional, Any
from dataclasses import dataclass

import structlog

logger = structlog.get_logger()


@dataclass
class Trade:
    id: str
    market_id: str
    outcome: str
    side: str
    entry_price: float
    exit_price: Optional[float]
    size: float
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp]
    pnl: Optional[float]
    status: str


class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = 10000.0,
        position_size: float = 0.02,
        max_position_per_market: float = 0.05,
        max_total_exposure: float = 0.20,
    ):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position_size = position_size
        self.max_position_per_market = max_position_per_market
        self.max_total_exposure = max_total_exposure

        self.trades: list[Trade] = []
        self.open_positions: dict[str, Trade] = {}
        self.equity_curve: list[dict[str, Any]] = []

    def run(
        self,
        df: pd.DataFrame,
        predictions: pd.Series,
        market_id: str,
    ) -> dict[str, Any]:
        """Run backtest"""
        logger.info("Starting backtest", rows=len(df), market_id=market_id)

        for i in range(len(df)):
            row = df.iloc[i]
            pred = predictions.iloc[i]

            self._process_signals(row, pred, market_id, i)
            self._update_equity(row, i)

        self._close_all_positions(df.iloc[-1])

        return self._calculate_metrics()

    def _process_signals(
        self,
        row: pd.Series,
        prediction: float,
        market_id: str,
        index: int,
    ):
        """Process trading signals"""
        if prediction > 0.6:
            self._open_position(row, market_id, "UP", "BUY", index)
        elif prediction < 0.4:
            self._open_position(row, market_id, "DOWN", "BUY", index)

    def _open_position(
        self,
        row: pd.Series,
        market_id: str,
        outcome: str,
        side: str,
        index: int,
    ):
        """Open a new position"""
        position_id = f"{market_id}_{outcome}_{index}"

        if position_id in self.open_positions:
            return

        trade_size = self.capital * self.position_size

        if trade_size > self.capital * self.max_position_per_market:
            trade_size = self.capital * self.max_position_per_market

        total_exposure = sum(t.size for t in self.open_positions.values())
        if total_exposure + trade_size > self.capital * self.max_total_exposure:
            return

        trade = Trade(
            id=position_id,
            market_id=market_id,
            outcome=outcome,
            side=side,
            entry_price=row.get("midpoint", row.get("close_odds", 0.5)),
            exit_price=None,
            size=trade_size,
            entry_time=row.name if hasattr(row, "name") else pd.Timestamp.now(),
            exit_time=None,
            pnl=None,
            status="OPEN",
        )

        self.open_positions[position_id] = trade
        self.trades.append(trade)

    def _close_position(
        self,
        position_id: str,
        exit_price: float,
        exit_time: pd.Timestamp,
    ):
        """Close an existing position"""
        if position_id not in self.open_positions:
            return

        trade = self.open_positions[position_id]
        trade.exit_price = exit_price
        trade.exit_time = exit_time
        trade.status = "CLOSED"

        if trade.outcome == "UP":
            trade.pnl = (exit_price - trade.entry_price) * trade.size
        else:
            trade.pnl = (trade.entry_price - exit_price) * trade.size

        self.capital += trade.pnl

        del self.open_positions[position_id]

    def _close_all_positions(self, row: pd.Series):
        """Close all open positions"""
        for position_id in list(self.open_positions.keys()):
            self._close_position(
                position_id,
                row.get("midpoint", row.get("close_odds", 0.5)),
                row.name if hasattr(row, "name") else pd.Timestamp.now(),
            )

    def _update_equity(self, row: pd.Series, index: int):
        """Update equity curve"""
        unrealized_pnl = 0
        for trade in self.open_positions.values():
            current_price = row.get("midpoint", row.get("close_odds", trade.entry_price))
            if trade.outcome == "UP":
                unrealized_pnl += (current_price - trade.entry_price) * trade.size
            else:
                unrealized_pnl += (trade.entry_price - current_price) * trade.size

        self.equity_curve.append({
            "index": index,
            "timestamp": row.name if hasattr(row, "name") else index,
            "capital": self.capital,
            "unrealized_pnl": unrealized_pnl,
            "equity": self.capital + unrealized_pnl,
        })

    def _calculate_metrics(self) -> dict[str, Any]:
        """Calculate backtest metrics"""
        if not self.trades:
            return {}

        closed_trades = [t for t in self.trades if t.status == "CLOSED"]
        winning_trades = [t for t in closed_trades if t.pnl > 0]
        losing_trades = [t for t in closed_trades if t.pnl <= 0]

        total_pnl = sum(t.pnl for t in closed_trades)
        win_rate = len(winning_trades) / len(closed_trades) if closed_trades else 0

        gross_profit = sum(t.pnl for t in winning_trades)
        gross_loss = abs(sum(t.pnl for t in losing_trades))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        equity_df = pd.DataFrame(self.equity_curve)
        if not equity_df.empty:
            max_drawdown = self._calculate_max_drawdown(equity_df["equity"])
            sharpe_ratio = self._calculate_sharpe_ratio(equity_df["equity"])
        else:
            max_drawdown = 0
            sharpe_ratio = 0

        return {
            "total_trades": len(closed_trades),
            "winning_trades": len(winning_trades),
            "losing_trades": len(losing_trades),
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "profit_factor": profit_factor,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe_ratio,
            "final_equity": self.capital,
            "return_pct": (self.capital - self.initial_capital) / self.initial_capital * 100,
        }

    def _calculate_max_drawdown(self, equity: pd.Series) -> float:
        """Calculate maximum drawdown"""
        peak = equity.expanding(min_periods=1).max()
        drawdown = (equity - peak) / peak
        return abs(drawdown.min())

    def _calculate_sharpe_ratio(self, equity: pd.Series, risk_free_rate: float = 0.0) -> float:
        """Calculate Sharpe ratio"""
        returns = equity.pct_change().dropna()
        if returns.empty:
            return 0.0

        excess_returns = returns - risk_free_rate / 252
        return np.sqrt(252) * excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0.0
