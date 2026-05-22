"""Performance metrics calculation"""

import pandas as pd
import numpy as np
from typing import Any

import structlog

logger = structlog.get_logger()


def _trade_pnl(trade: dict) -> float:
    if "net_pnl" in trade:
        return trade.get("net_pnl", 0.0)
    return trade.get("pnl", 0.0)


def calculate_pnl_metrics(trades: list[dict]) -> dict[str, Any]:
    """Calculate PnL metrics from trade list"""
    if not trades:
        return {}

    pnls = [_trade_pnl(t) for t in trades]
    winning = [p for p in pnls if p > 0]
    losing = [p for p in pnls if p <= 0]

    return {
        "total_pnl": sum(pnls),
        "avg_pnl": np.mean(pnls),
        "max_pnl": max(pnls) if pnls else 0,
        "min_pnl": min(pnls) if pnls else 0,
        "winning_trades": len(winning),
        "losing_trades": len(losing),
        "win_rate": len(winning) / len(pnls) if pnls else 0,
        "avg_win": np.mean(winning) if winning else 0,
        "avg_loss": np.mean(losing) if losing else 0,
    }


def calculate_risk_metrics(equity_curve: pd.Series) -> dict[str, float]:
    """Calculate risk metrics from equity curve"""
    if equity_curve.empty:
        return {}

    returns = equity_curve.pct_change().dropna()

    max_drawdown = calculate_max_drawdown(equity_curve)
    sharpe_ratio = calculate_sharpe_ratio(returns)
    sortino_ratio = calculate_sortino_ratio(returns)
    calmar_ratio = calculate_calmar_ratio(returns, max_drawdown)

    return {
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "volatility": returns.std() * np.sqrt(252),
        "downside_volatility": returns[returns < 0].std() * np.sqrt(252) if len(returns[returns < 0]) > 0 else 0,
    }


def calculate_max_drawdown(equity: pd.Series) -> float:
    """Calculate maximum drawdown"""
    peak = equity.expanding(min_periods=1).max()
    drawdown = (equity - peak) / peak
    return abs(drawdown.min())


def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods: int = 252,
) -> float:
    """Calculate Sharpe ratio"""
    if returns.empty or returns.std() == 0:
        return 0.0

    excess_returns = returns - risk_free_rate / periods
    return np.sqrt(periods) * excess_returns.mean() / excess_returns.std()


def calculate_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods: int = 252,
) -> float:
    """Calculate Sortino ratio"""
    if returns.empty:
        return 0.0

    excess_returns = returns - risk_free_rate / periods
    downside_returns = returns[returns < 0]

    if downside_returns.empty or downside_returns.std() == 0:
        return 0.0

    return np.sqrt(periods) * excess_returns.mean() / downside_returns.std()


def calculate_calmar_ratio(
    returns: pd.Series,
    max_drawdown: float,
    periods: int = 252,
) -> float:
    """Calculate Calmar ratio"""
    if max_drawdown == 0:
        return 0.0

    annual_return = returns.mean() * periods
    return annual_return / max_drawdown


def calculate_profit_factor(trades: list[dict]) -> float:
    """Calculate profit factor"""
    if not trades:
        return 0.0

    pnls = [_trade_pnl(t) for t in trades]
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))

    return gross_profit / gross_loss if gross_loss > 0 else float("inf")


def calculate_expectancy(trades: list[dict]) -> float:
    """Calculate expectancy per trade"""
    if not trades:
        return 0.0

    pnls = [_trade_pnl(t) for t in trades]
    return np.mean(pnls)


def generate_metrics_report(trades: list[dict], equity_curve: pd.Series) -> dict[str, Any]:
    """Generate comprehensive metrics report"""
    pnl_metrics = calculate_pnl_metrics(trades)
    risk_metrics = calculate_risk_metrics(equity_curve)
    profit_factor = calculate_profit_factor(trades)
    expectancy = calculate_expectancy(trades)

    return {
        **pnl_metrics,
        **risk_metrics,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
    }
