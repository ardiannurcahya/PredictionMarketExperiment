"""Trade fill and market resolution simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import structlog

logger = structlog.get_logger()


@dataclass
class SimulationConfig:
    spread_cost: float = 0.01
    slippage_base: float = 0.001
    slippage_factor: float = 0.1
    trading_fee: float = 0.02


class TradeSimulator:
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()

    def simulate_fill(
        self,
        order_price: float,
        order_size: float,
        side: str,
        orderbook: dict,
    ) -> dict:
        """Simulate fill for a prediction-market order.

        ``order_size`` is a cash budget in dollars. Prices, spread, and
        slippage are per-share rates in [0, 1].
        """
        if side == "BUY":
            best_ask = float(orderbook.get("best_ask", order_price))
            slippage = self._calculate_slippage(order_size, orderbook, "BUY")
            fill_price = min(max(best_ask + slippage, 0.001), 0.999)
            slippage = max(fill_price - best_ask, 0.0)
        else:
            best_bid = float(orderbook.get("best_bid", order_price))
            slippage = self._calculate_slippage(order_size, orderbook, "SELL")
            fill_price = min(max(best_bid - slippage, 0.001), 0.999)
            slippage = max(best_bid - fill_price, 0.0)

        fee_dollars = order_size * self.config.trading_fee
        cash_for_shares = max(order_size - fee_dollars, 0.0)
        shares = cash_for_shares / fill_price if fill_price > 0 else 0.0

        midpoint = min(max(float(order_price), 0.001), 0.999)
        spread_per_share = max(fill_price - slippage - midpoint, 0.0) if side == "BUY" else max(midpoint - (fill_price + slippage), 0.0)
        spread_cost = spread_per_share * shares
        slippage_cost = slippage * shares
        total_cost = spread_cost + slippage_cost + fee_dollars

        return {
            "fill_price": fill_price,
            "spread_cost": spread_cost,
            "slippage": slippage_cost,
            "trading_fee": fee_dollars,
            "total_cost": total_cost,
            "shares": shares,
            "cash_cost": order_size,
            "effective_price": order_size / shares if shares > 0 else fill_price,
        }

    def _calculate_slippage(
        self,
        order_size: float,
        orderbook: dict,
        side: str,
    ) -> float:
        if side == "BUY":
            depth = float(orderbook.get("ask_size", 1000.0))
        else:
            depth = float(orderbook.get("bid_size", 1000.0))

        impact = order_size / depth if depth > 0 else 0.0
        return self.config.slippage_base + impact * self.config.slippage_factor

    def simulate_resolution(
        self,
        position_price: float,
        position_size: float,
        outcome: str,
        actual_outcome: str,
        cash_cost: Optional[float] = None,
    ) -> dict:
        """Simulate settlement for a YES share on one outcome row."""
        entry_price = min(max(position_price, 0.0), 1.0)
        cost_basis = float(cash_cost) if cash_cost is not None else position_size * entry_price
        if outcome == actual_outcome:
            resolved_value = position_size
            pnl = resolved_value - cost_basis
        else:
            resolved_value = 0.0
            pnl = -cost_basis

        return {
            "outcome": outcome,
            "actual_outcome": actual_outcome,
            "won": outcome == actual_outcome,
            "pnl": pnl,
            "resolved_value": resolved_value,
        }
