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
        """Simulate fill cost on a prediction-market orderbook snapshot."""
        if side == "BUY":
            best_ask = float(orderbook.get("best_ask", order_price))
            slippage = self._calculate_slippage(order_size, orderbook, "BUY")
            fill_price = best_ask + slippage
        else:
            best_bid = float(orderbook.get("best_bid", order_price))
            slippage = self._calculate_slippage(order_size, orderbook, "SELL")
            fill_price = best_bid - slippage

        spread_cost = max((float(orderbook.get("best_ask", order_price)) - float(orderbook.get("best_bid", order_price))) / 2, 0.0)
        trading_fee = fill_price * self.config.trading_fee
        total_cost = spread_cost + slippage + trading_fee

        return {
            "fill_price": fill_price,
            "spread_cost": spread_cost,
            "slippage": slippage,
            "trading_fee": trading_fee,
            "total_cost": total_cost,
            "effective_price": fill_price + total_cost if side == "BUY" else fill_price - total_cost,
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
    ) -> dict:
        """Simulate settlement for a YES share on one outcome row."""
        entry_price = min(max(position_price, 0.0), 1.0)
        if outcome == actual_outcome:
            pnl = position_size * (1 - entry_price)
            resolved_value = position_size
        else:
            pnl = -position_size * entry_price
            resolved_value = 0.0

        return {
            "outcome": outcome,
            "actual_outcome": actual_outcome,
            "won": outcome == actual_outcome,
            "pnl": pnl,
            "resolved_value": resolved_value,
        }
