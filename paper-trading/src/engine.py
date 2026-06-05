"""Paper trading engine with multi-configuration fee and slippage modeling"""

import time
from datetime import datetime
from typing import Optional, Any
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger()


@dataclass
class PaperSimulationConfig:
    spread_cost: float = 0.002
    slippage_base: float = 0.0005
    slippage_factor: float = 0.05
    trading_fee: float = 0.0


@dataclass
class PaperPosition:
    id: str
    market_id: str
    outcome: str
    side: str
    entry_price_raw: float
    fill_price: float
    shares: float
    size: float  # stake cost
    entry_time: datetime
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    pnl: Optional[float] = None
    status: str = "OPEN"


class PaperTradingEngine:
    def __init__(
        self,
        name: str,
        initial_capital: float = 100.0,
        position_size: float = 0.005,
        confidence_threshold: float = 0.60,
        sim_config: Optional[PaperSimulationConfig] = None
    ):
        self.name = name
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position_size = position_size
        self.confidence_threshold = confidence_threshold
        self.sim_config = sim_config or PaperSimulationConfig()

        self.positions: dict[str, PaperPosition] = {}
        self.closed_positions: list[PaperPosition] = []
        self.trade_history: list[dict] = []
        self.equity_curve: list[dict] = [
            {
                "timestamp": datetime.utcnow().isoformat(),
                "capital": self.capital
            }
        ]

    def process_signal(
        self,
        market_id: str,
        probability_up: float,
        confidence: float,
        current_price: float,
        orderbook: Optional[dict] = None
    ) -> Optional[PaperPosition]:
        """Process an incoming signal and determine if a position should be opened"""
        if confidence < 0.5:
            logger.info("Low model confidence, skipping", name=self.name, confidence=confidence)
            return None

        # Determine signal based on probability of the outcome
        if probability_up >= self.confidence_threshold:
            return self._open_position(market_id, "UP", "BUY", current_price, orderbook)
        elif probability_up <= (1.0 - self.confidence_threshold):
            return self._open_position(market_id, "DOWN", "BUY", 1.0 - current_price, orderbook)
        
        return None

    def _open_position(
        self,
        market_id: str,
        outcome: str,
        side: str,
        price: float,
        orderbook: Optional[dict] = None
    ) -> Optional[PaperPosition]:
        """Open a new paper position with fee and slippage simulation.
        
        For Polymarket BTC markets, the orderbook from Gamma API contains
        best_bid/best_ask for the UP (YES) token. For DOWN positions, we
        invert: DOWN_ask = 1 - UP_bid.
        
        Args:
            price: The outcome share price (UP price for UP, DOWN price for DOWN)
            orderbook: Dict with best_ask, best_bid, ask_size, bid_size (all for UP token)
        """
        position_id = f"{market_id}_{outcome}_{int(time.time())}"

        # Prevent opening any position if this market already has an open position
        # (blocks both duplicate same-outcome AND opposite-outcome self-hedging)
        if any(p.market_id == market_id for p in self.positions.values()):
            logger.info(
                "Blocked: position already open for this market",
                name=self.name, market_id=market_id, outcome=outcome
            )
            return None

        # Calculate trade size (stake)
        trade_size = self.capital * self.position_size
        
        # Risk limits (max position sizing limits)
        if trade_size > self.capital * 0.05:
            trade_size = self.capital * 0.05

        total_exposure = sum(p.size for p in self.positions.values())
        if total_exposure + trade_size > self.capital * 0.20:
            logger.warning("Max exposure reached", name=self.name)
            return None

        # Resolve orderbook metrics (Polymarket orderbook is for UP/YES token)
        ob = orderbook or {}
        
        # Simulate fill price with slippage and spread
        if outcome == "UP":
            # For UP: buy at the ask price for the UP token
            best_ask = float(ob.get("best_ask", price))
            depth = float(ob.get("ask_size", 1000.0))
            impact = trade_size / depth if depth > 0 else 0.0
            slippage = self.sim_config.slippage_base + impact * self.sim_config.slippage_factor
            fill_price = min(max(best_ask + slippage, 0.001), 0.999)
        else:
            # For DOWN: the ask price is 1.0 - UP_best_bid
            # (buying DOWN shares = selling UP shares on the other side)
            up_best_bid = float(ob.get("best_bid", 1.0 - price))
            down_ask = 1.0 - up_best_bid
            depth = float(ob.get("bid_size", 1000.0))
            impact = trade_size / depth if depth > 0 else 0.0
            slippage = self.sim_config.slippage_base + impact * self.sim_config.slippage_factor
            fill_price = min(max(down_ask + slippage, 0.001), 0.999)

        # Apply trading fee
        fee_dollars = trade_size * self.sim_config.trading_fee
        cash_for_shares = max(trade_size - fee_dollars, 0.0)
        shares = cash_for_shares / fill_price if fill_price > 0 else 0.0

        if shares <= 0:
            logger.warning("Calculated shares are zero, skipping order", name=self.name)
            return None

        position = PaperPosition(
            id=position_id,
            market_id=market_id,
            outcome=outcome,
            side=side,
            entry_price_raw=price,
            fill_price=fill_price,
            shares=shares,
            size=trade_size,
            entry_time=datetime.utcnow()
        )

        self.positions[position_id] = position
        logger.info("Opened position", name=self.name, id=position_id,
                     outcome=outcome, fill_price=fill_price, shares=shares,
                     entry_price_raw=price)

        return position

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        resolved_outcome: Optional[str] = None
    ) -> Optional[PaperPosition]:
        """Close a paper position and settle PnL"""
        if position_id not in self.positions:
            return None

        position = self.positions[position_id]
        position.exit_price = exit_price
        position.exit_time = datetime.utcnow()
        position.status = "CLOSED"

        # Determine payout based on outcome resolution
        if resolved_outcome:
            if position.outcome == resolved_outcome:
                # YES contract resolves to $1.00 per share
                resolved_value = position.shares * 1.0
                position.pnl = resolved_value - position.size
            else:
                # NO contract resolves to $0.00
                position.pnl = -position.size
        else:
            # Manual resolution based on pricing diff (less typical for prediction markets)
            if position.outcome == "UP":
                position.pnl = (exit_price - position.fill_price) * position.shares
            else:
                position.pnl = (position.fill_price - exit_price) * position.shares

        # Update capital
        self.capital += position.pnl

        # Log to equity curve
        self.equity_curve.append({
            "timestamp": position.exit_time.isoformat(),
            "capital": self.capital
        })

        self.closed_positions.append(position)
        del self.positions[position_id]

        trade_record = {
            "id": position.id,
            "market_id": position.market_id,
            "outcome": position.outcome,
            "entry_price_raw": position.entry_price_raw,
            "fill_price": position.fill_price,
            "exit_price": position.exit_price,
            "size": position.size,
            "shares": position.shares,
            "pnl": position.pnl,
            "won": position.pnl > 0,
            "timestamp": position.exit_time.isoformat(),
        }
        self.trade_history.append(trade_record)

        logger.info("Closed position", name=self.name, id=position_id, pnl=position.pnl, capital=self.capital)

        return position

    def get_metrics(self) -> dict[str, Any]:
        """Retrieve metrics for this trading engine"""
        total_trades = len(self.closed_positions)
        winning_trades = len([p for p in self.closed_positions if p.pnl > 0])

        return {
            "name": self.name,
            "capital": self.capital,
            "initial_capital": self.initial_capital,
            "open_positions": len(self.positions),
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "win_rate": winning_trades / total_trades if total_trades > 0 else 0.0,
            "total_pnl": self.capital - self.initial_capital,
            "return_pct": ((self.capital - self.initial_capital) / self.initial_capital) * 100,
            "equity_curve": self.equity_curve
        }
