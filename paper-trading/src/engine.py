"""Paper trading engine"""

import time
from datetime import datetime
from typing import Optional, Any
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger()


@dataclass
class PaperPosition:
    id: str
    market_id: str
    outcome: str
    side: str
    entry_price: float
    size: float
    entry_time: datetime
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    pnl: Optional[float] = None
    status: str = "OPEN"


class PaperTradingEngine:
    def __init__(
        self,
        initial_capital: float = 10000.0,
        position_size: float = 0.02,
        confidence_threshold: float = 0.6,
    ):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position_size = position_size
        self.confidence_threshold = confidence_threshold

        self.positions: dict[str, PaperPosition] = {}
        self.closed_positions: list[PaperPosition] = []
        self.trade_history: list[dict] = []

    def process_signal(
        self,
        market_id: str,
        probability_up: float,
        confidence: float,
        current_price: float,
    ) -> Optional[PaperPosition]:
        """Process a trading signal"""
        if confidence < 0.5:
            logger.info("Low confidence, skipping", confidence=confidence)
            return None

        if probability_up > self.confidence_threshold:
            return self._open_position(market_id, "UP", "BUY", current_price)
        elif probability_up < (1 - self.confidence_threshold):
            return self._open_position(market_id, "DOWN", "BUY", current_price)
        else:
            logger.info("No clear signal", probability_up=probability_up)
            return None

    def _open_position(
        self,
        market_id: str,
        outcome: str,
        side: str,
        price: float,
    ) -> Optional[PaperPosition]:
        """Open a new paper position"""
        position_id = f"{market_id}_{outcome}_{int(time.time())}"

        if position_id in self.positions:
            return None

        trade_size = self.capital * self.position_size
        if trade_size > self.capital * 0.05:
            trade_size = self.capital * 0.05

        total_exposure = sum(p.size for p in self.positions.values())
        if total_exposure + trade_size > self.capital * 0.20:
            logger.warning("Max exposure reached")
            return None

        position = PaperPosition(
            id=position_id,
            market_id=market_id,
            outcome=outcome,
            side=side,
            entry_price=price,
            size=trade_size,
            entry_time=datetime.utcnow(),
        )

        self.positions[position_id] = position
        logger.info("Opened position", id=position_id, outcome=outcome, price=price)

        return position

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        resolved_outcome: Optional[str] = None,
    ) -> Optional[PaperPosition]:
        """Close a paper position"""
        if position_id not in self.positions:
            return None

        position = self.positions[position_id]
        position.exit_price = exit_price
        position.exit_time = datetime.utcnow()
        position.status = "CLOSED"

        if resolved_outcome:
            if position.outcome == resolved_outcome:
                position.pnl = position.size * (1 - position.entry_price)
            else:
                position.pnl = -position.size * position.entry_price
        else:
            if position.outcome == "UP":
                position.pnl = (exit_price - position.entry_price) * position.size
            else:
                position.pnl = (position.entry_price - exit_price) * position.size

        self.capital += position.pnl

        self.closed_positions.append(position)
        del self.positions[position_id]

        self.trade_history.append({
            "id": position.id,
            "market_id": position.market_id,
            "outcome": position.outcome,
            "entry_price": position.entry_price,
            "exit_price": position.exit_price,
            "pnl": position.pnl,
            "timestamp": position.exit_time.isoformat(),
        })

        logger.info("Closed position", id=position_id, pnl=position.pnl)

        return position

    def get_metrics(self) -> dict[str, Any]:
        """Get current trading metrics"""
        total_trades = len(self.closed_positions)
        winning_trades = len([p for p in self.closed_positions if p.pnl > 0])

        return {
            "capital": self.capital,
            "initial_capital": self.initial_capital,
            "open_positions": len(self.positions),
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "win_rate": winning_trades / total_trades if total_trades > 0 else 0,
            "total_pnl": self.capital - self.initial_capital,
            "return_pct": (self.capital - self.initial_capital) / self.initial_capital * 100,
        }
