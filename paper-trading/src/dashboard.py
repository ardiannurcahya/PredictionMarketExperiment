"""Paper trading dashboard API"""

from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .engine import PaperTradingEngine
from .tracker import PositionTracker

app = FastAPI(title="Paper Trading Dashboard")

engine: Optional[PaperTradingEngine] = None
tracker: Optional[PositionTracker] = None


class SignalRequest(BaseModel):
    market_id: str
    probability_up: float
    confidence: float
    current_price: float


class CloseRequest(BaseModel):
    position_id: str
    exit_price: float
    resolved_outcome: Optional[str] = None


@app.on_event("startup")
async def startup():
    global engine, tracker
    engine = PaperTradingEngine()
    tracker = PositionTracker()


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/metrics")
async def get_metrics():
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return engine.get_metrics()


@app.get("/positions")
async def get_positions():
    if tracker is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return tracker.get_all_positions()


@app.post("/signal")
async def process_signal(request: SignalRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    position = engine.process_signal(
        request.market_id,
        request.probability_up,
        request.confidence,
        request.current_price,
    )

    if position:
        if tracker:
            tracker.add_position(position.id, {
                "market_id": position.market_id,
                "outcome": position.outcome,
                "entry_price": position.entry_price,
                "size": position.size,
                "status": "OPEN",
            })

        return {
            "position_id": position.id,
            "outcome": position.outcome,
            "entry_price": position.entry_price,
            "size": position.size,
        }

    return {"message": "No trade signal"}


@app.post("/close")
async def close_position(request: CloseRequest):
    if engine is None or tracker is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    position = engine.close_position(
        request.position_id,
        request.exit_price,
        request.resolved_outcome,
    )

    if position:
        tracker.remove_position(request.position_id)
        return {
            "position_id": position.id,
            "pnl": position.pnl,
            "exit_price": position.exit_price,
        }

    raise HTTPException(status_code=404, detail="Position not found")


@app.get("/history")
async def get_history():
    if engine is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return engine.trade_history
