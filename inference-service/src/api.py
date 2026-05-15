"""FastAPI inference service"""

import time
from contextlib import asynccontextmanager
from typing import Optional

import structlog
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .model import ModelManager
from .predictor import Predictor

logger = structlog.get_logger()


class PredictionRequest(BaseModel):
    market_id: str
    timeframe: str


class PredictionResponse(BaseModel):
    market_id: str
    probability_up: float
    confidence: float
    suggested_action: str
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime: float


model_manager: Optional[ModelManager] = None
predictor: Optional[Predictor] = None
start_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_manager, predictor, start_time

    logger.info("Loading models...")
    start_time = time.time()

    model_manager = ModelManager()
    model_manager.load_all_models()

    predictor = Predictor(model_manager)

    logger.info("Models loaded successfully")
    yield

    logger.info("Shutting down...")


app = FastAPI(
    title="Polymarket Inference Service",
    description="ML inference service for Polymarket prediction markets",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    global model_manager, start_time

    return HealthResponse(
        status="healthy",
        model_loaded=model_manager is not None and model_manager.models_loaded(),
        uptime=time.time() - start_time,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    global predictor, model_manager

    if predictor is None or model_manager is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    try:
        result = predictor.predict(request.market_id, request.timeframe)

        return PredictionResponse(
            market_id=request.market_id,
            probability_up=result["probability_up"],
            confidence=result["confidence"],
            suggested_action=result["suggested_action"],
            timestamp=result["timestamp"],
        )
    except Exception as e:
        logger.error("Prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models")
async def list_models():
    global model_manager

    if model_manager is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    return {
        "models": model_manager.list_models(),
        "loaded": model_manager.models_loaded(),
    }
