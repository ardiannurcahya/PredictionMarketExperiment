"""FastAPI inference service with Prometheus metrics and Redis integration."""

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import structlog
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from pydantic import BaseModel
from starlette.responses import Response

from .model import ModelManager
from .predictor import Predictor

logger = structlog.get_logger()

# Metrics
prediction_requests = Counter(
    "inference_predictions_total",
    "Total prediction requests",
    ["timeframe", "action"],
)
prediction_latency = Histogram(
    "inference_prediction_latency_seconds",
    "Prediction latency in seconds",
    ["timeframe"],
)
cache_hit_ratio = Gauge(
    "inference_cache_hit_ratio",
    "Ratio of successful cache reads",
)
feature_fill_ratio = Gauge(
    "inference_feature_fill_ratio",
    "Fraction of features present in cache",
    ["market_id", "timeframe"],
)
models_loaded_gauge = Gauge(
    "inference_models_loaded",
    "Number of models loaded",
)
redis_healthy_gauge = Gauge(
    "inference_redis_healthy",
    "Redis connection status (1=healthy, 0=down)",
)


class PredictionRequest(BaseModel):
    market_id: str
    timeframe: str
    outcome: str = "UP"


class PredictionResponse(BaseModel):
    market_id: str
    timeframe: str
    outcome: str
    probability_up: float
    confidence: float
    suggested_action: str
    timestamp: str
    feature_count: int
    fill_ratio: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    redis_healthy: bool
    uptime: float


model_manager: Optional[ModelManager] = None
predictor: Optional[Predictor] = None
start_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_manager, predictor, start_time

    logger.info("inference.startup.begin")
    start_time = time.time()

    model_manager = ModelManager()
    loaded = model_manager.load_all_models()
    models_loaded_gauge.set(loaded)

    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    predictions_stream = os.getenv("PREDICTIONS_STREAM", "market:predictions")

    predictor = Predictor(
        model_manager=model_manager,
        redis_url=redis_url,
        predictions_stream=predictions_stream,
    )

    redis_healthy_gauge.set(1 if predictor.redis_healthy() else 0)

    logger.info("inference.startup.complete",
                models_loaded=loaded,
                redis_healthy=predictor.redis_healthy())

    yield

    logger.info("inference.shutdown.begin")
    if predictor and predictor.redis:
        predictor.redis.close()


app = FastAPI(
    title="Polymarket Inference Service",
    description="ML inference service for Polymarket prediction markets",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    global model_manager, predictor, start_time

    redis_ok = predictor.redis_healthy() if predictor else False
    redis_healthy_gauge.set(1 if redis_ok else 0)

    status = "healthy"
    if not redis_ok and model_manager and model_manager.models_loaded():
        status = "degraded"  # Redis down but models available
    elif not model_manager or not model_manager.models_loaded():
        status = "degraded"  # No models loaded

    return HealthResponse(
        status=status,
        model_loaded=model_manager is not None and model_manager.models_loaded(),
        redis_healthy=redis_ok,
        uptime=time.time() - start_time,
    )


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    global predictor, model_manager

    if predictor is None or model_manager is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    if not model_manager.models_loaded():
        raise HTTPException(status_code=503, detail="No models loaded")

    outcome = request.outcome.upper()
    if outcome not in ("UP", "DOWN"):
        raise HTTPException(status_code=400, detail="outcome must be UP or DOWN")

    start = time.time()
    try:
        result = predictor.predict(request.market_id, request.timeframe, outcome)
        elapsed = time.time() - start

        prediction_requests.labels(
            timeframe=request.timeframe,
            action=result["suggested_action"],
        ).inc()
        prediction_latency.labels(timeframe=request.timeframe).observe(elapsed)
        cache_hit_ratio.set(1.0 if result["feature_count"] > 0 else 0.0)
        feature_fill_ratio.labels(
            market_id=request.market_id,
            timeframe=request.timeframe,
        ).set(result["fill_ratio"])

        return PredictionResponse(
            market_id=result["market_id"],
            timeframe=result["timeframe"],
            outcome=outcome,
            probability_up=result["probability_up"],
            confidence=result["confidence"],
            suggested_action=result["suggested_action"],
            timestamp=result["timestamp"],
            feature_count=result["feature_count"],
            fill_ratio=result["fill_ratio"],
        )
    except ValueError as e:
        logger.warning("inference.predict.rejected",
                       market_id=request.market_id,
                       timeframe=request.timeframe, error=str(e))
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("inference.predict.failed",
                     market_id=request.market_id,
                     timeframe=request.timeframe, error=str(e))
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


@app.get("/features/{market_id}")
async def check_features(market_id: str, outcome: str = "UP", timeframe: str = "5m"):
    global predictor

    if predictor is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    available = predictor.check_feature_availability(market_id, outcome, timeframe)

    return {
        "market_id": market_id,
        "outcome": outcome,
        "timeframe": timeframe,
        "features_available": available,
    }
