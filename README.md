# Polymarket ML Trading System

Autonomous machine learning trading system for Polymarket BTC prediction markets.

## Overview

This system collects real-time data from Polymarket prediction markets, builds ML-ready datasets, trains predictive models, and executes trades automatically.

### Supported Markets

- BTC 5-minute prediction market (UP/DOWN)
- BTC 15-minute prediction market (UP/DOWN)

## Architecture (Actual)

```
Polymarket APIs (Gamma, Data, CLOB)
        │
        ├── CLOB API ──► Collector (Go) ──► Redis stream `market:orderbook`
        │                                              │
        │                              ┌───────────────┼──────────────┐
        │                              ▼               ▼              ▼
        │                         ClickHouse      Candle Engine   Feature Computer
        │                         (orderbook)     (Python)        (Python)
        │                              │              │              │
        │                              │              ▼              │
        │                              │         ClickHouse          │
        │                              │         (candles)           │
        │                              │                             │
        │                              │              ┌──────────────┘
        │                              │              ▼
        │                              │    Feature Computer consumes
        │                              │    trades + orderbook + candles
        │                              │    → 27 features per market per event
        │                              │    → Redis Hash cache (online inference)
        │                              │    → ClickHouse features_eav (ML training)
        │                              │    → BTC prices (CoinGecko) + labels
        │                              │
        └── Data API ──► Trade Fetcher (Python) ──► Redis stream `market:trades`
                                                              │
                                                              ▼
                                                         ClickHouse
                                                         (trades)
```

Redis is the central message bus. All real-time data flows through Redis streams; downstream consumers read and write to ClickHouse. There are 4 named streams: `market:trades`, `market:orderbook`, `market:features`, `market:predictions`.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Collector | Go |
| Feature Engineering | Python |
| ML Training | Python + XGBoost |
| Streaming | Redis |
| Storage | ClickHouse |
| API | FastAPI |
| Monitoring | Prometheus + Grafana |
| Deployment | Docker Compose |
| Experiment Tracking | MLflow |

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Go 1.21+
- Python 3.12+

### 1. Clone Repository

```bash
git clone https://github.com/ardiannurcahya/polymarket-ai-trading-experiment.git
cd polymarket-trading
```

### 2. Setup Environment

```bash
cp .env.example .env
# Edit .env with your credentials
```

### 3. Start Infrastructure

```bash
docker compose up -d
```

### 4. Verify Services

```bash
docker compose ps
```

Services available at:
- Redis: localhost:6379
- ClickHouse: localhost:8123 (HTTP), localhost:9000 (native)
- Grafana: localhost:3000 (admin/admin)
- Prometheus: localhost:9090
- MLflow: localhost:5000
- Collector metrics: localhost:9100
- Candle Engine metrics: localhost:9101
- Feature Computer metrics: localhost:9105
- Inference Service: localhost:9102

## Project Structure

```
polymarket-trading/
├── collector-go/          # Data collection service (Go)
├── candle-engine/         # Candle aggregation service (Python)
├── feature-computer/      # Streaming feature engineering (Python)
├── feature-engine/        # Polymarket-specific features (Python)
├── dataset-builder/       # ML dataset creation
├── ml-training/           # Model training pipeline
├── inference-service/     # Real-time prediction API (FastAPI)
├── execution-engine/      # Live trading execution (empty)
├── backtesting/           # Historical simulation
├── paper-trading/         # Paper trading engine
├── monitoring/            # Prometheus & Grafana configs
├── infra/                 # Infrastructure configs (ClickHouse, Redis)
├── scripts/               # Utility scripts
├── docker-compose.yml     # Local dev Docker services
├── docker-compose-fetch.yml # VPS deploy (GHCR images)
├── CLAUDE.md              # Claude Code guidance
└── implementation_plan.md # Detailed implementation plan
```

## Development Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Environment Setup | ✅ Done |
| 1 | Repository Foundation | ✅ Done |
| 2 | WebSocket Collector | ✅ Done |
| 3 | Storage Layer | ✅ Done |
| 4 | Candle Aggregation | ✅ Done |
| 5 | Feature Engineering | ✅ Done |
| 6 | Inference Service (wire to Redis) | ✅ Done |
| 7 | Dataset Builder | ✅ Done |
| 8 | ML Training Pipeline | ✅ Baseline 5m + 15m models live |
| 9 | Backtesting Engine | ✅ Baseline runnable |
| 10 | Paper Trading (30 days) | ⏳ Pending |
| 11 | Execution Engine | ⏳ Pending |
| 12 | Risk Management | ⏳ Pending |
| 13 | Monitoring Stack | ✅ Done |
| 14 | Production Deployment | 🔧 Partial (CI/CD + VPS deploy exists) |

### Phase 6 Deliverables
- Inference Service — real-time predictions from Redis feature cache
- `_get_latest_features()` — reads 27 features via `HGETALL` in one Redis call
- `Predictor` — feature vector assembly, XGBoost inference, confidence scoring
- Redis stream publishing — predictions written to `market:predictions` (maxlen=10000)
- Prometheus metrics — `inference_predictions_total`, `inference_prediction_latency_seconds`, cache hit/fill ratios
- FastAPI endpoints — `/health` (Redis+model status), `/predict` (UP/DOWN outcome), `/models`, `/metrics`, `/features/{id}`
- Dockerfile + docker-compose integration (port 9102)
- 36 unit tests (predictor, model manager, API)

### Phase 5 Deliverables
- Feature Computer — streaming feature engineering with 27 features (4 groups: odds, microstructure, btc, cross_market)
- O(1) running statistics (EMA, Welford) for incremental computation
- BTC price feed via CoinGecko (Binance geo-blocked in Indonesia), Coinbase fallback
- Label generator using BTC prices + market_resolutions for binary UP/DOWN targets
- Redis Hash cache for low-latency inference (1 Redis call per prediction)
- ClickHouse EAV storage (features_eav, btc_prices, labels)
- State checkpointing for crash recovery (<30s data loss)
- Prometheus metrics on port 9105
- 36 unit tests + comprehensive E2E validation pipeline (79 checks)

### Phase 8 Baseline (Live Now)
- `ml-training/main.py status` shows dataset row counts and adaptive validation sizes for `5m` and `15m`
- `ml-training/main.py validate --auto-validate` runs walk-forward validation sized to the current dataset
- `ml-training/main.py train` trains one timeframe and writes model metadata + feature importance CSV
- `ml-training/main.py train-all` trains both `5m` and `15m` in one command
- Inference service currently loads both baseline models: `5m` and `15m`
- `15m` training uses dataset-builder raw-history backfill when `features_eav` history does not yet overlap resolved labels

### Phase 9 Baseline (Live Now)
- `backtesting/main.py status` checks dataset and model readiness for `5m` and `15m`
- `backtesting/main.py backtest` runs one timeframe backtest from model + dataset artifacts
- `backtesting/main.py backtest-all` runs both timeframes and exports:
- metrics JSON
- trades CSV
- equity curve CSV
- Backtest entries treat position size as a dollar budget, convert it to shares at the simulated fill price, and settle shares at market resolution. Spread, slippage, and fees are reported as dollar costs and are not subtracted a second time from PnL.

## ClickHouse Tables (Phase 1-5)

| Table | Purpose | Status |
|-------|---------|--------|
| polymarket_trades | Raw trade data | ✅ Flowing |
| polymarket_orderbook | Raw orderbook snapshots | ✅ Flowing |
| polymarket_candles | OHLCV candles (5m/15m) | ✅ Flowing |
| features_eav | 27 features in EAV format | ✅ Flowing (5m live, 15m live after candle-stream fix) |
| btc_prices | BTC/USD price per minute | ✅ Flowing (CoinGecko, started 2026-05-18) |
| labels | Binary UP/DOWN labels per resolved market | ✅ Flowing (3 labels, accumulating) |
| market_resolutions | Settled market results | ✅ Flowing |

## Paper Trading Validation

Before live trading, the system must pass 30-day paper trading validation:

- Win rate > 55%
- Profit factor > 1.5
- Max drawdown < 15%
- Sharpe ratio > 1.0
- Total trades > 100

## Current Status & Next Steps

**Done (Phase 0-9 baseline):** Data pipeline end-to-end - market data -> Redis streams -> features + labels -> ClickHouse -> datasets -> models -> inference -> backtesting.

**Live now:** `btc_5m_v1.joblib` and `btc_15m_v1.joblib` are both trained and loaded by the inference service.

**Validation guardrail:** current models are baseline artifacts only. The available labeled data is still below the threshold needed for a meaningful trading decision, so use the current backtest only to validate workflow mechanics, not strategy profitability.

**Workflow fixes applied after audit:**
- Backtesting uses consistent dollar/share accounting and no longer double-counts costs.
- Candle Engine uses producer event timestamps when available and publishes completed candles to downstream consumers.
- Labels are keyed/deduplicated by `(market_id, timeframe)` so 5m and 15m labels do not replace each other.
- Feature checkpoint snapshot TTL is 60 minutes instead of 5 minutes.
- Paper trading position tracker uses per-instance state.

**Important implementation note:** `15m` historical training currently uses a raw-history dataset fallback in `dataset-builder` when `features_eav` has not yet accumulated overlapping resolved-market snapshots. Realtime `15m` features are now flowing through `market:candles` into `features_eav` after the candle-stream publishing fix.

**Phase 8 commands:**

```bash
cd ml-training

# Inspect current dataset readiness
python main.py status --dataset-dir ../dataset-builder/data/datasets

# Adaptive walk-forward validation on current live data
python main.py validate --timeframe 5m --input-file ../dataset-builder/data/datasets/5m/training/training_5m.parquet --auto-validate
python main.py validate --timeframe 15m --input-file ../dataset-builder/data/datasets/15m/training/training_15m.parquet --auto-validate

# Train both baseline models and write metadata / feature importance artifacts
python main.py train-all --dataset-dir ../dataset-builder/data/datasets --output-dir ../models --min-rows 20 --auto-validate
```

**Phase 9 commands:**

```bash
cd backtesting

# Inspect model/dataset readiness
python main.py status --dataset-dir ../dataset-builder/data/datasets --models-dir ../models

# Run one timeframe backtest
python main.py backtest --timeframe 5m --dataset-dir ../dataset-builder/data/datasets --models-dir ../models --output-dir ../backtesting-output

# Run both baseline backtests
python main.py backtest-all --dataset-dir ../dataset-builder/data/datasets --models-dir ../models --output-dir ../backtesting-output
```

**Next immediate task:** Accumulate more overlapping resolved labels and realtime `15m` feature history, then retrain with larger sample sizes and add proper walk-forward folds.

**Data collection started:** 2026-05-18. First model trainable after ~2026-06-17.

## CI/CD & Security

- Dependabot configured for all ecosystems (Python, Go, Docker, GitHub Actions)
- Dependabot PRs skip Docker builds to save CI tokens
- Vulnerable dependencies updated (Go 1.26.3, fastapi 0.136.1, python-dotenv 1.2.2, requests 2.33.0)
- `.gitignore` covers local artifacts (datasets, models, backtesting output)

## License

Private - All rights reserved
