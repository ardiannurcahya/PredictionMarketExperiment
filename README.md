# Polymarket ML Trading System

Autonomous machine learning trading system for Polymarket BTC prediction markets.

## Overview

This system collects real-time data from Polymarket prediction markets, builds ML-ready datasets, trains predictive models, and executes trades automatically.

### Supported Markets

- BTC 5-minute prediction market (UP/DOWN)
- BTC 15-minute prediction market (UP/DOWN)
- BTC 1-hour prediction market (UP/DOWN)

## Architecture

```
Polymarket APIs (Gamma, Data, CLOB)
         │
         ▼
   Collector (Go)
         │
         ▼
   Redis Streams
         │
    ┌────┴────┐
    ▼         ▼
Features   Execution
 (Python)    (Go)
    │
    ▼
ML Inference (XGBoost)
    │
    ▼
Signal Engine
```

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
- Miniconda

### 1. Clone Repository

```bash
git clone <repository-url>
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

### 4. Setup Python Environment

```bash
conda env create -f environment.yml
conda activate polymarket-trading
```

### 5. Verify Services

```bash
docker compose ps
```

Services available at:
- Redis: localhost:6379
- ClickHouse: localhost:8123
- Grafana: localhost:3000 (admin/admin)
- Prometheus: localhost:9090
- MLflow: localhost:5000

## Project Structure

```
polymarket-trading/
├── collector-go/          # Data collection service (Go)
├── candle-engine/         # Candle aggregation service (Python)
├── feature-engine/        # Feature engineering (Python)
├── dataset-builder/       # ML dataset creation
├── ml-training/           # Model training pipeline
├── inference-service/     # Real-time prediction API
├── execution-engine/      # Live trading execution
├── backtesting/           # Historical simulation
├── paper-trading/         # Paper trading engine
├── monitoring/            # Prometheus & Grafana configs
├── infra/                 # Infrastructure configs
├── scripts/               # Utility scripts
├── docker-compose.yml     # Docker services
├── config.yaml            # Application config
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
| 5 | Feature Engineering | Pending |
| 6 | Dataset Builder | Pending |
| 7 | ML Training Pipeline | Pending |
| 8 | Backtesting Engine | Pending |
| 9 | Inference Service | Pending |
| 10 | Paper Trading (30 days) | Pending |
| 11 | Execution Engine | Pending |
| 12 | Risk Management | Pending |
| 13 | Monitoring Stack | Pending |
| 14 | Production Deployment | Pending |

## Paper Trading Validation

Before live trading, the system must pass 30-day paper trading validation:

- Win rate > 55%
- Profit factor > 1.5
- Max drawdown < 15%
- Sharpe ratio > 1.0
- Total trades > 100

## Risk Management

- Max position per market: 5%
- Max total exposure: 20%
- Max daily loss: 3%
- Max drawdown: 15%
- Circuit breaker on system issues

## API Endpoints

### Polymarket APIs

- **Gamma API**: https://gamma-api.polymarket.com (market discovery)
- **Data API**: https://data-api.polymarket.com (trades, positions)
- **CLOB API**: https://clob.polymarket.com (orderbook, trading)

### Internal APIs

- **Inference Service**: http://localhost:8000/predict
- **Health Check**: http://localhost:8000/health

## Configuration

Main configuration file: `config.yaml`

Key settings:
- Market selection (BTC 5m/15m/1h)
- Risk parameters
- ML model settings
- Feature engineering windows

## Monitoring

Grafana dashboards for:
- System health
- Data pipeline metrics
- Trading performance
- ML model performance

## Git History

```
c477a37 Phase 3: Storage Layer
19b0540 Update README.md with Phase 2 completion status
7b522df Phase 2: WebSocket Collector
1cb5a42 Update README.md with Phase 0-1 completion status
cf5bef2 Phase 1: Repository foundation
d8b7472 Phase 0: Initial environment setup
```

### Phase 0 Deliverables
- Docker Compose (Redis, ClickHouse, Grafana, Prometheus, MLflow)
- Configuration files (config.yaml, .env.example)
- Infrastructure configs (ClickHouse schema, Redis, Prometheus)

### Phase 1 Deliverables
- Go collector with API clients (Gamma, CLOB, Data)
- Redis publisher
- Python services structure (6 services)
- Conda environment with all dependencies
- Requirements.txt for each service

### Phase 2 Deliverables
- Enhanced API clients with rate limiting and flexible type handling
- Market discovery service for BTC markets
- Polling manager with configurable intervals
- ClickHouse consumer for data persistence
- Health check endpoint on port 9100
- Tested with Polymarket APIs successfully

### Phase 3 Deliverables
- Enhanced ClickHouse consumer with actual data inserts
- ClickHouse Go client integration
- Flexible type handling for API responses
- Python data archiver service for Parquet export
- Tested data pipeline end-to-end
- Verified data stored in ClickHouse (989 orderbook records)

### Phase 4 Deliverables
- Candle Engine service (Python) for OHLCV aggregation
- OHLCV generator supporting 5m, 15m, 1h timeframes
- Midprice calculator with spread and imbalance metrics
- Market state tracker for volume, trade intensity, and time-to-resolution
- ClickHouse writer with batch inserts
- Docker container with health checks
- Unit tests for all components
- Real-time processing from Redis streams
- Comprehensive configuration system

## License

Private - All rights reserved

## Support

For questions or issues, refer to `implementation_plan.md` for detailed documentation.
