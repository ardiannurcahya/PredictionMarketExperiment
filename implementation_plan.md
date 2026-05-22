# Polymarket ML Trading System — Detailed Implementation Plan

## Objective

Build an autonomous machine learning trading system for Polymarket that:

* Collects real-time market data from Polymarket APIs
* Stores historical orderbook and trades
* Builds ML-ready datasets
* Trains predictive models for BTC prediction markets (5m, 15m)
* Performs real-time inference
* Executes paper trading (30 days validation)
* Executes live trading
* Includes monitoring and risk management
* Runs in production using Dockerized services

---

## Current Status (2026-05-18)

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Environment Setup | Done |
| 1 | Repository Foundation | Done |
| 2 | WebSocket Collector | Done (polling-based, not WebSocket) |
| 3 | Storage Layer | Done |
| 4 | Candle Aggregation | Done |
| 5 | Feature Engineering | Done |
| 6 | Inference Service (wire to Redis) | In Progress |
| 7 | Dataset Builder | Pending |
| 8 | ML Training Pipeline | Baseline 5m + 15m live |
| 9 | Backtesting Engine | Baseline runnable |
| 10 | Paper Trading (30 days) | Pending |
| 11 | Execution Engine | Pending |
| 12 | Risk Management | Pending |
| 13 | Monitoring Stack | Done |
| 14 | Production Deployment | Partial (CI/CD + VPS deploy exists) |

**Data collection started:** 2026-05-18. First model trainable after ~2026-06-17 (30 days of features + labels).

**Immediate next task:** Grow the live 5m and 15m datasets so retraining can move from minimal baseline models to larger walk-forward validated models.

---

# System Architecture (Actual)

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

---

# Final Tech Stack

| Layer               | Technology           |
| ------------------- | -------------------- |
| Collector           | Go                   |
| Feature Engineering | Python               |
| ML Training         | Python + XGBoost     |
| Streaming           | Redis                |
| Storage             | ClickHouse           |
| API                 | FastAPI              |
| Monitoring          | Prometheus + Grafana |
| Deployment          | Docker Compose       |
| Experiment Tracking | MLflow               |

---

# Repository Structure (Actual)

```
polymarket-trading/
│
├── collector-go/              # Data collection service (Go)
│   ├── cmd/collector/main.go
│   ├── internal/api/          # Gamma, CLOB, Data API clients
│   ├── internal/collector/    # Discovery, polling, resolution
│   ├── internal/publisher/    # Redis stream publisher
│   ├── internal/storage/      # ClickHouse consumer
│   └── internal/config/
│
├── candle-engine/             # Candle aggregation service (Python)
│   ├── src/aggregator/        # Main loop, consumer groups
│   ├── src/generator/         # OHLCV + midprice
│   ├── src/tracker/           # Market state tracking
│   ├── src/writer/            # ClickHouse batched inserts
│   └── scripts/trade_fetcher.py
│
├── feature-computer/          # Streaming feature engineering (Python)
│   ├── src/computer/          # Main orchestrator + feature functions
│   ├── src/registry/          # Feature registry (YAML)
│   ├── src/publisher/         # Redis Hash cache
│   ├── src/storage/           # ClickHouse EAV writer
│   ├── src/btc/               # BTC feed (CoinGecko) + labeler
│   ├── src/checkpoint/        # State checkpointing
│   └── feature_registry.yaml  # 27 feature definitions
│
├── feature-engine/            # Polymarket-specific features (Python lib)
├── dataset-builder/           # ML dataset creation (Python)
├── ml-training/               # Model training pipeline (Python)
├── inference-service/         # Real-time prediction API (FastAPI)
├── execution-engine/          # Live trading execution (empty)
├── backtesting/               # Historical simulation (Python)
├── paper-trading/             # Paper trading engine (Python)
├── monitoring/                # Prometheus & Grafana configs
├── infra/                     # ClickHouse & Redis configs
├── scripts/                   # Utility scripts
├── docker-compose.yml         # Local dev (builds from source)
├── docker-compose-fetch.yml   # VPS deploy (GHCR images)
└── CLAUDE.md
```

---

# Phase 5 Deliverables (Completed)

- Feature Computer — streaming feature engineering with 27 features (4 groups: odds, microstructure, btc, cross_market)
- O(1) running statistics (EMA, Welford) for incremental computation
- BTC price feed via CoinGecko (Binance geo-blocked in Indonesia), Coinbase fallback
- Label generator using BTC prices + market_resolutions for binary UP/DOWN targets
- Redis Hash cache for low-latency inference (1 Redis call per prediction)
- ClickHouse EAV storage (features_eav, btc_prices, labels)
- State checkpointing for crash recovery (<30s data loss)
- Prometheus metrics on port 9105
- 36 unit tests + comprehensive E2E validation pipeline (79 checks)

## ClickHouse Tables (Phase 1-5)

| Table | Purpose | Status |
|-------|---------|--------|
| polymarket_trades | Raw trade data | Flowing |
| polymarket_orderbook | Raw orderbook snapshots | Flowing |
| polymarket_candles | OHLCV candles (5m/15m) | Flowing |
| features_eav | 27 features in EAV format | Flowing (34/97 markets — real-time only) |
| btc_prices | BTC/USD price per minute | Flowing (CoinGecko, started 2026-05-18) |
| labels | Binary UP/DOWN labels per resolved market | Flowing (3 labels, accumulating) |
| market_resolutions | Settled market results | Flowing |

---

# PHASE 6 — Inference Service (Wire to Redis)

## Goal

Connect the inference service to the Redis feature cache so predictions go live.

## Current State

- FastAPI endpoints wired (`/predict`, `/models`, `/health`)
- Model loading works for `5m` and `15m`
- `_get_latest_features()` reads Redis feature cache live

## Remaining Work

- Keep cache/model contracts aligned across `5m` and `15m`
- Continue collecting larger 15m training history
- End-to-end validation remains required after each retrain

---

# PHASE 7 — Dataset Builder

## Goal

Create ML-ready datasets with proper labeling.

---

## Step 7.1 — Binary Outcome Labeling

### Label Logic

```python
# For BTC prediction markets
# Label = 1 if UP outcome wins, 0 if DOWN wins
label = 1 if btc_price_at_resolution > btc_price_at_start else 0

# Derived from Polymarket resolution (Chainlink oracle)
# Or from actual BTC price movement
```

---

## Step 7.2 — Feature-Label Alignment

### Critical Requirements

* Features must be computed BEFORE market resolution
* No future information leakage
* Time-series ordering preserved

### Dataset Schema

```
timestamp           # When features were computed
market_id           # Market identifier
timeframe           # 5m, 15m
time_to_resolution  # Seconds until resolution

# Polymarket features
odds_momentum
odds_volatility
spread
imbalance
volume_momentum

# Time features
hour_of_day
day_of_week
time_normalized

# Label
label               # 1=UP, 0=DOWN
```

---

## Step 7.3 — Time-Series Split

### Method

* Walk-forward validation
* No random split
* No leakage

### Split Strategy

```python
# For 5m markets (288 markets per day)
train_size = 7 * 288   # 7 days
val_size = 1 * 288     # 1 day
test_size = 1 * 288    # 1 day

# Walk forward by 1 day each step
```

---

## Step 7.4 — Export Datasets

### Formats

* parquet (primary)
* feather (for fast loading)

### Acceptance Criteria

* No future leakage
* Correct labels
* Balanced dataset validation
* Minimum 30 days of data before training
* Raw-history fallback available when `features_eav` does not yet overlap resolved 15m labels

---

# PHASE 8 — ML Training Pipeline

## Goal

Train predictive ML models for BTC prediction markets.

Current state:

* `btc_5m_v1.joblib` trained and loaded by inference service
* `btc_15m_v1.joblib` trained and loaded by inference service
* `15m` training currently relies on raw-history backfill until more overlapping `features_eav` history accumulates
* `ml-training` now exposes runnable baseline commands: `status`, `validate`, `train`, and `train-all`

---

## Step 8.1 — Baseline Model

### Use

* XGBoost

### Why

* Fast inference (< 10ms)
* Strong tabular performance
* Stable training
* Handles imbalanced classes well

---

## Step 8.2 — Hyperparameter Optimization

### Parameters to Tune

```python
params = {
    'max_depth': [3, 4, 5, 6, 7, 8],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5, 7],
    'scale_pos_weight': [1, 2, 3]  # For class imbalance
}
```

### Optimization Method

* Optuna or GridSearchCV
* Walk-forward validation
* Maximize AUC-ROC

---

## Step 8.3 — Evaluation Metrics

### Primary Metrics

* AUC-ROC: Discrimination ability
* Log Loss: Probability calibration
* Brier Score: Probability accuracy

### Trading Metrics

* Simulated PnL after fees
* Win rate
* Profit factor
* Sharpe ratio

---

## Step 8.4 — Model Export

### Formats

```
models/
 ├── btc_5m_v1.joblib
 ├── btc_5m_v1.json
 ├── btc_15m_v1.joblib
 └── btc_15m_v1.json
```

---

## Step 8.5 — MLflow Integration

### Track

* Parameters
* Metrics
* Artifacts (models)
* Feature importance

### Acceptance Criteria

* Stable validation metrics
* No severe overfitting
* Profitable after simulated fees
* Model registered in MLflow
* Baseline training workflow can run against current live datasets, even while data history is still small

---

# PHASE 9 — Backtesting Engine

## Goal

Simulate realistic trading on historical data.

---

## Step 9.1 — Simulate Spread Cost

Formula:

```
cost = spread / 2  # Half spread for each side
```

---

## Step 9.2 — Simulate Slippage

### Based On

* Orderbook depth
* Trade size
* Market liquidity

### Slippage Model

```python
# Simple linear slippage model
slippage = base_slippage + (trade_size / liquidity) * slippage_factor
```

---

## Step 9.3 — Simulate Fees

### Polymarket Fee Structure

```
maker_fee: 0% (limit orders)
taker_fee: ~1-2% (market orders)
```

---

## Step 9.4 — Position Sizing

### Strategy

* Fixed fractional: 1-2% per trade
* Maximum exposure per market: 5%
* Maximum total exposure: 20%

---

## Step 9.5 — Metrics Generation

### Metrics

* Total PnL
* Win rate
* Profit factor (gross_profit / gross_loss)
* Max drawdown
* Sharpe ratio
* Average trade duration
* Number of trades

### Acceptance Criteria

* Reproducible results
* Realistic fills
* Stable backtest engine
* Minimum 100 trades for statistical significance

Current state:

* `backtesting/main.py status` reports dataset/model readiness for `5m` and `15m`
* `backtesting/main.py backtest` and `backtest-all` run end-to-end against current model artifacts
* Backtest outputs are written as metrics JSON, trades CSV, and equity CSV
* Current live baseline shows `5m` produces trades while `15m` is still too weak to trigger entries at the default confidence threshold

## Phase 9 Implementation Checklist

### Backtesting Data Contract

* [ ] Add a loader that reads model-ready datasets from `dataset-builder/data/datasets/<timeframe>/training/`
* [ ] Add a loader for audit/full datasets so backtests can use `timestamp`, `market_end`, `btc_price_close`, and execution context
* [ ] Define one canonical prediction frame schema: `timestamp`, `market_id`, `outcome`, `timeframe`, `probability_up`, `confidence`, `suggested_action`
* [ ] Ensure prediction timestamps are strictly before execution timestamps used for fills

### Signal Rules

* [ ] Move signal thresholds out of hardcoded values into a config object
* [ ] Support explicit actions: `BUY_YES`, `BUY_NO`, `NO_TRADE`
* [ ] Define exit rules clearly:
* [ ] hold to market resolution
* [ ] close on opposite signal
* [ ] close on confidence decay
* [ ] close on time stop before resolution
* [ ] Encode the chosen exit rule in the backtest report metadata

### Execution Simulation

* [ ] Wire `backtesting/src/engine.py` to `backtesting/src/simulator.py` instead of using midpoint directly
* [ ] Simulate entry fills from best bid/ask plus slippage and fees
* [ ] Simulate exit fills with the same execution model
* [ ] Add prediction-market resolution payoff logic explicitly:
* [ ] `BUY_YES` wins `1 - entry_price` if outcome resolves UP
* [ ] `BUY_NO` wins `1 - entry_price` if outcome resolves DOWN
* [ ] Loss is capped at `entry_price`
* [ ] Distinguish mark-to-market PnL from final resolution PnL in results

### Position and Risk Rules

* [ ] Enforce `position_size`, `max_position_per_market`, `max_total_exposure`, and `max_positions_open`
* [ ] Reject duplicate entries on the same `(market_id, outcome)` unless pyramiding is explicitly allowed
* [ ] Add optional cooldown after consecutive losses
* [ ] Add optional daily stop and max drawdown stop in backtest mode

### Reporting

* [ ] Export trades to CSV/Parquet after each backtest run
* [ ] Export equity curve to CSV/Parquet
* [ ] Report metrics by timeframe (`5m` vs `15m`)
* [ ] Report metrics by side (`BUY_YES` vs `BUY_NO`)
* [ ] Report average holding time and resolution-hold share
* [ ] Record run metadata: model file, dataset file, thresholds, fees, slippage params

### Validation

* [ ] Add unit tests for fill simulation and resolution payoff
* [ ] Add regression tests for no-leakage execution timing
* [ ] Add one smoke command that runs backtest on current `5m` and `15m` model outputs end-to-end

---

# PHASE 10 — Paper Trading Engine

## Goal

Run live simulation for 30 days before real money.

---

## Step 10.1 — Signal Engine

### Logic

```python
def generate_signal(probability_up, confidence, threshold=0.6):
    if confidence < 0.5:
        return "NO_TRADE"  # Low confidence, skip
    
    if probability_up > threshold:
        return "BUY_YES"
    elif probability_up < (1 - threshold):
        return "BUY_NO"
    else:
        return "NO_TRADE"
```

---

## Step 10.2 — Position Tracking

### Track

* Entry price (YES/NO share price)
* Current value
* Unrealized PnL
* Realized PnL
* Trade duration
* Time to resolution

### Position State Machine

```
OPEN → MONITORING → CLOSING → CLOSED
         ↓              ↓
      RESOLVING    FORCE_CLOSE
         ↓
      RESOLVED
```

---

## Step 10.3 — Metrics Dashboard

### Display

* Live PnL (realized + unrealized)
* Open positions
* Win rate (rolling 7-day)
* Prediction accuracy
* Average confidence per trade
* Trade frequency

---

## Step 10.4 — Paper Trading Validation

### Minimum Requirements (30 days)

```
win_rate > 55%
profit_factor > 1.5
max_drawdown < 15%
total_trades > 100
sharpe_ratio > 1.0
```

### Acceptance Criteria

* Stable 30-day paper trading
* Correct PnL tracking
* Accurate trade simulation
* Meets minimum requirements above

## Phase 10 Implementation Checklist

### Live Inputs

* [ ] Consume `market:predictions` Redis stream as the primary signal source
* [ ] Deduplicate predictions by `(market_id, outcome, timeframe, timestamp)`
* [ ] Read live execution prices from Redis feature cache or orderbook stream snapshots
* [ ] Resolve market winners from `market_resolutions` for final settlement

### Signal Orchestration

* [ ] Convert inference output into explicit paper-trade intents
* [ ] Ignore `NO_TRADE` signals
* [ ] Reject signals when Redis/model/feature cache health is degraded
* [ ] Enforce one active paper position per `(market_id, outcome)` unless explicitly configured otherwise

### Position Lifecycle

* [ ] Open paper positions with the same thresholds used in backtesting
* [ ] Track states: `OPEN`, `MONITORING`, `CLOSING`, `CLOSED`, `RESOLVED`
* [ ] Add explicit close triggers:
* [ ] resolved market
* [ ] opposite signal
* [ ] max hold time
* [ ] risk stop
* [ ] Preserve entry price, current mark, realized PnL, unrealized PnL, and time to resolution

### Persistence and Recovery

* [ ] Persist open positions outside process memory
* [ ] Persist closed trade history outside process memory
* [ ] On restart, restore open positions and continue monitoring them
* [ ] Record every state transition for audit/debugging

### Dashboard and Monitoring

* [ ] Extend dashboard endpoints to show live capital, exposure, and per-timeframe stats
* [ ] Add endpoints for open positions, closed positions, and recent signal decisions
* [ ] Expose Prometheus metrics for paper trades opened, closed, skipped, and resolved
* [ ] Add alert conditions for stale predictions, stale prices, and unhealthy model/cache services

### Validation and Exit Criteria

* [ ] Add a paper-trading replay mode that consumes stored prediction events for deterministic tests
* [ ] Verify PnL parity between paper engine and backtest logic on the same synthetic sequence
* [ ] Run the full 30-day validation window before considering live execution
* [ ] Track the required exit metrics continuously:
* [ ] win rate > 55%
* [ ] profit factor > 1.5
* [ ] max drawdown < 15%
* [ ] sharpe ratio > 1.0
* [ ] total trades > 100

---

# PHASE 11 — Execution Engine

## Goal

Execute live trades on Polymarket.

---

## Step 11.1 — Authentication

### Implement

* EIP-712 signing
* API key auth
* Nonce handling
* Wallet management

### Security

* Private keys stored in environment variables
* Never log credentials
* Rotate keys periodically

---

## Step 11.2 — Order Placement

### Support

* Limit orders (YES/NO shares)
* Cancel orders
* Order status tracking

### Order Flow

```
1. Receive signal from inference service
2. Check risk limits
3. Calculate position size
4. Sign order (EIP-712)
5. Place order via CLOB API
6. Monitor fill status
7. Update position tracking
```

---

## Step 11.3 — Retry Logic

### Handle

* Timeout (retry after 5s)
* Disconnect (reconnect and retry)
* Nonce mismatch (resync and retry)
* Partial fills (track remaining)

### Acceptance Criteria

* Stable order execution
* No duplicate orders
* Correct retry behavior
* Order status accurate

---

# PHASE 12 — Risk Management

## Goal

Prevent catastrophic losses.

---

## Step 12.1 — Position Limits

### Config

```yaml
risk:
  max_position_per_market: 0.05    # 5% of capital per market
  max_total_exposure: 0.20         # 20% total exposure
  max_positions_open: 5            # Maximum open positions
```

---

## Step 12.2 — Daily Loss Limit

### Config

```yaml
risk:
  max_daily_loss: 0.03             # 3% daily loss limit
  max_weekly_loss: 0.08            # 8% weekly loss limit
  max_drawdown: 0.15               # 15% max drawdown
```

---

## Step 12.3 — Circuit Breaker

### Stop Trading If

* API latency > 500ms
* WebSocket disconnected > 5 minutes
* Daily loss limit reached
* Max drawdown exceeded
* Model confidence abnormally low (< 40%)

### Recovery

* Manual reset required after circuit breaker
* Review logs before resuming
* Reduce position size after recovery

---

## Acceptance Criteria

* Automatic risk shutdown
* Stable emergency stop
* No trading during system issues

---

# PHASE 13 — Monitoring Stack (Done)

## Goal

Production observability.

---

## Step 13.1 — Prometheus Metrics

### System Metrics

* `collector_api_latency_ms` - API response time
* `collector_messages_total` - Messages collected
* `collector_errors_total` - Collection errors
* `redis_stream_length` - Stream queue depth
* `clickhouse_insert_latency_ms` - DB insert time

### ML Metrics

* `inference_latency_ms` - Prediction time
* `prediction_confidence` - Model confidence
* `prediction_distribution` - UP/DOWN predictions

### Trading Metrics

* `position_pnl` - Current PnL
* `daily_pnl` - Daily PnL
* `trade_count_total` - Total trades
* `win_rate` - Rolling win rate

---

## Step 13.2 — Grafana Dashboards

### Dashboard 1: System Health

* CPU, memory, disk usage
* Service status
* Error rates

### Dashboard 2: Data Pipeline

* Message rate
* Stream queue depth
* Insert latency

### Dashboard 3: Trading Performance

* Live PnL chart
* Win rate trend
* Position distribution

### Dashboard 4: ML Model

* Prediction distribution
* Confidence histogram
* Feature importance

---

## Step 13.3 — Alerting

### Alerts

* Service down (immediate)
* High latency (> 500ms)
* Large drawdown (> 10%)
* Low model confidence (< 40%)
* Stream queue full

### Acceptance Criteria

* Real-time monitoring
* Alerting enabled
* Historical metrics available

---

# PHASE 14 — Production Deployment

## Goal

Deploy stable production system.

---

## Step 14.1 — Dockerize All Services

### Services

```yaml
docker-compose.prod.yml:
  - redis
  - clickhouse
  - collector-go
  - feature-engine
  - inference-service
  - execution-engine
  - paper-trading
  - grafana
  - prometheus
```

### Requirements

* Health checks for all services
* Restart policies (unless-stopped)
* Environment configs via .env
* Resource limits (CPU, memory)

---

## Step 14.2 — VPS Deployment

### Suggested Specs

* 4-8 vCPU
* 8-16 GB RAM
* NVMe SSD
* Ubuntu 22.04 LTS

### Setup Script

```bash
#!/bin/bash
# scripts/deploy.sh
docker compose -f docker-compose.prod.yml up -d
docker compose ps
echo "Deployment complete"
```

---

## Step 14.3 — CI/CD Pipeline

### GitHub Actions

```yaml
# .github/workflows/deploy.yml
name: Deploy
on:
  push:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run tests
        run: make test
  deploy:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Deploy to VPS
        run: |
          ssh ${{ secrets.VPS_HOST }} 'cd /app && git pull && docker compose -f docker-compose.prod.yml up -d'
```

### Acceptance Criteria

* One-command deployment
* Automated build pipeline
* Rollback capability
* Zero-downtime deployment

---

# PHASE 15 — Advanced Optimization

## Goal

Improve profitability and scalability.

---

## Future ML Improvements

* LSTM for sequence modeling
* Transformer for attention-based patterns
* Ensemble methods (combine multiple models)
* Online learning (update model with new data)
* Feature importance tracking
* Model explainability (SHAP values)

---

## Future Infra Improvements

* Kafka for higher throughput
* Kubernetes for scaling
* Distributed inference
* GPU inference for deep learning models

---

## Future Trading Improvements

* Multi-market correlation
* Dynamic position sizing (Kelly criterion)
* Market making strategy
* Arbitrage detection (cross-market)

---

# Priority Order

Actual priority in trading systems:

1. Stable collector
2. High-quality data
3. Realistic backtesting
4. Risk management
5. Execution quality
6. Advanced ML models

Model complexity is usually less important than:

* execution quality
* slippage control
* liquidity filtering
* realistic risk management

---

# Final Deliverables

| Phase | Deliverable           | Status |
| ----- | --------------------- | ------ |
| 0     | Infrastructure setup  | Done |
| 1     | Repository foundation | Done |
| 2     | Real-time collector   | Done |
| 3     | Historical storage    | Done |
| 4     | Candle engine         | Done |
| 5     | Feature engine        | Done |
| 6     | Inference (wire Redis)| In Progress |
| 7     | ML dataset            | Pending |
| 8     | Trained model         | Pending |
| 9     | Backtesting engine    | Pending |
| 10    | Paper trading (30d)   | Pending |
| 11    | Live execution        | Pending |
| 12    | Risk management       | Pending |
| 13    | Monitoring stack      | Done |
| 14    | Production deployment | Partial |
| 15    | Advanced optimization | Ongoing |

---

# Recommended Initial Development Order

Start with:

1. WebSocket collector (Phase 2)
2. Redis streams (Phase 2)
3. ClickHouse storage (Phase 3)
4. Candle aggregation (Phase 4)
5. Feature engineering (Phase 5)
6. Dataset generation (Phase 7)
7. Baseline XGBoost model (Phase 8)
8. Backtesting (Phase 9)
9. Paper trading - 30 days (Phase 10)
10. Live execution (Phase 11)

Without historical data:

* no ML
* no backtesting
* no validation
* no realistic trading system

**First milestone: Collect 30+ days of data before training ML models**

---

# Key Differences: Prediction Market vs Spot Trading

| Aspect | Prediction Market | Spot Trading |
|--------|-------------------|--------------|
| Asset | YES/NO shares | BTC directly |
| Outcome | Binary (0 or 1) | Continuous price |
| Resolution | Fixed time (5m/15m) | Anytime |
| Oracle | Chainlink | Exchange price |
| Profit | Share price appreciation | Price movement |
| Risk | Total loss if wrong | Partial loss possible |

---

# API Rate Limits (To Verify)

| API | Rate Limit | Notes |
|-----|------------|-------|
| Gamma API | TBD | Check documentation |
| Data API | TBD | Check documentation |
| CLOB API | TBD | Stricter for trading |

**Action required: Verify actual rate limits and adjust polling strategy accordingly**

---

# Success Criteria

## Phase 10 Exit Criteria (Paper Trading)

* [ ] 30 days of continuous paper trading
* [ ] Win rate > 55%
* [ ] Profit factor > 1.5
* [ ] Max drawdown < 15%
* [ ] Sharpe ratio > 1.0
* [ ] Total trades > 100
* [ ] No system crashes
* [ ] Monitoring operational

## Phase 14 Exit Criteria (Production)

* [ ] All services containerized
* [ ] CI/CD pipeline operational
* [ ] Monitoring and alerting active
* [ ] Risk management tested
* [ ] Rollback procedure documented
* [ ] Runbook created
