# Polymarket ML Trading System — Detailed Implementation Plan

## Objective

Build an autonomous machine learning trading system for Polymarket that:

* Collects real-time market data from Polymarket APIs
* Stores historical orderbook and trades
* Builds ML-ready datasets
* Trains predictive models for BTC prediction markets (5m, 15m, 1h)
* Performs real-time inference
* Executes paper trading (30 days validation)
* Executes live trading
* Includes monitoring and risk management
* Runs in production using Dockerized services

---

# System Architecture

```text
                ┌─────────────────────────────────────┐
                │        Polymarket APIs              │
                │  Gamma API   Data API   CLOB API    │
                └──────────────────┬──────────────────┘
                                   │
                        ┌──────────▼──────────┐
                        │  Collector Service  │
                        │        Go           │
                        └──────────┬──────────┘
                                   │
                          ┌────────▼─────────┐
                          │   Redis Streams  │
                          └────────┬─────────┘
                                   │
                   ┌───────────────┴────────────────┐
                   │                                │
          ┌────────▼────────┐              ┌────────▼────────┐
          │ Feature Engine  │              │ Execution Engine│
          │     Python      │              │       Go        │
          └────────┬────────┘              └────────┬────────┘
                   │                                │
          ┌────────▼────────┐                       │
          │  ML Inference   │                       │
          │    XGBoost      │                       │
          └────────┬────────┘                       │
                   │                                │
          ┌────────▼────────┐                       │
          │ Signal Engine   │───────────────────────┘
          └─────────────────┘
```

---

# Polymarket API Reference

## API Endpoints

| API | Base URL | Purpose |
|-----|----------|---------|
| Gamma API | `https://gamma-api.polymarket.com` | Market discovery, events, tags, series, comments, search |
| Data API | `https://data-api.polymarket.com` | User positions, trades, activity, holder data, open interest, leaderboards |
| CLOB API | `https://clob.polymarket.com` | Orderbook data, pricing, midpoints, spreads, price history, order placement |

## Key Endpoints for BTC Prediction Markets

### Gamma API (Market Discovery)
```
GET /markets                    # List all markets
GET /markets/{id}              # Get specific market
GET /events                    # List events
GET /events/{id}               # Get specific event
GET /markets?tag=btc           # Filter BTC markets
```

### Data API (Trade & Position Data)
```
GET /trades                    # Get trades history
GET /activity                  # Get market activity
GET /open-interest/{market}    # Get open interest
GET /positions/{user}          # Get user positions
```

### CLOB API (Orderbook & Trading)
```
GET /book?token_id={id}        # Get orderbook
GET /midpoint?token_id={id}    # Get midpoint price
GET /spread?token_id={id}      # Get spread
GET /price-history?token_id={id} # Get price history
POST /order                    # Place order (auth required)
DELETE /order/{id}             # Cancel order (auth required)
```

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

# Repository Structure

```text
polymarket-trading/
│
├── collector-go/
│   ├── cmd/
│   │   └── collector/
│   │       └── main.go
│   ├── internal/
│   │   ├── api/
│   │   │   ├── gamma.go       # Gamma API client
│   │   │   ├── data.go        # Data API client
│   │   │   └── clob.go        # CLOB API client
│   │   ├── parser/
│   │   │   ├── market.go      # Market data parser
│   │   │   ├── orderbook.go   # Orderbook parser
│   │   │   └── trade.go       # Trade parser
│   │   ├── publisher/
│   │   │   └── redis.go       # Redis stream publisher
│   │   └── config/
│   │       └── config.go
│   ├── go.mod
│   └── go.sum
│
├── feature-engine/
│   ├── src/
│   │   ├── features/
│   │   │   ├── polymarket.py  # Polymarket-specific features
│   │   │   ├── momentum.py    # Momentum features
│   │   │   ├── volatility.py  # Volatility features
│   │   │   └── spread.py      # Spread features
│   │   ├── preprocessing/
│   │   │   └── cleaner.py
│   │   └── utils/
│   │       └── helpers.py
│   ├── pyproject.toml
│   └── tests/
│
├── dataset-builder/
│   ├── src/
│   │   ├── labeler.py         # Binary outcome labeling
│   │   ├── splitter.py        # Time-series split
│   │   └── exporter.py        # Parquet export
│   └── notebooks/
│
├── ml-training/
│   ├── src/
│   │   ├── trainer.py         # XGBoost training
│   │   ├── validator.py       # Walk-forward validation
│   │   └── optimizer.py       # Hyperparameter tuning
│   ├── mlflow/
│   └── models/
│
├── inference-service/
│   ├── src/
│   │   ├── api.py             # FastAPI endpoints
│   │   ├── model.py           # Model loading
│   │   └── predictor.py       # Prediction logic
│   └── Dockerfile
│
├── execution-engine/
│   ├── cmd/
│   │   └── executor/
│   │       └── main.go
│   ├── internal/
│   │   ├── auth/
│   │   │   └── eip712.go      # EIP-712 signing
│   │   ├── order/
│   │   │   └── manager.go     # Order management
│   │   └── risk/
│   │       └── controller.go  # Risk management
│   └── go.mod
│
├── backtesting/
│   ├── src/
│   │   ├── engine.py          # Backtest engine
│   │   ├── simulator.py       # Trade simulator
│   │   └── metrics.py         # Performance metrics
│   └── notebooks/
│
├── paper-trading/
│   ├── src/
│   │   ├── engine.py          # Paper trading engine
│   │   ├── tracker.py         # Position tracker
│   │   └── dashboard.py       # Live dashboard
│   └── Dockerfile
│
├── monitoring/
│   ├── prometheus/
│   │   └── prometheus.yml
│   └── grafana/
│       └── dashboards/
│
├── infra/
│   ├── clickhouse/
│   │   └── init.sql
│   └── redis/
│       └── redis.conf
│
├── scripts/
│   ├── setup.sh
│   ├── deploy.sh
│   └── backtest.sh
│
├── dashboards/
│
├── docker-compose.yml
├── .env.example
├── config.yaml
└── README.md
```

---

# PHASE 0 — Environment Setup

## Goal

Prepare clean production-ready infrastructure.

---

## Step 0.1 — Create Repository

### Tasks

* Create mono repository
* Initialize Git
* Setup branch strategy (main, develop, feature/*)
* Add README
* Add `.gitignore` (Python, Go, Docker, .env)

### Deliverables

* Clean repository structure
* Initial commit

---

## Step 0.2 — Setup Docker Compose

### Services

```yaml
# docker-compose.yml
version: '3.8'

services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

  clickhouse:
    image: clickhouse/clickhouse-server:latest
    ports:
      - "8123:8123"
      - "9000:9000"
    volumes:
      - clickhouse_data:/var/lib/clickhouse
      - ./infra/clickhouse/init.sql:/docker-entrypoint-initdb.d/init.sql

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    volumes:
      - grafana_data:/var/lib/grafana

  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml

volumes:
  redis_data:
  clickhouse_data:
  grafana_data:
```

### Acceptance Criteria

* `docker compose up` works
* All containers healthy
* Services accessible locally

---

## Step 0.3 — Setup Shared Configuration

### Files

```yaml
# config.yaml
polymarket:
  gamma_api_url: "https://gamma-api.polymarket.com"
  data_api_url: "https://data-api.polymarket.com"
  clob_api_url: "https://clob.polymarket.com"
  
  markets:
    btc_5m:
      tag: "btc"
      timeframe: "5m"
    btc_15m:
      tag: "btc"
      timeframe: "15m"
    btc_1h:
      tag: "btc"
      timeframe: "1h"

redis:
  url: "redis://localhost:6379"
  streams:
    trades: "market:trades"
    orderbook: "market:orderbook"
    features: "market:features"

clickhouse:
  url: "http://localhost:8123"
  database: "polymarket"

ml:
  model_path: "./models"
  confidence_threshold: 0.6

risk:
  max_position_size: 0.05  # 5% per market
  max_daily_loss: 0.03     # 3% daily
  max_drawdown: 0.15       # 15% max drawdown
```

### Environment Variables

```bash
# .env.example
POLYMARKET_API_KEY=your_api_key
POLYMARKET_SECRET=your_secret
POLYMARKET_PASSPHRASE=your_passphrase

CLICKHOUSE_URL=http://localhost:8123
REDIS_URL=redis://localhost:6379

MLFLOW_TRACKING_URI=http://localhost:5000
```

---

# PHASE 1 — Repository Foundation

## Goal

Create standardized development environment.

---

## Step 1.1 — Setup Go Collector

### Stack

* Go 1.21+
* gorilla/websocket
* zap logger
* redis/go-redis

### Requirements

* Graceful shutdown
* Structured logging
* Retry mechanism
* Rate limiting (respect API limits)

---

## Step 1.2 — Setup Python Services

### Stack

* Python 3.12
* Poetry
* FastAPI
* pandas
* polars
* xgboost
* scikit-learn
* mlflow

### Deliverables

* Virtual environment
* Dependency management
* Standard service template

---

## Step 1.3 — Logging Standard

### Every service must log:

* timestamp (ISO 8601)
* service name
* latency (ms)
* log level
* error details
* request_id (for tracing)

---

# PHASE 2 — WebSocket Collector

## Goal

Collect real-time market data from Polymarket APIs.

---

## Step 2.1 — Implement Polymarket API Clients

### Gamma API Client

```go
// internal/api/gamma.go
type GammaClient struct {
    baseURL string
    client  *http.Client
}

// GetBTCMarkets returns all BTC prediction markets
func (c *GammaClient) GetBTCMarkets() ([]Market, error)

// GetMarketDetails returns details for a specific market
func (c *GammaClient) GetMarketDetails(marketID string) (*Market, error)
```

### CLOB API Client

```go
// internal/api/clob.go
type CLOBClient struct {
    baseURL string
    client  *http.Client
}

// GetOrderbook returns orderbook for a token
func (c *CLOBClient) GetOrderbook(tokenID string) (*Orderbook, error)

// GetMidpoint returns midpoint price
func (c *CLOBClient) GetMidpoint(tokenID string) (float64, error)

// GetSpread returns current spread
func (c *CLOBClient) GetSpread(tokenID string) (float64, error)

// GetPriceHistory returns historical prices
func (c *CLOBClient) GetPriceHistory(tokenID string, interval string) ([]PricePoint, error)
```

### Data API Client

```go
// internal/api/data.go
type DataClient struct {
    baseURL string
    client  *http.Client
}

// GetTrades returns trades for a market
func (c *DataClient) GetTrades(marketID string) ([]Trade, error)

// GetOpenInterest returns open interest
func (c *DataClient) GetOpenInterest(marketID string) (float64, error)
```

---

## Step 2.2 — Subscription Manager

### Responsibilities

* Discover BTC markets via Gamma API
* Subscribe to 5m, 15m, 1h markets
* Poll for orderbook updates (CLOB API)
* Poll for trade updates (Data API)
* Dynamic market rotation (new markets as they appear)

### Market Selection Rules

* Minimum liquidity: $10,000+
* Minimum volume: 100+ trades/day
* Acceptable spread: < 5%

### Polling Strategy

```go
// Polling intervals based on timeframe
const (
    Poll5m  = 10 * time.Second  // Every 10s for 5m markets
    Poll15m = 30 * time.Second  // Every 30s for 15m markets
    Poll1h  = 60 * time.Second  // Every 60s for 1h markets
)
```

---

## Step 2.3 — Trade Parser

### Parse Fields

```json
{
  "market_id": "btc_5m_up",
  "outcome": "UP",
  "price": 0.52,
  "size": 100,
  "side": "BUY",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

---

## Step 2.4 — Orderbook Parser

### Parse Fields

```json
{
  "market_id": "btc_5m_up",
  "outcome": "UP",
  "best_bid": 0.51,
  "best_ask": 0.52,
  "bid_size": 1200,
  "ask_size": 800,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

---

## Step 2.5 — Redis Publisher

### Redis Streams

```text
market:trades          # Trade events
market:orderbook       # Orderbook snapshots
market:market_state    # Market metadata updates
```

### Message Format

```json
{
  "stream": "market:trades",
  "data": {
    "market_id": "btc_5m_up",
    "outcome": "UP",
    "price": 0.52,
    "size": 100,
    "side": "BUY",
    "timestamp": "2024-01-15T10:30:00Z"
  }
}
```

### Acceptance Criteria

* Real-time stream publishing
* No duplicate messages
* Queue stable under load
* API rate limits respected

---

# PHASE 3 — Storage Layer

## Goal

Persist historical market data.

---

## Step 3.1 — ClickHouse Schema

### polymarket_trades table

```sql
CREATE TABLE polymarket_trades (
    timestamp DateTime64(3),
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    price Float64,
    size Float64,
    side Enum8('BUY' = 1, 'SELL' = 0),
    trade_id String
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (timestamp, market_id, outcome)
TTL timestamp + INTERVAL 90 DAY;
```

### polymarket_orderbook table

```sql
CREATE TABLE polymarket_orderbook (
    timestamp DateTime64(3),
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    best_bid Float64,
    best_ask Float64,
    bid_size Float64,
    ask_size Float64,
    midpoint Float64,
    spread Float64
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (timestamp, market_id, outcome)
TTL timestamp + INTERVAL 90 DAY;
```

### polymarket_candles table

```sql
CREATE TABLE polymarket_candles (
    timestamp DateTime64(3),
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    timeframe Enum8('5m' = 1, '15m' = 2, '1h' = 3),
    open_odds Float64,
    high_odds Float64,
    low_odds Float64,
    close_odds Float64,
    volume_shares Float64,
    midpoint Float64
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (timestamp, market_id, outcome, timeframe);
```

---

## Step 3.2 — Redis Consumers

### Responsibilities

* Consume Redis streams
* Batch inserts (1000 rows or 1 second)
* Retry failed inserts (exponential backoff)
* Deduplicate data (by trade_id)

---

## Step 3.3 — Parquet Archiver

### Output Structure

```text
data/
 ├── trades/
 │   ├── 2024-01/
 │   └── 2024-02/
 ├── orderbook/
 │   ├── 2024-01/
 │   └── 2024-02/
 └── candles/
     ├── 2024-01/
     └── 2024-02/
```

### Acceptance Criteria

* Historical data queryable
* Automatic file rotation (monthly)
* Compression enabled (snappy)

---

# PHASE 4 — Candle Aggregation

## Goal

Generate ML-ready candles from Polymarket data.

---

## Step 4.1 — Aggregation Service

### Timeframes

* 5 minutes (matches BTC 5m market)
* 15 minutes (matches BTC 15m market)
* 1 hour (matches BTC 1h market)

---

## Step 4.2 — Generate OHLCV (Odds-based)

### Fields

```text
open_odds    # Opening probability (YES share price)
high_odds    # Highest probability in period
low_odds     # Lowest probability in period
close_odds   # Closing probability
volume_shares # Total shares traded
```

---

## Step 4.3 — Compute Midprice

Formula:

```text
midpoint = (best_bid + best_ask) / 2
spread = best_ask - best_bid
```

---

## Step 4.4 — Market State Tracking

### Track per market

* time_to_resolution (seconds remaining)
* current_outcome_probability
* volume_24h
* open_interest

### Acceptance Criteria

* No missing candles
* Aggregation lag < 1 second
* Accurate candle generation

---

# PHASE 5 — Feature Engineering

## Goal

Generate predictive ML features for BTC prediction markets.

---

## Step 5.1 — Polymarket Features

### Odds Features

* odds_momentum_1period: `close_odds - open_odds`
* odds_momentum_3period: `close_odds - close_odds[t-3]`
* odds_volatility: rolling std of odds changes
* odds_range: `high_odds - low_odds`

### Spread Features

* current_spread: `best_ask - best_bid`
* rolling_spread_mean: 5-period rolling mean
* spread_volatility: rolling std of spread

### Volume Features

* volume_current: current period volume
* volume_momentum: `volume_current / volume_avg`
* volume_acceleration: change in volume momentum

### Imbalance Features

* imbalance: `(bid_size - ask_size) / (bid_size + ask_size)`
* imbalance_momentum: change in imbalance
* imbalance_volatility: rolling std of imbalance

---

## Step 5.2 — Time Features

### Features

* time_to_resolution: seconds until market resolves
* time_normalized: `time_to_resolution / total_market_duration`
* hour_of_day: capture intraday patterns
* day_of_week: capture weekly patterns

---

## Step 5.3 — Market Microstructure Features

### Features

* trade_intensity: trades per minute
* avg_trade_size: average shares per trade
* buy_sell_ratio: `buy_volume / sell_volume`
* price_impact: price change per unit volume

---

## Step 5.4 — Historical Pattern Features

### Features

* historical_win_rate_UP: win rate for UP outcome in similar markets
* historical_odds_accuracy: how often odds correctly predicted outcome
* similar_market_performance: performance of similar time-frame markets

---

## Acceptance Criteria

* No NaN leakage
* Correct feature alignment
* Feature latency < 100ms
* Features computed before market resolution

---

# PHASE 6 — Dataset Builder

## Goal

Create ML-ready datasets with proper labeling.

---

## Step 6.1 — Binary Outcome Labeling

### Label Logic

```python
# For BTC prediction markets
# Label = 1 if UP outcome wins, 0 if DOWN wins
label = 1 if btc_price_at_resolution > btc_price_at_start else 0

# Derived from Polymarket resolution (Chainlink oracle)
# Or from actual BTC price movement
```

---

## Step 6.2 — Feature-Label Alignment

### Critical Requirements

* Features must be computed BEFORE market resolution
* No future information leakage
* Time-series ordering preserved

### Dataset Schema

```text
timestamp           # When features were computed
market_id           # Market identifier
timeframe           # 5m, 15m, 1h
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

## Step 6.3 — Time-Series Split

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

## Step 6.4 — Export Datasets

### Formats

* parquet (primary)
* feather (for fast loading)

### Acceptance Criteria

* No future leakage
* Correct labels
* Balanced dataset validation
* Minimum 30 days of data before training

---

# PHASE 7 — ML Training Pipeline

## Goal

Train predictive ML models for BTC prediction markets.

---

## Step 7.1 — Baseline Model

### Use

* XGBoost

### Why

* Fast inference (< 10ms)
* Strong tabular performance
* Stable training
* Handles imbalanced classes well

---

## Step 7.2 — Hyperparameter Optimization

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

## Step 7.3 — Evaluation Metrics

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

## Step 7.4 — Model Export

### Formats

```text
models/
 ├── btc_5m_v1.joblib
 ├── btc_5m_v1.json
 ├── btc_15m_v1.joblib
 ├── btc_15m_v1.json
 ├── btc_1h_v1.joblib
 └── btc_1h_v1.json
```

---

## Step 7.5 — MLflow Integration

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

---

# PHASE 8 — Backtesting Engine

## Goal

Simulate realistic trading on historical data.

---

## Step 8.1 — Simulate Spread Cost

Formula:

```text
cost = spread / 2  # Half spread for each side
```

---

## Step 8.2 — Simulate Slippage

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

## Step 8.3 — Simulate Fees

### Polymarket Fee Structure

```text
maker_fee: 0% (limit orders)
taker_fee: ~1-2% (market orders)
```

---

## Step 8.4 — Position Sizing

### Strategy

* Fixed fractional: 1-2% per trade
* Maximum exposure per market: 5%
* Maximum total exposure: 20%

---

## Step 8.5 — Metrics Generation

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

---

# PHASE 9 — Inference Service

## Goal

Perform real-time prediction.

---

## Step 9.1 — Build FastAPI Service

### Endpoints

```python
# POST /predict
# Request
{
    "market_id": "btc_5m_up",
    "timeframe": "5m"
}

# Response
{
    "market_id": "btc_5m_up",
    "probability_up": 0.65,
    "confidence": 0.72,
    "suggested_action": "BUY_YES",
    "timestamp": "2024-01-15T10:30:00Z"
}

# GET /health
# Response
{
    "status": "healthy",
    "model_loaded": true,
    "uptime": 3600
}
```

---

## Step 9.2 — Load Model

### Requirements

* Fast startup (< 5 seconds)
* Memory efficient (< 500MB)
* Inference latency < 10ms

### Model Loading Strategy

```python
# Load all 3 models at startup
models = {
    "5m": load_model("models/btc_5m_v1.joblib"),
    "15m": load_model("models/btc_15m_v1.joblib"),
    "1h": load_model("models/btc_1h_v1.joblib")
}
```

---

## Step 9.3 — Consume Redis Streams

### Input

* Latest features from Redis
* Current market state

### Output

* Prediction probability
* Trading signal
* Confidence score

---

## Acceptance Criteria

* Stable predictions
* No memory leak
* Low latency inference (< 10ms)
* Graceful degradation if model fails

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

```text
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

```text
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

```text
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

# PHASE 13 — Monitoring Stack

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

| Phase | Deliverable           | Estimated Time |
| ----- | --------------------- | -------------- |
| 0     | Infrastructure setup  | 1-2 days       |
| 1     | Repository foundation | 2-3 days       |
| 2     | Real-time collector   | 5-7 days       |
| 3     | Historical storage    | 3-4 days       |
| 4     | Candle engine         | 3-4 days       |
| 5     | Feature engine        | 7-10 days      |
| 6     | ML dataset            | 4-5 days       |
| 7     | Trained model         | 5-7 days       |
| 8     | Backtesting engine    | 7-10 days      |
| 9     | Real-time inference   | 4-5 days       |
| 10    | Paper trading (30d)   | 30-35 days     |
| 11    | Live execution        | 7-10 days      |
| 12    | Risk management       | 3-4 days       |
| 13    | Monitoring stack      | 4-5 days       |
| 14    | Production deployment | 3-4 days       |
| 15    | Advanced optimization | Ongoing        |

**Total estimated time: 90-120 days**

---

# Recommended Initial Development Order

Start with:

1. WebSocket collector (Phase 2)
2. Redis streams (Phase 2)
3. ClickHouse storage (Phase 3)
4. Candle aggregation (Phase 4)
5. Feature engineering (Phase 5)
6. Dataset generation (Phase 6)
7. Baseline XGBoost model (Phase 7)
8. Backtesting (Phase 8)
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
| Resolution | Fixed time (5m/15m/1h) | Anytime |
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
