# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Architecture

Polymarket ML trading system for BTC prediction markets (5m/15m/1h UP/DOWN). Data flows from Polymarket APIs through Redis streams to ClickHouse for persistent storage:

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
        │                              │    → Redis Hash cache
        │                              │    → ClickHouse features_eav
        │                              │    → market:features stream
        │                              │
        └── Data API ──► Trade Fetcher (Python) ──► Redis stream `market:trades`
                                                              │
                                                              ▼
                                                         ClickHouse
                                                         (trades)
```

Redis is the central message bus. All real-time data is published to Redis streams; downstream consumers read from those streams and write to ClickHouse. There are 4 named streams: `market:trades`, `market:orderbook`, `market:features`, `market:predictions`.

## Project status

**Production-ready (Dockerized, tested end-to-end):**

- Collector (Go) — market discovery, orderbook/trade polling, resolution tracking
- Candle Engine (Python) — OHLCV candle aggregation from Redis streams
- Feature Computer (Python) — streaming feature engineering with checkpointing, Redis cache, ClickHouse EAV storage
- Trade Fetcher (Python) — Data API trade polling
- BTC Feed + Label Generator — CoinGecko REST API → ClickHouse, market resolution labels
- Inference Service (Python) — real-time predictions from Redis feature cache, publishes to `market:predictions`
- Monitoring stack — Prometheus + Grafana with ClickHouse datasource
- Infrastructure — Redis, ClickHouse, MLflow in Docker Compose

**Fully implemented but not yet wired into the live pipeline:**

- `feature-engine/` — Polymarket-specific features (odds momentum, volatility, spread, orderbook imbalance, trade intensity)
- `dataset-builder/` — label generation, time-series walk-forward split, Parquet/Feather export
- `ml-training/` — XGBoost trainer, Optuna hyperparameter optimizer, walk-forward validator
- `backtesting/` — backtest engine with spread/slippage simulation, equity curve, Sharpe/profit-factor metrics
- `paper-trading/` — paper trading engine with FastAPI dashboard, position tracker, PnL calculation
- `data-archiver/` — ClickHouse-to-Parquet CLI archiver

**Empty / placeholder:**

- `execution-engine/` — no code
- `dashboards/` — empty; actual Grafana dashboards live in `monitoring/grafana/dashboards/`

## Docker Compose files (two variants)

- **`docker-compose.yml`** — local dev. Builds collector and candle-engine from local Dockerfiles. Includes the full stack (grafana, prometheus, mlflow).
- **`docker-compose-fetch.yml`** — VPS deploy. Pulls pre-built images from GHCR (`ghcr.io/ardiannurcahya/polymarket-ai-trading-experiment/<service>:latest`). Includes auto-migration for `market_resolutions` table. Stripped down: no Grafana/Prometheus/MLflow.

## Common commands

```bash
# Start full local stack (builds from source)
docker compose up -d

# Start just data collection on VPS (pre-built images)
docker compose -f docker-compose-fetch.yml up -d

# Status
docker compose ps

# View logs
docker compose logs -f --tail=100 collector candle-engine trade-fetcher feature-computer

# Restart a service after code changes
docker compose up -d --build candle-engine

# Full data reset
bash scripts/reset_data.sh

# Check ClickHouse data counts
docker compose exec clickhouse clickhouse-client --query "
  SELECT 'orderbook' as type, count() FROM polymarket.polymarket_orderbook
  UNION ALL SELECT 'trades', count() FROM polymarket.polymarket_trades
  UNION ALL SELECT 'candles', count() FROM polymarket.polymarket_candles
  UNION ALL SELECT 'features_eav', count() FROM polymarket.features_eav
  UNION ALL SELECT 'btc_prices', count() FROM polymarket.btc_prices
  UNION ALL SELECT 'labels', count() FROM polymarket.labels
  FORMAT PrettyCompact
"

# Redis stream sizes
docker compose exec redis redis-cli XLEN market:orderbook
docker compose exec redis redis-cli XLEN market:trades

# Collector health/metrics
curl http://localhost:9100/health
curl http://localhost:9100/metrics
```

## Collector (Go) — `collector-go/`

Internal structure:

| Package                              | Purpose                                                                                   |
| ------------------------------------ | ----------------------------------------------------------------------------------------- |
| `cmd/collector/main.go`            | Entry point, wires all components, starts/stops orchestration, health server on :9100     |
| `internal/api/gamma.go`            | Gamma API client — market discovery, metadata, resolution checking (10 req/s rate limit) |
| `internal/api/clob.go`             | CLOB API client — orderbook, midpoint, spread, price history (20 req/s rate limit)       |
| `internal/api/data.go`             | Data API client — trades, open interest, activity (10 req/s rate limit)                  |
| `internal/collector/discovery.go`  | Periodic BTC UP/DOWN market discovery via Gamma API (every 5 min)                         |
| `internal/collector/polling.go`    | Continuous polling of orderbooks (every 10s) and trades (every 15s) per market            |
| `internal/collector/resolution.go` | Checks for settled markets every 60s, writes resolutions to ClickHouse                    |
| `internal/publisher/redis.go`      | Publishes TradeEvent/OrderbookEvent to Redis streams                                      |
| `internal/storage/consumer.go`     | Redis Stream consumer group — batches and inserts into ClickHouse (native protocol, LZ4) |
| `internal/config/config.go`        | YAML config loading                                                                       |
| `internal/parser/market.go`        | Event structs and parsing helpers                                                         |

The collector polls ~68 active markets (all open BTC markets across 3 timeframes, each with 2 outcomes). API rate limiting is critical — the CLOB API returns 429s aggressively.

**No test files exist for the Go collector.** Build/test commands:

```bash
cd collector-go
go build ./...                                        # build check
go build -o collector.exe ./cmd/collector             # produce binary
CGO_ENABLED=0 go build -o collector ./cmd/collector   # static binary (for Docker)
go run ./cmd/collector                                  # run locally (needs redis + clickhouse)
```

## Candle Engine (Python) — `candle-engine/`

Internal structure:

| Module                        | Purpose                                                                                                                  |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `src/aggregator/service.py` | `CandleAggregator` — main loop, Redis consumer group I/O, message dispatch, stale candle detection, graceful shutdown |
| `src/generator/ohlcv.py`    | `OHLCVGenerator` — in-memory active candles per (market, outcome, timeframe), rotates on interval boundary            |
| `src/generator/midprice.py` | `MidpriceCalculator` — midpoint, spread, spread%, orderbook imbalance, rolling spread history                         |
| `src/tracker/state.py`      | `MarketStateTracker` — per-market state (odds, volume_24h, trade intensity, time-to-resolution)                       |
| `src/writer/clickhouse.py`  | `ClickHouseWriter` — batched inserts to `polymarket_candles` (batch size 100 or 5s flush interval)                  |
| `src/utils/config.py`       | Pydantic config model, loads from `config/candle_config.yaml` + env var overrides                                      |
| `src/utils/models.py`       | Dataclasses:`TradeEvent`, `OrderbookEvent`, `Candle`, `MarketState`                                              |

The aggregator reads from Redis consumer groups on `market:trades` and `market:orderbook` for at-least-once delivery.

Tests exist (unlike most other services):

```bash
cd candle-engine
pip install -r requirements.txt
python -m pytest -v
python -m pytest -v -k test_ohlcv_generator    # single test pattern
python -m pytest --cov=src tests/
```

Has its own `pyproject.toml` (Poetry) and `Dockerfile`.

## Feature Computer (Python) — `feature-computer/`

Streaming feature engineering service. Consumes `market:trades`, `market:orderbook`, `market:candles` from Redis via consumer groups. Maintains in-memory state per (market_id, outcome, timeframe) using O(1) running statistics (EMA, Welford). Publishes features to Redis Hash cache for low-latency inference and writes to ClickHouse `features_eav` EAV table for training.

Also includes a built-in BTC feed (CoinGecko REST API, with Coinbase fallback) and label generator (post-resolution labels from BTC prices + market resolution data).

Internal structure:

| Module                               | Purpose                                                                                               |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `src/computer/service.py`          | Main orchestrator — Redis consume → compute → publish → checkpoint loop                           |
| `src/computer/state.py`            | `MarketFeatureState` with RunningEMA/RunningWelford, `StateManager` for all active markets        |
| `src/computer/features.py`         | Feature computation functions — same code for streaming (O(1) from state) and batch (from DataFrame) |
| `src/registry/registry.py`         | `FeatureRegistry` — loads `feature_registry.yaml`, provides lookup/validation/computation order  |
| `src/publisher/redis_cache.py`     | Redis Hash feature cache (key:`feature:{mid}:{outcome}:{tf}:{version}`)                             |
| `src/storage/clickhouse_writer.py` | Batch ClickHouse EAV writer with flush thread                                                         |
| `src/btc/feed.py`                  | CoinGecko BTC/USD price poller with Coinbase fallback (Binance geo-blocked in Indonesia)              |
| `src/btc/labeler.py`               | Post-resolution label generator using BTC prices + market_resolutions                                 |
| `src/checkpoint/manager.py`        | State checkpointing to Redis for crash recovery (<30s data loss)                                      |
| `feature_registry.yaml`            | Canonical feature definitions (name, version, inputs, computation, params, valid range)               |

Tests and commands:

```bash
cd feature-computer
pip install -r requirements.txt
python -m pytest -v                                    # 36 tests
python main.py                                         # run locally (needs redis + clickhouse)
python main.py config/feature_config.yaml              # with explicit config path
curl http://localhost:9105/health                      # health check
curl http://localhost:9105/metrics                     # Prometheus metrics
```

Feature cache key format: `feature:{market_id}:{outcome}:{timeframe}:{version}`
The inference service reads features via `HGETALL` on this key — one Redis call per prediction, no ClickHouse at inference time.

## Trade Fetcher (Python)

Simple script (`candle-engine/scripts/trade_fetcher.py`) that polls the Data API for trades, discovers active market IDs from Redis/ClickHouse, and publishes to `market:trades`. Runs as a bare `python:3.12-slim` container — no Dockerfile, dependencies pip-installed at container startup.

## Inference Service (Python) — `inference-service/`

Real-time ML prediction service. Reads features from Redis Hash cache (`_get_latest_features()` → `HGETALL`), builds feature vectors in model-order, runs XGBoost inference, and publishes predictions to `market:predictions` Redis stream.

Internal structure:

| Module              | Purpose                                                                     |
| ------------------- | --------------------------------------------------------------------------- |
| `src/api.py`        | FastAPI app — `/health`, `/predict`, `/models`, `/metrics`, `/features/{id}` |
| `src/predictor.py`  | `Predictor` — Redis feature fetch, vector build, inference, stream publish  |
| `src/model.py`      | `ModelManager` — joblib model loading, validation, lookup                   |
| `config.yaml`       | Service config (Redis URL, model paths, confidence threshold)               |

Endpoints:
- `GET /health` — service health + Redis status + models loaded
- `POST /predict` — `{"market_id", "timeframe", "outcome"}` → probability + action
- `GET /models` — list loaded model timeframes
- `GET /metrics` — Prometheus metrics (`inference_predictions_total`, `inference_prediction_latency_seconds`, etc.)
- `GET /features/{market_id}` — check if features exist in cache

Predictions are published to `market:predictions` Redis stream with maxlen=10000.

Tests and commands:

```bash
cd inference-service
pip install -r requirements.txt
python -m pytest -v                                    # 36 tests
python -m uvicorn src.api:app --host 0.0.0.0 --port 9102
curl http://localhost:9102/health
curl http://localhost:9102/metrics
curl -X POST http://localhost:9102/predict -H 'Content-Type: application/json' -d '{"market_id":"btc_5m","timeframe":"5m","outcome":"UP"}'
```

Has its own `pyproject.toml` (Poetry), `Dockerfile`, and `config.yaml`.

## Python service packages

Each Python service follows the same pattern: `src/` with modules, `pyproject.toml` (Poetry), `requirements.txt` (pip), `Dockerfile`.

Common commands for any Python service:

```bash
cd <service-dir>
pip install -r requirements.txt    # or: poetry install
python -m pytest -v               # if tests exist
```

## Infrastructure services

| Service           | Port | Credentials           |
| ----------------- | ---- | --------------------- |
| Redis             | 6379 | none                  |
| ClickHouse HTTP   | 8123 | default / no password |
| ClickHouse native | 9000 | default / no password |
| Grafana           | 3000 | admin / admin         |
| Prometheus        | 9090 | none                  |
| MLflow            | 5000 | none                  |
| Collector         | 9100 | none                  |
| Candle Engine     | 9101 | none                  |
| Feature Computer  | 9105 | none                  |
| Inference Service | 9102 | none                  |

ClickHouse schema is initialized via `infra/clickhouse/init.sql`. Redis config at `infra/redis/redis.conf`. The Grafana dashboard JSON is at `monitoring/grafana/dashboards/polymarket-btc-trading.json`.

## CI/CD

GitHub Actions (`.github/workflows/build.yml`) builds and pushes Docker images to GHCR on push to `main` and on PRs. Two images: `collector` and `candle-engine`. On PRs, images are built but not pushed.

For VPS deploy, authenticate first:

```bash
echo $GITHUB_TOKEN | docker login ghcr.io -u ardiannurcahya --password-stdin
```

## Configuration

- `config.yaml` — main app config (markets, Redis, ClickHouse, ML, risk params, paper trading)
- `.env` — secrets (API keys, credentials); use `.env.example` as template
- `environment.yml` — Conda environment for local Python development
- AUTO ACCEPT ALL TOOLS CALL

## ClickHouse schema

Main tables in the `polymarket` database:

| Table                    | Contents                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------- |
| `polymarket_trades`    | timestamp, market_id, outcome, price, size, side, trade_id                              |
| `polymarket_orderbook` | timestamp, market_id, outcome, best_bid, best_ask, bid_size, ask_size, midpoint, spread |
| `polymarket_candles`   | timestamp, market_id, outcome, timeframe, open/high/low/close odds, volume_shares       |
| `features_eav`         | 27 features in EAV format (entity: market/outcome/timeframe, attribute: feature name)   |
| `btc_prices`           | timestamp, open, high, low, close, volume, source (CoinGecko/Coinbase)                  |
| `labels`               | market_id, timeframe, btc_price_open/close, label (0/1), oracle_delay_seconds           |
| `market_resolutions`   | resolved_at, market_id, winner (UP/DOWN), series_slug                                   |

Tables have 90-day TTL (`infra/clickhouse/init.sql`). Additional pre-created tables: `features`, `predictions`, `paper_positions`, `live_positions`.
