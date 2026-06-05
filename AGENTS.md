# AGENTS.md

Polymarket BTC prediction-market trading stack. Multi-service monorepo with one Go
binary and seven Python sub-packages, orchestrated by Docker Compose. Most work
happens in two of those packages: `dataset-builder/` and `inference-service/`.

## Repository map

| Path | Role | Notes |
|------|------|-------|
| `collector-go/` | Go orderbook + market collector | Go 1.26.3 (see `go.mod`); built as `ghcr.io/.../collector` in CI |
| `candle-engine/` | OHLCV candle aggregation | Reads `market:orderbook` Redis stream |
| `feature-computer/` | 27 streaming features, writes Redis cache + ClickHouse EAV | Exposes `/health`, `/metrics` on 9105 |
| `dataset-builder/` | CLI: turns ClickHouse EAV features + labels into Parquet ML datasets | **Self-contained**, fully tested |
| `ml-training/` | XGBoost trainer CLI | Reads `dataset-builder/data/datasets` |
| `backtesting/` | Event-driven backtest engine | Reads `models/` + datasets |
| `inference-service/` | FastAPI on port 9102 serving `/predict` from Redis feature cache | **Self-contained**, fully tested |
| `paper-trading/`, `execution-engine/`, `feature-engine/`, `data-archiver/` | Adjacent services (some commented in `docker-compose.yml`) | Treat as out-of-scope unless task says otherwise |
| `L1.py`, `L2.py` | One-off Polymarket CLOB auth/l2 trading scratchpads | Not part of any pipeline |
| `config.yaml` (root) | Cross-service defaults used by the collector + feature computer | Each Python service has its own `config.yaml` too |
| `infra/` | ClickHouse `init.sql` schema, Redis `redis.conf` | Re-mounted into containers |
| `scripts/` | Windows `.bat` (import) and bash (reset) ops helpers | See below |

## Two testable packages (highest-traffic areas)

Both use the same conventions: `src/` layout, `tests/` at the package root,
`pyproject.toml` with Poetry, Python 3.12+, ruff + mypy strict.

```bash
# Run all tests in a package — MUST cd into it first; tests import via `from src.X import ...`
cd dataset-builder && python -m pytest tests/ -v
cd inference-service && python -m pytest tests/ -v

# Lint / type-check (no root script — each package configures its own ruff + mypy strict)
cd dataset-builder && ruff check src tests && mypy src
cd inference-service && ruff check src tests && mypy src
```

`inference-service/tests/conftest.py` and `dataset-builder/tests/conftest.py`
already patch Redis/ClickHouse; tests do not need any running infrastructure.
`pytest-asyncio` is available if needed.

## Hard contracts — do not break these silently

1. **The 27-feature list is duplicated in three files** and MUST stay in lockstep:
   - `dataset-builder/src/config.py` → `FEATURE_NAMES`
   - `inference-service/src/predictor.py` → `FEATURE_ORDER`
   - `ml-training/main.py` → `DEFAULT_FEATURES`

   Order also matters: the training-frame writer (`builder.to_training_frame`)
   and the model load order both rely on `FEATURE_NAMES` order being the
   training-time and inference-time order. If you add/remove a feature, update
   all three files and the feature registry in the same change.

2. **No future leakage in the dataset.** `builder._align_features_with_labels`
   uses strict `as_of < market_end` (a snapshot exactly at `market_end` is
   dropped — see `test_snapshot_at_market_end_excluded`). The `_validate_dataset`
   step raises `ValueError` if any row violates this. `to_training_frame`
   explicitly drops audit columns (timestamp, market_id, market_end,
   btc_price_open/close, time_to_resolution, etc.) — `dataset-builder/main.py
   validate` enforces this contract on exported files.

3. **Timeframes: `5m`, `15m` only.** `OUTCOMES = ("UP", "DOWN")` is fixed in
   `builder.py`. Timeframe durations are `TIMEFRAME_DURATIONS = {"5m": 300, "15m": 900}`.

4. **Default dataset thresholds** (from `DatasetConfig`):
   - `min_samples_for_training = 100`
   - `min_days_for_training = 1` (comment notes "Set to 30 in production")
   - `min_feature_fill_ratio = 0.8`
   - Splits: `train_days=7, val_days=1, test_days=1, min_samples=50`

5. **Inference defaults**: `CONFIDENCE_THRESHOLD=0.6`, `FEATURE_CACHE_PREFIX=feature`,
   `FEATURE_CACHE_VERSION=v1`. Redis cache key format is
   `feature:{market_id}:{outcome}:{timeframe}:v1`. Predictions publish to
   `market:predictions` stream with `maxlen=10000`.

## Cross-package runtime coupling

`dataset-builder/src/builder.py` does a **dynamic import** of
`feature-computer/src/` (registered as `fcsrc`) via `importlib` to call
`compute_feature` for raw-history backfill. If you refactor
`feature-computer/src/computer/features.py` signatures, both packages break.

## Local infrastructure

Two compose files, two different models:

- `docker-compose.yml` — builds **every** service from local Dockerfiles
  (collector-go, candle-engine, feature-computer, dataset-builder, inference-service,
  execution-engine, etc.). Use this for development.
- `docker-compose-fetch.yml` — runs only the data-fetch stack (Redis,
  ClickHouse, collector, trade-fetcher, candle-engine, feature-computer) using
  **prebuilt GHCR images** for collector/candle-engine/feature-computer. Requires:
  ```bash
  echo $GITHUB_TOKEN | docker login ghcr.io -u ardiannurcahya --password-stdin
  docker compose -f docker-compose-fetch.yml up -d
  ```

Service health endpoints when running:
- `curl http://localhost:9100/health` (collector)
- `curl http://localhost:9102/health` (inference-service)
- `curl http://localhost:9105/health` (feature-computer)

ClickHouse HTTP: `localhost:8123`, native: `9000`, db: `polymarket`. Redis: `localhost:6379`.

## Common ops scripts

- `scripts/reset_data.sh` — stops collection services, truncates ClickHouse
  tables, clears Redis streams, restarts. Linux/Mac only.
- `scripts/import_clickhouse.bat` — Windows variant: imports `.native` dumps
  from `C:\work\project\polymarket-trading\data\clickhouse_dump` into ClickHouse.
- `scripts/btc_backfill.py` — backfills BTC spot reference prices.
- `scripts/dump_clickhouse.sh` — exports ClickHouse tables to `.native` files.

Full operations manual: `docs/run_and_reset_fect_data.md`.

## Environment

- `.env.example` lives at the repo root. Copy to `.env` and fill in only what
  the live CLOB/execution paths need. Backtest, dataset build, and tests work
  with the defaults and do NOT need real keys.
- All Python services load env via `python-dotenv`.
- This is a real-money-capable system. The `execution-engine/` and
  `paper-trading/` services can submit orders. Do not point them at real
  Polymarket keys without reading `README.md` "Slippage & Scale Constraints"
  and the `REPORT_PAPER_TRADING.md` guidance first.

## Out-of-scope unless the task says otherwise

- Strategy tuning, hyperparameter optimization, model selection
- Real-money execution paths (`execution-engine/`, `L1.py`, `L2.py`,
  `paper-trading/`)
- The Go collector, candle-engine, feature-computer internals (only edit if
  the task is about that service)
- Upstream git history — the README references
  `polymarket-ai-trading-experiment`; this checkout is `polymarket-trading` and
  may be a fork. Don't assume commit graph matches.
