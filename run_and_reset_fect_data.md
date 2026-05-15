# Data Collection - Run, Reset & Operations Guide

## Service Overview

| Service | Technology | Purpose | Port |
|---------|-----------|---------|------|
| `redis` | Redis 7 | Stream buffer for real-time data | 6379 |
| `clickhouse` | ClickHouse | Persistent time-series storage | 8123, 9000 |
| `collector` | Go | Market discovery + orderbook polling | 9100 |
| `candle-engine` | Python | OHLCV candle aggregation (5m, 15m, 1h) | - |
| `trade-fetcher` | Python | Trade data collection from Data API | - |

## Data Flow

```
Polymarket APIs
      │
      ├── CLOB API ──► Collector (Go) ──► Redis (market:orderbook) ──┬──► ClickHouse (orderbook)
      │                                                               │
      │                                                               └──► Candle Engine ──► ClickHouse (candles)
      │
      └── Data API ──► Trade Fetcher (Python) ──► Redis (market:trades) ──► ClickHouse (trades)
```

## Quick Start

```bash
# Start infrastructure
docker compose up -d redis clickhouse

# Start all data collection services
docker compose up -d collector candle-engine trade-fetcher

# Check status
docker compose ps
```

## Daily Operations

### Check Service Health

```bash
docker compose ps
```

All services should show `Up` or `healthy`.

### Check Data Counts

```bash
docker compose exec clickhouse clickhouse-client --query "
  SELECT 'orderbook' as type, count() as total FROM polymarket.polymarket_orderbook
  UNION ALL SELECT 'trades', count() FROM polymarket.polymarket_trades
  UNION ALL SELECT 'candles', count() FROM polymarket.polymarket_candles
  FORMAT PrettyCompact
"
```

### Check Candles by Timeframe

```bash
docker compose exec clickhouse clickhouse-client --query "
  SELECT timeframe, count() as total, min(timestamp) as first, max(timestamp) as last
  FROM polymarket.polymarket_candles
  GROUP BY timeframe ORDER BY timeframe
  FORMAT PrettyCompact
"
```

### Check Latest Data

```bash
# Latest orderbook entries
docker compose exec clickhouse clickhouse-client --query "
  SELECT timestamp, market_id, outcome, midpoint, spread
  FROM polymarket.polymarket_orderbook
  ORDER BY timestamp DESC LIMIT 5 FORMAT PrettyCompact
"

# Latest trades
docker compose exec clickhouse clickhouse-client --query "
  SELECT timestamp, market_id, outcome, price, size, side
  FROM polymarket.polymarket_trades
  ORDER BY timestamp DESC LIMIT 5 FORMAT PrettyCompact
"

# Latest candles
docker compose exec clickhouse clickhouse-client --query "
  SELECT timestamp, market_id, outcome, timeframe, open_odds, close_odds, volume_shares
  FROM polymarket.polymarket_candles
  ORDER BY timestamp DESC LIMIT 5 FORMAT PrettyCompact
"
```

### View Logs

```bash
# All services
docker compose logs --tail=50

# Specific service
docker compose logs -f candle-engine
docker compose logs -f trade-fetcher
docker compose logs -f collector

# Last 100 lines
docker compose logs --tail=100 collector
```

## Reset Operations

### Full Reset (Start Clean)

Clear ALL data: Redis streams + ClickHouse tables. Start fresh.

```bash
# 1. Stop all collection services
docker compose stop collector candle-engine trade-fetcher

# 2. Clear Redis streams
docker compose exec redis redis-cli DEL market:trades market:orderbook market:features market:predictions

# 3. Truncate ClickHouse tables
docker compose exec clickhouse clickhouse-client --query "
  TRUNCATE TABLE polymarket.polymarket_trades;
  TRUNCATE TABLE polymarket.polymarket_orderbook;
  TRUNCATE TABLE polymarket.polymarket_candles;
"

# 4. Restart services
docker compose up -d collector candle-engine trade-fetcher

# 5. Verify
docker compose exec clickhouse clickhouse-client --query "
  SELECT 'orderbook' as type, count() as total FROM polymarket.polymarket_orderbook
  UNION ALL SELECT 'trades', count() FROM polymarket.polymarket_trades
  UNION ALL SELECT 'candles', count() FROM polymarket.polymarket_candles
  FORMAT PrettyCompact
"
```

### Soft Reset (Keep Redis Buffer)

Only clear ClickHouse tables. Redis streams preserved.

```bash
docker compose stop collector candle-engine trade-fetcher
docker compose exec clickhouse clickhouse-client --query "
  TRUNCATE TABLE polymarket.polymarket_trades;
  TRUNCATE TABLE polymarket.polymarket_orderbook;
  TRUNCATE TABLE polymarket.polymarket_candles;
"
docker compose up -d collector candle-engine trade-fetcher
```

### Reset Single Collection Service

```bash
# Restart just the trade-fetcher
docker compose restart trade-fetcher

# Restart just the candle engine
docker compose restart candle-engine

# Restart just the collector
docker compose restart collector
```

## Starting / Stopping

### Start All Services

```bash
docker compose up -d redis clickhouse grafana prometheus
docker compose up -d collector candle-engine trade-fetcher
```

### Stop All Services

```bash
docker compose stop collector candle-engine trade-fetcher
# Infrastructure tetap jalan (redis, clickhouse, grafana)
```

### Stop Everything

```bash
docker compose down
```

### Start After Full Shutdown

```bash
docker compose up -d
```

## Monitoring

### Grafana Dashboard

Open http://localhost:3000 (admin/admin). Connect ClickHouse as datasource:

1. Configuration → Data Sources → Add data source → ClickHouse
2. URL: `http://clickhouse:8123`
3. Database: `polymarket`

Then create panels with queries:
- Total candles: `SELECT count() FROM polymarket.polymarket_candles`
- Candles by timeframe: `SELECT timeframe, count() FROM polymarket.polymarket_candles GROUP BY timeframe`
- Latest trades: `SELECT * FROM polymarket.polymarket_trades ORDER BY timestamp DESC LIMIT 20`
- Trade volume: `SELECT timestamp, sum(size) FROM polymarket.polymarket_trades GROUP BY toStartOfMinute(timestamp)`

### Health Endpoints

```bash
# Collector health
curl http://localhost:9100/health

# Collector metrics
curl http://localhost:9100/metrics
```

## Troubleshooting

### Collector not collecting data

```bash
docker compose logs collector --tail=50
```
Common issues:
- ClickHouse not accessible → Check config.yaml `clickhouse.url`
- Rate limiting → Reduce polling frequency in config.yaml

### Candle engine not generating candles

```bash
docker compose logs candle-engine --tail=50
docker compose exec redis redis-cli XLEN market:orderbook
```
If Redis stream is empty, collector isn't publishing. Restart collector.

### Trade fetcher not collecting trades

```bash
docker compose logs trade-fetcher --tail=50
docker compose exec redis redis-cli XLEN market:trades
```
The trade-fetcher relies on active market IDs from the orderbook stream. 
If orderbook stream is empty, wait for collector to populate it first.

### Redis stream growing too large

```bash
# Check stream sizes
docker compose exec redis redis-cli XLEN market:orderbook
docker compose exec redis redis-cli XLEN market:trades

# If > 100K, trim
docker compose exec redis redis-cli XTRIM market:orderbook MAXLEN 50000
docker compose exec redis redis-cli XTRIM market:trades MAXLEN 50000
```

### Check ClickHouse disk usage

```bash
docker compose exec clickhouse clickhouse-client --query "
  SELECT
    database, table,
    formatReadableSize(sum(bytes)) as size,
    count() as rows
  FROM system.parts
  WHERE database = 'polymarket'
  GROUP BY database, table
  FORMAT PrettyCompact
"
```

### Rebuild a service after code changes

```bash
# Rebuild and restart a specific service
docker compose up -d --build candle-engine

# Rebuild without cache
docker compose build --no-cache candle-engine
docker compose up -d candle-engine
```

## Expected Data Volumes

| Data Type | Approx Rate | Per Hour | Per Day |
|-----------|-------------|----------|---------|
| Orderbook | ~400/min (68 markets × 2 outcomes) | ~24,000 | ~576,000 |
| Trades | ~50/min (depends on activity) | ~3,000 | ~72,000 |
| Candles (5m) | 408/hr (68 × 2 × 3 periods) | ~408 | ~9,792 |
| Candles (15m) | 136/hr | ~136 | ~3,264 |
| Candles (1h) | 68/hr | ~68 | ~1,632 |

**Estimated total after 30 days:** ~500MB - 1GB in ClickHouse

## Why Are There 68 Markets?

BTC prediction markets on Polymarket create **new markets every period**:
- **BTC 5m**: new market every 5 minutes (~288/day)
- **BTC 15m**: new market every 15 minutes (~96/day)
- **BTC 1h**: new market every 1 hour (~24/day)

Each market has 2 outcomes (UP/DOWN). The 68 active markets you see are all currently-open BTC prediction markets across all 3 timeframes. This is normal and correct.

## Schema Reference

### polymarket_trades
| Column | Type | Description |
|--------|------|-------------|
| timestamp | DateTime64(3) | Trade timestamp |
| market_id | String | Market condition ID |
| outcome | Enum8 | UP or DOWN |
| price | Float64 | YES/NO share price |
| size | Float64 | Number of shares |
| side | Enum8 | BUY or SELL |
| trade_id | String | Transaction hash |

### polymarket_orderbook
| Column | Type | Description |
|--------|------|-------------|
| timestamp | DateTime64(3) | Snapshot timestamp |
| market_id | String | Market condition ID |
| outcome | Enum8 | UP or DOWN |
| best_bid | Float64 | Highest bid price |
| best_ask | Float64 | Lowest ask price |
| bid_size | Float64 | Bid depth |
| ask_size | Float64 | Ask depth |
| midpoint | Float64 | (bid + ask) / 2 |
| spread | Float64 | ask - bid |

### polymarket_candles
| Column | Type | Description |
|--------|------|-------------|
| timestamp | DateTime64(3) | Candle start time |
| market_id | String | Market condition ID |
| outcome | Enum8 | UP or DOWN |
| timeframe | Enum8 | 5m, 15m, or 1h |
| open_odds | Float64 | Opening probability |
| high_odds | Float64 | Highest in period |
| low_odds | Float64 | Lowest in period |
| close_odds | Float64 | Closing probability |
| volume_shares | Float64 | Total shares traded |
| midpoint | Float64 | Average midpoint |

## Quick Reference Commands

```bash
# Status
docker compose ps

# Start
docker compose up -d collector candle-engine trade-fetcher

# Stop
docker compose stop collector candle-engine trade-fetcher

# Restart
docker compose restart collector candle-engine trade-fetcher

# Logs
docker compose logs -f --tail=100 collector candle-engine trade-fetcher

# Full reset
docker compose stop collector candle-engine trade-fetcher
docker compose exec redis redis-cli DEL market:trades market:orderbook
docker compose exec clickhouse clickhouse-client --query "
  TRUNCATE TABLE polymarket.polymarket_trades;
  TRUNCATE TABLE polymarket.polymarket_orderbook;
  TRUNCATE TABLE polymarket.polymarket_candles;
"
docker compose up -d collector candle-engine trade-fetcher
```
