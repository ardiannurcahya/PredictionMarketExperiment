-- Polymarket Trading System - ClickHouse Schema
-- Database initialization

CREATE DATABASE IF NOT EXISTS polymarket;

-- Polymarket trades table
CREATE TABLE IF NOT EXISTS polymarket.polymarket_trades (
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

-- Polymarket orderbook table
CREATE TABLE IF NOT EXISTS polymarket.polymarket_orderbook (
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

-- Market resolutions (final UP/DOWN outcome)
CREATE TABLE IF NOT EXISTS polymarket.market_resolutions (
    resolved_at DateTime64(3),
    market_id String,
    winner Enum8('UP' = 1, 'DOWN' = 0),
    series_slug String
) ENGINE = MergeTree()
ORDER BY (resolved_at, market_id);

-- Resolved binary labels, keyed by market and timeframe so 5m/15m labels do not replace each other.
CREATE TABLE IF NOT EXISTS polymarket.labels (
    market_id String,
    timeframe Enum8('5m' = 1, '15m' = 2),
    market_start DateTime64(0),
    market_end DateTime64(0),
    btc_price_open Float64,
    btc_price_close Float64,
    btc_price_source String,
    label UInt8,
    resolution_confirmed_at DateTime64(3),
    oracle_delay_seconds UInt32,
    label_generated_at DateTime64(3)
) ENGINE = ReplacingMergeTree()
ORDER BY (market_id, timeframe);

-- Polymarket candles table
CREATE TABLE IF NOT EXISTS polymarket.polymarket_candles (
    timestamp DateTime64(3),
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    timeframe Enum8('5m' = 1, '15m' = 2),
    open_odds Float64,
    high_odds Float64,
    low_odds Float64,
    close_odds Float64,
    volume_shares Float64,
    midpoint Float64
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (timestamp, market_id, outcome, timeframe);

-- Features table for ML
CREATE TABLE IF NOT EXISTS polymarket.features (
    timestamp DateTime64(3),
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    timeframe Enum8('5m' = 1, '15m' = 2),
    
    -- Polymarket features
    odds_momentum Float64,
    odds_volatility Float64,
    spread Float64,
    imbalance Float64,
    volume_momentum Float64,
    
    -- Time features
    time_to_resolution Float64,
    hour_of_day UInt8,
    day_of_week UInt8,
    
    -- Market microstructure
    trade_intensity Float64,
    avg_trade_size Float64,
    buy_sell_ratio Float64
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (timestamp, market_id, outcome, timeframe);

-- Predictions table
CREATE TABLE IF NOT EXISTS polymarket.predictions (
    timestamp DateTime64(3),
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    probability Float64,
    confidence Float64,
    signal String,
    model_version String
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(timestamp)
ORDER BY (timestamp, market_id);

-- Paper trading positions
CREATE TABLE IF NOT EXISTS polymarket.paper_positions (
    id String,
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    entry_price Float64,
    exit_price Float64,
    size Float64,
    side Enum8('BUY' = 1, 'SELL' = 0),
    entry_time DateTime64(3),
    exit_time DateTime64(3),
    pnl Float64,
    status Enum8('OPEN' = 1, 'CLOSED' = 2, 'RESOLVED' = 3)
) ENGINE = MergeTree()
ORDER BY (entry_time, market_id);

-- Live trading positions
CREATE TABLE IF NOT EXISTS polymarket.live_positions (
    id String,
    market_id String,
    outcome Enum8('UP' = 1, 'DOWN' = 0),
    entry_price Float64,
    exit_price Float64,
    size Float64,
    side Enum8('BUY' = 1, 'SELL' = 0),
    entry_time DateTime64(3),
    exit_time DateTime64(3),
    pnl Float64,
    status Enum8('OPEN' = 1, 'CLOSED' = 2, 'RESOLVED' = 3),
    order_id String
) ENGINE = MergeTree()
ORDER BY (entry_time, market_id);

-- Create views for common queries

-- Daily PnL view
CREATE VIEW IF NOT EXISTS polymarket.daily_pnl AS
SELECT
    toDate(entry_time) as date,
    sum(pnl) as total_pnl,
    count() as trade_count,
    countIf(pnl > 0) as winning_trades,
    countIf(pnl > 0) / count() as win_rate
FROM polymarket.paper_positions
WHERE status = 'CLOSED' OR status = 'RESOLVED'
GROUP BY date
ORDER BY date DESC;

-- Market performance view
CREATE VIEW IF NOT EXISTS polymarket.market_performance AS
SELECT
    market_id,
    count() as total_trades,
    sum(pnl) as total_pnl,
    avg(pnl) as avg_pnl,
    countIf(pnl > 0) / count() as win_rate
FROM polymarket.paper_positions
WHERE status = 'CLOSED' OR status = 'RESOLVED'
GROUP BY market_id;
