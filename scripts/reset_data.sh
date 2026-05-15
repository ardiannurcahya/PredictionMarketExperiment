#!/bin/bash
# Reset all Polymarket trading data
# Usage: bash scripts/reset_data.sh

echo "================================================"
echo " Polymarket Trading System - Full Data Reset"
echo "================================================"
echo ""

echo "[1/4] Stopping all services..."
docker compose stop collector candle-engine trade-fetcher

echo "[2/4] Clearing Redis streams..."
docker compose exec -T redis redis-cli DEL market:trades market:orderbook market:features market:predictions

echo "[3/4] Truncating ClickHouse tables..."
docker compose exec -T clickhouse clickhouse-client --query "
    TRUNCATE TABLE polymarket.polymarket_trades;
    TRUNCATE TABLE polymarket.polymarket_orderbook;
    TRUNCATE TABLE polymarket.polymarket_candles;
    TRUNCATE TABLE polymarket.features;
    TRUNCATE TABLE polymarket.predictions;
    SELECT 'Tables truncated' as status;
" --format PrettyCompact

echo "[4/4] Restarting services..."
docker compose up -d collector candle-engine trade-fetcher

echo ""
echo "Waiting 15 seconds for services to start..."
sleep 15

echo ""
echo "Status check:"
docker compose ps collector candle-engine trade-fetcher --format "table {{.Name}}\t{{.Status}}"

echo ""
echo "Verifying empty data..."
docker compose exec -T clickhouse clickhouse-client --query "
    SELECT 'trades' as type, count() as total FROM polymarket.polymarket_trades
    UNION ALL SELECT 'orderbook', count() FROM polymarket.polymarket_orderbook
    UNION ALL SELECT 'candles', count() FROM polymarket.polymarket_candles
    FORMAT PrettyCompact
"

echo ""
echo "Reset complete! System is collecting fresh data."
echo "Check with: docker compose logs -f candle-engine"
