"""Polymarket trade fetcher - fetches trades for markets seen in orderbook data."""

import os
import time
from datetime import datetime
from typing import Optional

import redis
import requests
import structlog

logger = structlog.get_logger(__name__)

DATA_API = "https://data-api.polymarket.com"
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379")
REDIS_STREAM = "market:trades"
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "3.0"))
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "120"))


def get_active_market_ids(r: redis.Redis) -> list[str]:
    """Get unique market IDs from recent orderbook data in Redis stream."""
    # Get the last 2000 messages from the orderbook stream
    messages = r.xrevrange("market:orderbook", "+", "-", count=2000)
    
    market_ids = set()
    item_count = 0
    for msg_id, data in messages:
        market_id = data.get("market_id", "").strip()
        if market_id and market_id != "0":
            market_ids.add(market_id)
        item_count += 1
        if item_count >= 100:
            break
    
    # Also check ClickHouse for unique market IDs from the last hour
    try:
        import clickhouse_connect
        ch_url = os.getenv("CLICKHOUSE_URL", "http://localhost:8123")
        ch_host = ch_url.replace("http://", "").replace("https://", "").split(":")[0]
        ch_port = int(ch_url.rsplit(":", 1)[-1]) if ":" in ch_url.split("//")[1] else 8123
        
        client = clickhouse_connect.get_client(host=ch_host, port=ch_port, database="polymarket")
        result = client.query(
            "SELECT DISTINCT market_id FROM polymarket_orderbook "
            "WHERE timestamp >= now() - INTERVAL 2 HOUR "
            "LIMIT 50"
        )
        for row in result.result_rows:
            market_ids.add(str(row[0]))
        client.close()
    except Exception:
        pass  # ClickHouse might not be available
    
    logger.info("Found active market IDs", count=len(market_ids))
    return list(market_ids)


def get_trades(condition_id: str, limit: int = 30) -> list[dict]:
    """Fetch trades for a specific market from Data API."""
    try:
        resp = requests.get(
            f"{DATA_API}/trades",
            params={"market": condition_id, "limit": limit},
            timeout=30,
        )
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "10"))
            logger.warning("Rate limited", wait=retry_after)
            time.sleep(retry_after)
            return []
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.Timeout:
        return []
    except Exception as e:
        logger.warning("Trade fetch warning", market=condition_id[:12], error=str(e)[:60])
        return []


def publish_trade(r: redis.Redis, trade: dict, market_id: str) -> bool:
    """Publish trade to Redis stream."""
    try:
        outcome = str(trade.get("outcome", "Up")).upper()
        data = {
            "market_id": market_id,
            "outcome": "UP" if "up" in outcome.lower() or outcome == "UP" else "DOWN",
            "price": float(trade.get("price", 0)),
            "size": float(trade.get("size", 0)),
            "side": str(trade.get("side", "BUY")).upper(),
            "trade_id": str(trade.get("transactionHash", "")),
            "timestamp": datetime.utcnow().isoformat(),
        }
        r.xadd(REDIS_STREAM, data, maxlen=500000)
        return True
    except Exception:
        return False


def main():
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
    )

    logger.info("Starting Polymarket trade fetcher (orderbook-driven)...")
    r = redis.from_url(REDIS_URL, decode_responses=True)
    r.ping()
    logger.info("Connected to Redis")

    last_seen: dict[str, str] = {}

    # Use pre-known BTC UP/DOWN market condition IDs (from active collection)
    # These are fetched from Redis orderbook stream dynamically
    
    while True:
        try:
            # Get active market IDs from Redis orderbook data
            market_ids = get_active_market_ids(r)

            if not market_ids:
                logger.warning("No active markets found, waiting...")
                time.sleep(30)
                continue

            total_new = 0
            for i, market_id in enumerate(market_ids):
                if i > 0:
                    time.sleep(REQUEST_DELAY)

                trades = get_trades(market_id, limit=20)
                
                new_count = 0
                for trade in trades:
                    txn = trade.get("transactionHash", "")
                    key = f"{market_id}:{txn}"
                    if key in last_seen:
                        continue
                    last_seen[key] = txn
                    if publish_trade(r, trade, market_id):
                        new_count += 1

                total_new += new_count
                if new_count > 0:
                    logger.debug("Trades", market=market_id[:12], new=new_count)

                if (i + 1) % 10 == 0:
                    logger.info("Progress", done=i + 1, total=len(market_ids), new=total_new)

            logger.info("Cycle complete", markets=len(market_ids), total_new_trades=total_new)

            # Trim cache
            if len(last_seen) > 100000:
                keys = list(last_seen.keys())[-20000:]
                last_seen = {k: last_seen[k] for k in keys}

            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            logger.info("Shutting down...")
            break
        except Exception as e:
            logger.error("Main loop error", error=str(e)[:100])
            time.sleep(30)


if __name__ == "__main__":
    main()
