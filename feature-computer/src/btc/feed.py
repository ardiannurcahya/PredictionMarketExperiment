"""BTC price feed — polls CoinGecko REST API for BTC/USD price.

Stores to ClickHouse and publishes latest price to Redis for online feature access.
Falls back to Coinbase if CoinGecko is unavailable.
Binance is geo-blocked in some regions (Indonesia), so CoinGecko is the primary source.
"""

import time
from datetime import datetime
from typing import Optional

import requests
from ..utils.logger import get_logger
from ..utils.metrics import btc_feed_latency_seconds, btc_feed_gaps

logger = get_logger(__name__)


class BTCFeed:
    def __init__(self, config, redis_client=None, clickhouse_client=None):
        self.config = config
        self.redis = redis_client
        self.ch = clickhouse_client
        self._last_timestamp: Optional[datetime] = None
        self._prices_history: list[float] = []
        self._max_history = 120  # 2 hours of 1m prices

    def poll(self) -> Optional[dict]:
        price = self._poll_coingecko()
        if price is None:
            logger.warning("CoinGecko poll failed, trying Coinbase fallback")
            price = self._poll_coinbase()
        if price is None:
            btc_feed_gaps.inc()
            logger.error("All BTC price sources failed")
            return None

        now = datetime.utcnow()
        latency = (now - price["timestamp"]).total_seconds()
        btc_feed_latency_seconds.set(latency)

        # Detect gaps
        if self._last_timestamp is not None:
            gap = (price["timestamp"] - self._last_timestamp).total_seconds()
            if gap > 120:
                logger.warning("BTC feed gap detected", gap_seconds=gap)
                btc_feed_gaps.inc()

        self._last_timestamp = price["timestamp"]

        self._prices_history.append(price["close"])
        if len(self._prices_history) > self._max_history:
            self._prices_history.pop(0)

        # Write to ClickHouse
        self._write_to_clickhouse(price)

        # Publish to Redis for online feature access
        self._publish_to_redis(price)

        return price

    def _poll_coingecko(self) -> Optional[dict]:
        try:
            url = "https://api.coingecko.com/api/v3/simple/price"
            params = {
                "ids": "bitcoin",
                "vs_currencies": "usd",
                "include_24hr_change": "true",
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            btc = data.get("bitcoin", {})
            price = btc.get("usd")
            if price is None:
                return None

            now = datetime.utcnow()
            return {
                "timestamp": now,
                "open": float(price),
                "high": float(price),
                "low": float(price),
                "close": float(price),
                "volume": 0.0,
                "source": "coingecko",
            }
        except Exception as e:
            logger.error("CoinGecko poll failed", error=str(e))
            return None

    def _poll_coinbase(self) -> Optional[dict]:
        try:
            url = f"{self.config.fallback_url}/api/v3/brokerage/products/BTC-USD/candles"
            params = {"granularity": "ONE_MINUTE", "limit": 2}
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            candles = data.get("candles", [])
            if not candles:
                return None

            c = candles[0]
            ts = datetime.utcfromtimestamp(int(c["start"]))
            return {
                "timestamp": ts,
                "open": float(c["open"]),
                "high": float(c["high"]),
                "low": float(c["low"]),
                "close": float(c["close"]),
                "volume": float(c["volume"]),
                "source": "coinbase",
            }
        except Exception as e:
            logger.error("Coinbase poll failed", error=str(e))
            return None

    def _write_to_clickhouse(self, price: dict) -> None:
        if self.ch is None:
            return
        try:
            self.ch.command(
                f"""
                INSERT INTO {self.config.btc_prices_table}
                (timestamp, open, high, low, close, volume, source, ingested_at)
                VALUES
                ('{price["timestamp"].strftime("%Y-%m-%d %H:%M:%S")}',
                 {price["open"]}, {price["high"]}, {price["low"]},
                 {price["close"]}, {price["volume"]}, '{price["source"]}',
                 now64(3))
                """
            )
        except Exception as e:
            logger.error("Failed to write BTC price to ClickHouse", error=str(e))

    def _publish_to_redis(self, price: dict) -> None:
        if self.redis is None:
            return
        try:
            key = "btc:latest"
            self.redis.hset(key, mapping={
                "timestamp": price["timestamp"].isoformat(),
                "open": str(price["open"]),
                "high": str(price["high"]),
                "low": str(price["low"]),
                "close": str(price["close"]),
                "volume": str(price["volume"]),
                "source": price["source"],
            })
        except Exception as e:
            logger.error("Failed to publish BTC to Redis", error=str(e))

    def get_latest(self) -> Optional[dict]:
        """Get latest BTC data from Redis (for online feature computation)."""
        if self.redis is None:
            return None
        try:
            data = self.redis.hgetall("btc:latest")
            if not data:
                return None
            decode = lambda v: v.decode() if isinstance(v, bytes) else v
            return {
                "timestamp": datetime.fromisoformat(decode(data.get(b"timestamp", data.get("timestamp", "")))),
                "open": float(decode(data.get(b"open", data.get("open", 0)))),
                "high": float(decode(data.get(b"high", data.get("high", 0)))),
                "low": float(decode(data.get(b"low", data.get("low", 0)))),
                "close": float(decode(data.get(b"close", data.get("close", 0)))),
                "volume": float(decode(data.get(b"volume", data.get("volume", 0)))),
                "source": decode(data.get(b"source", data.get("source", ""))),
            }
        except Exception:
            return None

    def get_returns_history(self) -> list[float]:
        """Return recent BTC returns for volatility computation."""
        if len(self._prices_history) < 2:
            return []
        prices = self._prices_history
        return [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]

    def close(self) -> None:
        pass
