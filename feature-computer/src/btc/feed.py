"""BTC price feed — polls real exchange OHLCV candles for BTC/USD.

Stores to ClickHouse and publishes latest price to Redis for online feature access.
Kraken public OHLC is the primary source; Coinbase public candles are fallback.
CoinGecko is only a last-resort spot-price fallback and is tagged as spot data,
not exchange OHLCV.
"""

import time
from datetime import datetime, timedelta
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
        self._last_close: Optional[float] = None
        self._prices_history: list[float] = []
        self._max_history = 120  # 2 hours of 1m prices

    def poll(self) -> Optional[dict]:
        prices = self._poll_primary_candles()
        if not prices and self.config.source != "coinbase":
            logger.warning("Primary BTC candle poll failed, trying Coinbase fallback")
            prices = self._poll_coinbase_candles()
        if not prices:
            logger.warning("Exchange BTC candle polls failed, trying CoinGecko spot fallback")
            spot = self._poll_coingecko_spot()
            prices = [spot] if spot else []
        if not prices:
            btc_feed_gaps.inc()
            logger.error("All BTC price sources failed")
            return None

        if self._last_timestamp is None:
            loaded = self._load_last_candle()
            if loaded is not None:
                self._last_timestamp, self._last_close = loaded

        if self._last_timestamp is None:
            new_prices = [prices[-1]]
        else:
            new_prices = [
                p for p in prices
                if p["timestamp"] > self._last_timestamp
            ]
            if not new_prices:
                self._publish_to_redis(prices[-1])
                return prices[-1]

        price = new_prices[-1]
        now = datetime.utcnow()
        latency = (now - price["timestamp"]).total_seconds()
        btc_feed_latency_seconds.set(latency)

        for new_price in new_prices:
            # Detect gaps between committed exchange candles.
            if self._last_timestamp is not None:
                gap = (new_price["timestamp"] - self._last_timestamp).total_seconds()
                if gap > 60:
                    logger.warning("BTC feed gap detected", gap_seconds=gap)
                    btc_feed_gaps.inc()
                    for filler in self._make_gap_fill_candles(new_price["timestamp"]):
                        self._write_to_clickhouse(filler)

            self._last_timestamp = new_price["timestamp"]
            self._last_close = new_price["close"]
            self._prices_history.append(new_price["close"])
            if len(self._prices_history) > self._max_history:
                self._prices_history.pop(0)

            # Write committed candles once.
            self._write_to_clickhouse(new_price)

        # Publish to Redis for online feature access
        self._publish_to_redis(price)

        return price

    def _poll_primary_candles(self) -> list[dict]:
        source = str(getattr(self.config, "source", "kraken")).lower()
        if source == "kraken":
            return self._poll_kraken_candles()
        if source == "coinbase":
            return self._poll_coinbase_candles()
        logger.warning("Unsupported BTC source, using Kraken", source=source)
        return self._poll_kraken_candles()

    def _poll_primary(self) -> Optional[dict]:
        candles = self._poll_primary_candles()
        return candles[-1] if candles else None

    def _poll_kraken(self) -> Optional[dict]:
        """Fetch the latest committed 1m OHLCV candle from Kraken."""
        candles = self._poll_kraken_candles()
        return candles[-1] if candles else None

    def _poll_kraken_candles(self) -> list[dict]:
        """Fetch committed 1m OHLCV candles from Kraken."""
        try:
            interval = self._interval_minutes()
            url = f"{self.config.base_url}/0/public/OHLC"
            params = {
                "pair": self.config.symbol,
                "interval": interval,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            errors = data.get("error") or []
            if errors:
                logger.error("Kraken OHLC returned errors", errors=errors)
                return None

            result = data.get("result", {})
            pair_keys = [key for key in result.keys() if key != "last"]
            if not pair_keys:
                return None

            candles = result.get(pair_keys[0], [])
            if len(candles) < 2:
                return None

            # Kraken documents the final row as the current not-yet-committed
            # timeframe, so exclude it from stored OHLCV.
            return [self._parse_kraken_candle(c) for c in candles[:-1]]
        except Exception as e:
            logger.error("Kraken OHLC poll failed", error=str(e))
            return []

    @staticmethod
    def _parse_kraken_candle(candle: list) -> dict:
        return {
            "timestamp": datetime.utcfromtimestamp(int(float(candle[0]))),
            "open": float(candle[1]),
            "high": float(candle[2]),
            "low": float(candle[3]),
            "close": float(candle[4]),
            "volume": float(candle[6]),
            "source": "kraken",
        }

    def _make_gap_fill_candles(self, next_timestamp: datetime) -> list[dict]:
        if self._last_timestamp is None or self._last_close is None:
            return []

        candles = []
        ts = self._last_timestamp + timedelta(minutes=1)
        while ts < next_timestamp:
            candles.append(
                {
                    "timestamp": ts,
                    "open": self._last_close,
                    "high": self._last_close,
                    "low": self._last_close,
                    "close": self._last_close,
                    "volume": 0.0,
                    "source": "kraken_ffill",
                }
            )
            ts += timedelta(minutes=1)
        return candles

    def _poll_coingecko_spot(self) -> Optional[dict]:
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
            minute = now.replace(second=0, microsecond=0)
            return {
                "timestamp": minute,
                "open": float(price),
                "high": float(price),
                "low": float(price),
                "close": float(price),
                "volume": 0.0,
                "source": "coingecko_spot",
            }
        except Exception as e:
            logger.error("CoinGecko spot poll failed", error=str(e))
            return None

    def _poll_coinbase(self) -> Optional[dict]:
        candles = self._poll_coinbase_candles()
        return candles[-1] if candles else None

    def _poll_coinbase_candles(self) -> list[dict]:
        try:
            end = datetime.utcnow().replace(second=0, microsecond=0)
            start = end - timedelta(minutes=3)
            url = f"{self.config.fallback_url}/api/v3/brokerage/market/products/BTC-USD/candles"
            params = {
                "start": str(int(start.timestamp())),
                "end": str(int(end.timestamp())),
                "granularity": "ONE_MINUTE",
                "limit": 3,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            candles = data.get("candles", [])
            if not candles:
                return None

            parsed = sorted(candles, key=lambda row: int(row["start"]))
            complete = [c for c in parsed if int(c["start"]) < int(end.timestamp())]
            if not complete:
                return []
            return [self._parse_coinbase_candle(c) for c in complete]
        except Exception as e:
            logger.error("Coinbase poll failed", error=str(e))
            return []

    @staticmethod
    def _parse_coinbase_candle(candle: dict) -> dict:
        return {
            "timestamp": datetime.utcfromtimestamp(int(candle["start"])),
            "open": float(candle["open"]),
            "high": float(candle["high"]),
            "low": float(candle["low"]),
            "close": float(candle["close"]),
            "volume": float(candle["volume"]),
            "source": "coinbase",
        }

    def _interval_minutes(self) -> int:
        interval = str(getattr(self.config, "interval", "1m")).lower()
        if interval.endswith("m"):
            return int(interval[:-1])
        return int(interval)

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

    def _load_last_candle(self) -> Optional[tuple[datetime, float]]:
        if self.ch is None:
            return None
        try:
            result = self.ch.query(
                f"""
                SELECT timestamp, close
                FROM {self.config.btc_prices_table}
                WHERE source IN ('kraken', 'coinbase', 'kraken_ffill')
                ORDER BY timestamp DESC
                LIMIT 1
                """
            )
            rows = result.result_rows
            if rows and isinstance(rows[0][0], datetime):
                return rows[0][0], float(rows[0][1])
        except Exception as e:
            logger.warning("Failed to load latest BTC candle timestamp", error=str(e))
        return None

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
