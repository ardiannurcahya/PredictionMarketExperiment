"""ClickHouse writer for candle data."""

import time
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse

import clickhouse_connect
from clickhouse_connect.driver import Client

from ..utils.config import CandleConfig
from ..utils.logger import get_logger
from ..utils.models import AggregatedCandle, Candle, MarketState

logger = get_logger(__name__)


class ClickHouseWriter:
    """Write candle and market state data to ClickHouse."""

    def __init__(self, config: CandleConfig) -> None:
        self.config = config
        self.client: Optional[Client] = None
        self.candle_batch: list[tuple] = []
        self.state_batch: list[tuple] = []
        self.batch_size = config.clickhouse.batch_size
        self.flush_interval = config.clickhouse.flush_interval_seconds
        self.last_flush_time = time.time()
        self._connect()

    def _connect(self) -> None:
        """Connect to ClickHouse."""
        try:
            # Parse URL to extract host and port
            url = self.config.clickhouse.url
            parsed = urlparse(url)
            
            host = parsed.hostname or "localhost"
            port = parsed.port or 8123
            
            self.client = clickhouse_connect.get_client(
                host=host,
                port=port,
                database=self.config.clickhouse.database,
                username=self.config.clickhouse.username,
                password=self.config.clickhouse.password,
            )
            # Test connection
            self.client.ping()
            logger.info("Connected to ClickHouse", host=host, port=port)
        except Exception as e:
            logger.error("Failed to connect to ClickHouse", error=str(e))
            raise

    def write_candle(self, candle: Candle) -> None:
        """Add candle to batch for writing."""
        aggregated = AggregatedCandle(
            timestamp=candle.timestamp,
            market_id=candle.market_id,
            outcome=candle.outcome,
            timeframe=candle.timeframe,
            open_odds=candle.open_odds,
            high_odds=candle.high_odds,
            low_odds=candle.low_odds,
            close_odds=candle.close_odds,
            volume_shares=candle.volume_shares,
            midpoint=candle.midpoint,
        )
        
        self.candle_batch.append(aggregated.to_clickhouse_tuple())
        
        if len(self.candle_batch) >= self.batch_size:
            self._flush_candles()

    def write_candles(self, candles: list[Candle]) -> None:
        """Write multiple candles."""
        for candle in candles:
            self.write_candle(candle)

    def write_market_state(self, state: MarketState) -> None:
        """Add market state to batch for writing."""
        # Note: This requires a market_state table in ClickHouse
        # For now, we'll log it
        logger.debug(
            "Market state update",
            market_id=state.market_id,
            outcome=state.outcome,
            odds=state.current_odds,
            volume_24h=state.volume_24h,
        )

    def _flush_candles(self) -> None:
        """Flush candle batch to ClickHouse."""
        if not self.candle_batch or not self.client:
            return

        try:
            self.client.insert(
                "polymarket_candles",
                self.candle_batch,
                column_names=[
                    "timestamp", "market_id", "outcome", "timeframe",
                    "open_odds", "high_odds", "low_odds", "close_odds",
                    "volume_shares", "midpoint",
                ],
            )
            logger.info("Flushed candles to ClickHouse", count=len(self.candle_batch))
            self.candle_batch.clear()
            self.last_flush_time = time.time()
        except Exception as e:
            logger.error("Failed to flush candles to ClickHouse", error=str(e))
            # Don't clear batch on error, will retry next time

    def check_and_flush(self) -> None:
        """Check if it's time to flush and do so."""
        current_time = time.time()
        if current_time - self.last_flush_time >= self.flush_interval:
            self._flush_candles()

    def flush_all(self) -> None:
        """Flush all remaining data."""
        self._flush_candles()

    def close(self) -> None:
        """Close ClickHouse connection."""
        self.flush_all()
        if self.client:
            self.client.close()
            logger.info("Closed ClickHouse connection")
