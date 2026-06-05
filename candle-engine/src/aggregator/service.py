"""Main candle aggregator service."""

import signal
import sys
import time
from datetime import datetime, timezone
from typing import Optional

import redis

from ..generator.midprice import MidpriceCalculator
from ..generator.ohlcv import OHLCVGenerator
from ..tracker.state import MarketStateTracker
from ..utils.config import CandleConfig, load_config
from ..utils.helpers import safe_float
from ..utils.logger import get_logger, setup_logging
from ..utils.models import OrderbookEvent, TradeEvent
from ..writer.clickhouse import ClickHouseWriter

logger = get_logger(__name__)


class CandleAggregator:
    """Main candle aggregation service."""

    def __init__(self, config: Optional[CandleConfig] = None) -> None:
        self.config = config or load_config()
        self.running = False
        
        # Initialize components
        self.redis_client: Optional[redis.Redis] = None
        self.ohlcv_generator = OHLCVGenerator(self.config)
        self.midprice_calculator = MidpriceCalculator()
        self.market_tracker = MarketStateTracker(self.config)
        self.clickhouse_writer = ClickHouseWriter(self.config)
        
        # Metrics
        self.metrics = {
            "trades_processed": 0,
            "orderbooks_processed": 0,
            "candles_generated": 0,
            "errors": 0,
            "start_time": None,
        }
        self.last_active_publish_time = 0.0

    def start(self) -> None:
        """Start the candle aggregator."""
        logger.info("Starting Candle Aggregator...")
        self.metrics["start_time"] = datetime.utcnow()
        
        # Setup Redis connection
        self._setup_redis()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.running = True
        
        # Start main loop
        try:
            self._run()
        except Exception as e:
            logger.error("Candle aggregator failed", error=str(e))
            raise
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the candle aggregator."""
        logger.info("Stopping Candle Aggregator...")
        self.running = False
        
        # Flush remaining candles
        remaining_candles = self.ohlcv_generator.flush_all()
        if remaining_candles:
            self._publish_candles(remaining_candles)
            self.clickhouse_writer.write_candles(remaining_candles)
            self.clickhouse_writer.flush_all()
        
        # Close connections
        if self.redis_client:
            self.redis_client.close()
        
        self.clickhouse_writer.close()
        
        # Log final metrics
        self._log_metrics()
        
        logger.info("Candle Aggregator stopped")

    def _setup_redis(self) -> None:
        """Setup Redis connection."""
        try:
            self.redis_client = redis.from_url(
                self.config.redis.url,
                decode_responses=True,
            )
            self.redis_client.ping()
            logger.info("Connected to Redis", url=self.config.redis.url)
            self._create_consumer_groups()
        except Exception as e:
            logger.error("Failed to connect to Redis", error=str(e))
            raise

    def _create_consumer_groups(self) -> None:
        """Create consumer groups for all streams."""
        for stream_name in self.config.redis.streams.values():
            try:
                self.redis_client.xgroup_create(
                    stream_name,
                    self.config.redis.consumer_group,
                    id="0",
                    mkstream=True,
                )
            except redis.exceptions.ResponseError as e:
                if "BUSYGROUP" not in str(e):
                    logger.warning("Failed to create consumer group",
                                   stream=stream_name, error=str(e))

    def _run(self) -> None:
        """Main processing loop."""
        logger.info("Starting main processing loop...")
        
        streams = [
            self.config.redis.streams["trades"],
            self.config.redis.streams["orderbook"],
        ]
        
        while self.running:
            try:
                # Read from Redis streams
                messages = self.redis_client.xreadgroup(
                    groupname=self.config.redis.consumer_group,
                    consumername=self.config.redis.consumer_name,
                    streams={s: ">" for s in streams},
                    count=100,
                    block=5000,  # 5 seconds
                )
                
                if not messages:
                    # Check for stale candles
                    self._check_stale_candles()
                    # Check if we need to flush to ClickHouse
                    self.clickhouse_writer.check_and_flush()
                    
                    # Periodically publish active/in-progress candles (Option A)
                    import time as time_lib
                    if time_lib.time() - self.last_active_publish_time >= 10:
                        self.last_active_publish_time = time_lib.time()
                        active_candles = list(self.ohlcv_generator.active_candles.values())
                        if active_candles:
                            logger.info("Publishing active/in-progress candles (idle)", count=len(active_candles))
                            self._publish_candles(active_candles)
                    continue
                
                msg_count = sum(len(msgs) for _, msgs in messages)
                logger.info("Processing batch", count=msg_count)
                
                # Process messages
                for stream_name, stream_messages in messages:
                    for message_id, message_data in stream_messages:
                        self._process_message(stream_name, message_data, message_id)
                        # Acknowledge message
                        self.redis_client.xack(
                            stream_name,
                            self.config.redis.consumer_group,
                            message_id,
                        )
                
                # Check for stale candles
                completed_candles = self._check_stale_candles()
                
                # Write completed candles
                if completed_candles:
                    logger.info("Writing completed candles", count=len(completed_candles))
                    self._publish_candles(completed_candles)
                    self.clickhouse_writer.write_candles(completed_candles)
                    self.metrics["candles_generated"] += len(completed_candles)
                
                # Check if we need to flush to ClickHouse
                self.clickhouse_writer.check_and_flush()
                
                # Periodically publish active/in-progress candles (Option A)
                import time as time_lib
                if time_lib.time() - self.last_active_publish_time >= 10:
                    self.last_active_publish_time = time_lib.time()
                    active_candles = list(self.ohlcv_generator.active_candles.values())
                    if active_candles:
                        logger.info("Publishing active/in-progress candles", count=len(active_candles))
                        self._publish_candles(active_candles)
                
            except redis.exceptions.ConnectionError as e:
                logger.error("Redis connection error", error=str(e))
                time.sleep(5)
                self._setup_redis()
            except redis.exceptions.ResponseError as e:
                if "NOGROUP" in str(e):
                    logger.warning("Consumer group missing, recreating...")
                    self._create_consumer_groups()
                    time.sleep(1)
                else:
                    logger.error("Redis response error", error=str(e))
                    self.metrics["errors"] += 1
                    time.sleep(1)
            except Exception as e:
                logger.error("Error in main loop", error=str(e))
                self.metrics["errors"] += 1
                time.sleep(1)

    def _process_message(self, stream_name: str, message_data: dict, message_id: str | None = None) -> None:
        """Process a single message from Redis stream."""
        try:
            if stream_name == self.config.redis.streams["trades"]:
                self._process_trade(message_data, message_id)
            elif stream_name == self.config.redis.streams["orderbook"]:
                self._process_orderbook(message_data, message_id)
        except Exception as e:
            logger.error(
                "Failed to process message",
                stream=stream_name,
                error=str(e),
                message=message_data,
            )
            self.metrics["errors"] += 1

    def _process_trade(self, data: dict, message_id: str | None = None) -> None:
        """Process a trade event."""
        trade = TradeEvent(
            market_id=str(data.get("market_id", "")),
            outcome=str(data.get("outcome", "")),
            price=safe_float(data.get("price")),
            size=safe_float(data.get("size")),
            side=str(data.get("side", "")),
            trade_id=str(data.get("trade_id", "")),
            timestamp=self._event_timestamp(data, message_id),
        )
        
        # Update OHLCV generator
        completed_candles = self.ohlcv_generator.process_trade(trade)
        
        # Update market tracker
        self.market_tracker.update_from_trade(trade)
        
        # Update midprice calculator (from trade price)
        # Note: midpoint from trades is less accurate than from orderbook
        
        # Write completed candles
        if completed_candles:
            self._publish_candles(completed_candles)
            self.clickhouse_writer.write_candles(completed_candles)
            self.metrics["candles_generated"] += len(completed_candles)
        else:
            # Publish active/in-progress candles immediately for real-time tracking
            active_for_market = [
                c for c in self.ohlcv_generator.active_candles.values()
                if c.market_id == trade.market_id and c.outcome == trade.outcome
            ]
            if active_for_market:
                self._publish_candles(active_for_market)

        self.metrics["trades_processed"] += 1

    def _process_orderbook(self, data: dict, message_id: str | None = None) -> None:
        """Process an orderbook event."""
        orderbook = OrderbookEvent(
            market_id=str(data.get("market_id", "")),
            outcome=str(data.get("outcome", "")),
            best_bid=safe_float(data.get("best_bid")),
            best_ask=safe_float(data.get("best_ask")),
            bid_size=safe_float(data.get("bid_size")),
            ask_size=safe_float(data.get("ask_size")),
            midpoint=safe_float(data.get("midpoint")),
            spread=safe_float(data.get("spread")),
            timestamp=self._event_timestamp(data, message_id),
        )
        
        # Update OHLCV generator
        completed_candles = self.ohlcv_generator.process_orderbook(orderbook)
        
        # Update midprice calculator
        midprice_data = self.midprice_calculator.calculate(orderbook)
        
        # Update market tracker
        self.market_tracker.update_from_orderbook(orderbook)
        
        # Write completed candles
        if completed_candles:
            self._publish_candles(completed_candles)
            self.clickhouse_writer.write_candles(completed_candles)
            self.metrics["candles_generated"] += len(completed_candles)
        else:
            # Publish active/in-progress candles immediately for real-time tracking
            active_for_market = [
                c for c in self.ohlcv_generator.active_candles.values()
                if c.market_id == orderbook.market_id and c.outcome == orderbook.outcome
            ]
            if active_for_market:
                self._publish_candles(active_for_market)

        self.metrics["orderbooks_processed"] += 1

    @staticmethod
    def _event_timestamp(data: dict, message_id: str | None = None) -> datetime:
        """Use producer event time, falling back to Redis stream ID time."""
        for key in ("timestamp", "event_time", "published_at"):
            raw = data.get(key)
            if raw in (None, ""):
                continue
            try:
                if isinstance(raw, (int, float)):
                    value = float(raw)
                    if value > 10_000_000_000:
                        value /= 1000.0
                    return datetime.utcfromtimestamp(value)
                text = str(raw).replace("Z", "+00:00")
                parsed = datetime.fromisoformat(text)
                if parsed.tzinfo is not None:
                    parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                return parsed
            except (TypeError, ValueError, OSError):
                continue

        if message_id:
            try:
                millis = int(str(message_id).split("-", 1)[0])
                return datetime.utcfromtimestamp(millis / 1000.0)
            except (TypeError, ValueError, OSError):
                pass

        return datetime.utcnow()

    def _check_stale_candles(self) -> list:
        """Check for and complete stale candles."""
        return self.ohlcv_generator.check_stale_candles()

    def _publish_candles(self, candles: list) -> None:
        """Publish completed candles to Redis for downstream consumers."""
        if not candles or not self.redis_client:
            return
        if not self.config.aggregation.publish_realtime:
            return

        stream_name = self.config.redis.streams["candles"]
        try:
            pipe = self.redis_client.pipeline()
            for candle in candles:
                pipe.xadd(
                    stream_name,
                    {
                        "timestamp": candle.timestamp.isoformat(),
                        "market_id": candle.market_id,
                        "outcome": candle.outcome,
                        "timeframe": candle.timeframe,
                        "open_odds": str(candle.open_odds),
                        "high_odds": str(candle.high_odds),
                        "low_odds": str(candle.low_odds),
                        "close_odds": str(candle.close_odds),
                        "volume_shares": str(candle.volume_shares),
                        "midpoint": str(candle.midpoint),
                        "is_complete": str(getattr(candle, "is_complete", True)).lower(),
                    },
                    maxlen=10000,
                )
            pipe.execute()
        except Exception as e:
            logger.error("Failed to publish candles", error=str(e), count=len(candles))

    def _signal_handler(self, signum, frame) -> None:
        """Handle shutdown signals."""
        logger.info("Received shutdown signal", signal=signum)
        self.running = False

    def _log_metrics(self) -> None:
        """Log processing metrics."""
        if self.metrics["start_time"]:
            duration = (datetime.utcnow() - self.metrics["start_time"]).total_seconds()
        else:
            duration = 0
        
        logger.info(
            "Candle Aggregator Metrics",
            duration_seconds=duration,
            trades_processed=self.metrics["trades_processed"],
            orderbooks_processed=self.metrics["orderbooks_processed"],
            candles_generated=self.metrics["candles_generated"],
            errors=self.metrics["errors"],
            active_candles=self.ohlcv_generator.get_active_candle_count(),
        )

    def get_metrics(self) -> dict:
        """Get current metrics."""
        return {
            **self.metrics,
            "active_candles": self.ohlcv_generator.get_active_candle_count(),
            "uptime_seconds": (
                (datetime.utcnow() - self.metrics["start_time"]).total_seconds()
                if self.metrics["start_time"]
                else 0
            ),
        }


def main() -> None:
    """Main entry point."""
    setup_logging(level="info", format="json")
    
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    config = load_config(config_path)
    
    aggregator = CandleAggregator(config)
    aggregator.start()


if __name__ == "__main__":
    main()
