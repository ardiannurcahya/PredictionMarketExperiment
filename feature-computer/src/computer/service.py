"""Feature Computer Service — the main streaming orchestrator.

Consumes Redis streams (market:trades, market:orderbook, market:candles),
maintains in-memory feature state per market, computes features incrementally,
publishes to Redis Hash cache, and writes to ClickHouse EAV.

Lifecycle:
  1. Load config + feature registry
  2. Connect Redis (consumer groups) + ClickHouse
  3. Restore state from checkpoint
  4. Enter main loop: consume → compute → publish → checkpoint
  5. Graceful shutdown: flush remaining, final checkpoint
"""

import json
import signal
import time
from datetime import datetime
from typing import Optional

import redis as redis_lib

from ..btc.feed import BTCFeed
from ..btc.labeler import LabelGenerator
from ..checkpoint.manager import CheckpointManager
from ..publisher.redis_cache import RedisFeatureCache
from ..registry.registry import FeatureRegistry
from ..storage.clickhouse_writer import ClickHouseFeatureWriter
from ..utils.config import FeatureComputerConfig, load_config
from ..utils.helpers import safe_float, parse_outcome, parse_market_timeframe
from ..utils.logger import get_logger, setup_logging
from ..utils.metrics import (
    service_info, service_uptime, active_states, state_age_seconds,
    messages_processed, feature_compute_count, feature_compute_latency,
    redis_pending_entries, redis_consumer_lag, get_metrics, get_metrics_content_type,
)
from ..utils.models import (
    TradeEvent, OrderbookEvent, CandleEvent, ComputedFeature, FeatureSet
)
from .features import compute_feature
from .state import StateManager

logger = get_logger(__name__)


class FeatureComputer:
    def __init__(self, config: Optional[FeatureComputerConfig] = None,
                 registry_path: Optional[str] = None):
        self.config = config or load_config()
        self.registry = FeatureRegistry(registry_path)
        self.running = False

        # State management
        self.state_manager = StateManager(
            stale_timeout_seconds=self.config.computation.stale_state_timeout_seconds
        )

        # I/O components (initialized in start())
        self.redis: Optional[redis_lib.Redis] = None
        self.feature_cache: Optional[RedisFeatureCache] = None
        self.checkpoint_mgr: Optional[CheckpointManager] = None
        self.clickhouse_writer: Optional[ClickHouseFeatureWriter] = None
        self.btc_feed: Optional[BTCFeed] = None
        self.label_generator: Optional[LabelGenerator] = None

        # BTC data cache for feature computation
        self._btc_data: Optional[dict] = None
        self._btc_returns: list[float] = []

        # Timing
        self._last_checkpoint = time.time()
        self._last_metrics_log = time.time()
        self._start_time: Optional[datetime] = None

        # Track active markets for cache cleanup
        self._active_market_ids: set[str] = set()

    def start(self) -> None:
        logger.info("Starting Feature Computer", registry_features=len(self.registry),
                    registry_version=self.registry.version)
        self._start_time = datetime.utcnow()

        # Connect I/O
        self._setup_redis()
        self._setup_clickhouse()
        self._setup_btc_feed()

        # Initialize caches and checkpointing
        self.feature_cache = RedisFeatureCache(
            self.redis, prefix=self.config.redis.feature_cache_prefix,
            ttl_seconds=self.config.redis.feature_cache_ttl_seconds
        )
        self.checkpoint_mgr = CheckpointManager(self.redis, self.config.redis.checkpoint_stream)
        self.label_generator = LabelGenerator(self.config.labeling, self.clickhouse_writer.client)

        # Restore state from checkpoint
        self._restore_from_checkpoint()

        # Start ClickHouse flush thread
        self.clickhouse_writer.start_flush_thread()

        # Signal handlers (main thread only)
        try:
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGTERM, self._signal_handler)
        except ValueError:
            pass  # Not running in main thread

        # Set service info
        service_info.info({
            "version": "0.1.0",
            "registry_version": str(self.registry.version),
            "port": str(self.config.monitoring.metrics_port),
        })

        self.running = True
        logger.info("Feature Computer started, entering main loop")

        try:
            self._run()
        except Exception as e:
            logger.error("Feature Computer failed", error=str(e))
            raise
        finally:
            self.stop()

    def stop(self) -> None:
        logger.info("Stopping Feature Computer...")
        self.running = False

        # Final checkpoint
        self._checkpoint()

        # Flush remaining features
        remaining = self.clickhouse_writer.flush()
        logger.info("Flushed remaining features on shutdown", count=remaining)

        # Close connections
        self.clickhouse_writer.close()
        if self.btc_feed:
            self.btc_feed.close()
        if self.redis:
            self.redis.close()

        logger.info("Feature Computer stopped",
                    uptime_seconds=(datetime.utcnow() - self._start_time).total_seconds()
                    if self._start_time else 0)

    def _setup_redis(self) -> None:
        try:
            self.redis = redis_lib.from_url(
                self.config.redis.url,
                decode_responses=True,
            )
            self.redis.ping()

            # Create consumer groups for all streams
            streams = [
                self.config.redis.streams["trades"],
                self.config.redis.streams["orderbook"],
                self.config.redis.streams["candles"],
            ]
            for stream_name in streams:
                try:
                    self.redis.xgroup_create(
                        stream_name,
                        self.config.redis.consumer_group,
                        id="0",
                        mkstream=True,
                    )
                except redis_lib.exceptions.ResponseError as e:
                    if "BUSYGROUP" not in str(e):
                        logger.warning("Failed to create consumer group",
                                       stream=stream_name, error=str(e))

            logger.info("Connected to Redis", url=self.config.redis.url)
        except Exception as e:
            logger.error("Failed to connect to Redis", error=str(e))
            raise

    def _setup_clickhouse(self) -> None:
        self.clickhouse_writer = ClickHouseFeatureWriter(
            self.config.clickhouse, self.registry
        )
        self.clickhouse_writer.connect()
        self.clickhouse_writer.create_table_if_not_exists()
        self.clickhouse_writer.create_labels_table_if_not_exists()
        self.clickhouse_writer.create_btc_prices_table_if_not_exists()

    def _setup_btc_feed(self) -> None:
        if self.config.btc.enabled:
            self.btc_feed = BTCFeed(
                self.config.btc,
                redis_client=self.redis,
                clickhouse_client=self.clickhouse_writer.client,
            )

    def _restore_from_checkpoint(self) -> None:
        states = self.checkpoint_mgr.load_latest()
        if states:
            count = self.state_manager.restore_all(states)
            logger.info("Restored from checkpoint", states_restored=count)
        else:
            logger.info("No checkpoint found, starting fresh")

    def _run(self) -> None:
        last_btc_poll = time.time()
        last_label_run = time.time()

        while self.running:
            try:
                # Periodic BTC feed poll
                if (self.btc_feed and
                        time.time() - last_btc_poll >= self.config.btc.poll_interval_seconds):
                    self._btc_data = self.btc_feed.poll()
                    self._btc_returns = self.btc_feed.get_returns_history()
                    last_btc_poll = time.time()

                # Periodic label generation
                if (self.config.labeling.enabled and
                        time.time() - last_label_run >= self.config.labeling.poll_interval_seconds):
                    labels = self.label_generator.run()
                    last_label_run = time.time()

                # Read from Redis streams
                streams = {
                    self.config.redis.streams["trades"]: ">",
                    self.config.redis.streams["orderbook"]: ">",
                    self.config.redis.streams["candles"]: ">",
                }

                messages = self.redis.xreadgroup(
                    groupname=self.config.redis.consumer_group,
                    consumername=self.config.redis.consumer_name,
                    streams=streams,
                    count=self.config.computation.stream_batch_size,
                    block=self.config.computation.stream_block_ms,
                )

                if not messages:
                    self._periodic_tasks()
                    continue

                # Process batch
                msg_count = sum(len(msgs) for _, msgs in messages)
                for stream_name, stream_messages in messages:
                    for message_id, message_data in stream_messages:
                        self._process_message(stream_name, message_data)
                        self.redis.xack(
                            stream_name,
                            self.config.redis.consumer_group,
                            message_id,
                        )

                # Periodic tasks after batch
                self._periodic_tasks()

            except redis_lib.exceptions.ConnectionError as e:
                logger.error("Redis connection error", error=str(e))
                time.sleep(5)
                self._setup_redis()
            except redis_lib.exceptions.ResponseError as e:
                if "NOGROUP" in str(e):
                    logger.warning("Consumer group missing, recreating...")
                    self._setup_redis()
                    time.sleep(1)
                else:
                    logger.error("Redis response error", error=str(e))
                    time.sleep(1)
            except Exception as e:
                logger.error("Error in main loop", error=str(e))
                time.sleep(1)

    def _process_message(self, stream_name: str, data: dict) -> None:
        try:
            if stream_name == self.config.redis.streams["trades"]:
                self._process_trade(data)
            elif stream_name == self.config.redis.streams["orderbook"]:
                self._process_orderbook(data)
            elif stream_name == self.config.redis.streams["candles"]:
                self._process_candle(data)
        except Exception as e:
            logger.error("Failed to process message", stream=stream_name, error=str(e))

    def _process_trade(self, data: dict) -> None:
        market_id = str(data.get("market_id", ""))
        outcome = parse_outcome(str(data.get("outcome", "UP")))
        timeframe = parse_market_timeframe(market_id) or "5m"
        now = datetime.utcnow()

        state = self.state_manager.get_or_create(market_id, outcome, timeframe)
        state.update_trade(
            price=safe_float(data.get("price"), 0.5),
            size=safe_float(data.get("size"), 0.0),
            side=str(data.get("side", "BUY")),
            ts=now,
        )
        self._active_market_ids.add(market_id)

        self._compute_and_publish(state, now)
        messages_processed.labels(stream="trades", type="trade").inc()

    def _process_orderbook(self, data: dict) -> None:
        market_id = str(data.get("market_id", ""))
        outcome = parse_outcome(str(data.get("outcome", "UP")))
        timeframe = parse_market_timeframe(market_id) or "5m"
        now = datetime.utcnow()

        midpoint = safe_float(data.get("midpoint"), 0.5)
        best_bid = safe_float(data.get("best_bid"), 0.5)
        best_ask = safe_float(data.get("best_ask"), 0.5)
        bid_size = safe_float(data.get("bid_size"), 0.0)
        ask_size = safe_float(data.get("ask_size"), 0.0)
        spread = safe_float(data.get("spread"), best_ask - best_bid if best_ask > best_bid else 0.0)

        state = self.state_manager.get_or_create(market_id, outcome, timeframe)
        state.update_midpoint(midpoint, now)
        state.update_orderbook(best_bid, best_ask, bid_size, ask_size, spread, now)
        self._active_market_ids.add(market_id)

        self._compute_and_publish(state, now)
        messages_processed.labels(stream="orderbook", type="orderbook").inc()

    def _process_candle(self, data: dict) -> None:
        market_id = str(data.get("market_id", ""))
        outcome = parse_outcome(str(data.get("outcome", "UP")))
        timeframe = str(data.get("timeframe", "5m"))
        now = datetime.utcnow()

        midpoint = safe_float(data.get("midpoint"), safe_float(data.get("close_odds"), 0.5))

        state = self.state_manager.get_or_create(market_id, outcome, timeframe)
        state.update_midpoint(midpoint, now)
        self._active_market_ids.add(market_id)

        self._compute_and_publish(state, now)
        messages_processed.labels(stream="candles", type="candle").inc()

    def _compute_and_publish(self, state, now: datetime) -> None:
        """Compute all features for a market state and publish to cache + queue for ClickHouse."""
        feature_set = FeatureSet(
            market_id=state.market_id,
            outcome=state.outcome,
            timeframe=state.timeframe,
            as_of=now,
        )

        # Get counterpart state (opposite outcome) for cross-market features
        counterpart_outcome = "DOWN" if state.outcome == "UP" else "UP"
        counterpart = self.state_manager.get(state.market_id, counterpart_outcome, state.timeframe)

        # Prepare BTC context for BTC-dependent features
        btc_context = None
        if self._btc_data:
            btc_context = {
                "close": self._btc_data.get("close", 0.0),
                "returns": self._btc_returns or [],
            }
            # For momentum features, we need the previous close too
            if len(self._btc_returns) >= 1 and self._btc_data:
                prev_close = self._btc_data.get("close", 0.0) / (1 + self._btc_returns[-1]) if self._btc_returns[-1] != -1 else self._btc_data.get("close", 0.0)
                btc_context["close_prev"] = prev_close

        # Compute features in registry order
        for feature_name in self.registry.computation_order:
            start = time.time()
            try:
                value = compute_feature(
                    feature_name, state, self.registry, now,
                    btc_data=btc_context,
                    counterpart_state=counterpart,
                )

                feat_def = self.registry.get(feature_name)
                feature_set.features[feature_name] = ComputedFeature(
                    name=feature_name,
                    value=value,
                    version=feat_def.version,
                    group=feat_def.group,
                    as_of=now,
                )

                elapsed = time.time() - start
                feature_compute_count.labels(
                    feature_name=feature_name, timeframe=state.timeframe
                ).inc()
                feature_compute_latency.labels(feature_group=feat_def.group).observe(elapsed)

            except Exception as e:
                logger.error("Feature computation failed",
                             feature=feature_name, error=str(e))

        # Publish to Redis cache (online path)
        if self.feature_cache:
            self.feature_cache.put(feature_set)

        # Queue for ClickHouse (offline path)
        self.clickhouse_writer.write_feature_set(feature_set)

    def _periodic_tasks(self) -> None:
        now = time.time()

        # Checkpoint
        if now - self._last_checkpoint >= self.config.computation.checkpoint_interval_seconds:
            self._checkpoint()
            self._last_checkpoint = now

        # Metrics log
        if now - self._last_metrics_log >= self.config.computation.metrics_log_interval_seconds:
            self._log_metrics()
            self._last_metrics_log = now

        # Update service uptime
        if self._start_time:
            service_uptime.set((datetime.utcnow() - self._start_time).total_seconds())

        # Clean stale states
        removed = self.state_manager.clean_stale()
        if removed > 0:
            logger.info("Cleaned stale states", count=removed)

        # Update state metrics
        active_states.set(self.state_manager.active_count)
        state_age_seconds.set(self.state_manager.get_oldest_age_seconds())

        # Update Redis consumer metrics
        self._update_redis_metrics()

    def _checkpoint(self) -> None:
        states = self.state_manager.checkpoint_all()
        success = self.checkpoint_mgr.save(states)
        if success:
            logger.debug("Checkpoint saved", states=len(states))

    def _update_redis_metrics(self) -> None:
        if self.redis is None:
            return
        try:
            for stream_name in [
                self.config.redis.streams["trades"],
                self.config.redis.streams["orderbook"],
                self.config.redis.streams["candles"],
            ]:
                short_name = stream_name.split(":")[-1]
                # Get pending entries
                pending = self.redis.xpending(
                    stream_name, self.config.redis.consumer_group
                )
                redis_pending_entries.labels(stream=short_name).set(
                    pending.get("pending", 0)
                )

                # Approximate lag: time since last processed message
                try:
                    info = self.redis.xinfo_groups(stream_name)
                    for group in info:
                        if group.get("name") == self.config.redis.consumer_group:
                            lag = group.get("lag", 0)
                            redis_consumer_lag.labels(stream=short_name).set(lag)
                except Exception:
                    pass
        except Exception:
            pass

    def _log_metrics(self) -> None:
        uptime = (datetime.utcnow() - self._start_time).total_seconds() if self._start_time else 0
        logger.info(
            "Feature Computer Status",
            uptime_seconds=round(uptime),
            active_states=self.state_manager.active_count,
            registry_features=len(self.registry),
            checkpoint_lag=self.checkpoint_mgr.get_lag_seconds() if self.checkpoint_mgr else -1,
        )

    def _signal_handler(self, signum, frame) -> None:
        logger.info("Received shutdown signal", signal=signum)
        self.running = False

    def get_health(self) -> dict:
        return {
            "status": "healthy" if self.running else "stopped",
            "uptime_seconds": (datetime.utcnow() - self._start_time).total_seconds()
            if self._start_time else 0,
            "active_states": self.state_manager.active_count,
            "redis_connected": self.redis is not None,
            "clickhouse_connected": self.clickhouse_writer is not None and self.clickhouse_writer.client is not None,
            "registry_features": len(self.registry),
            "registry_version": self.registry.version,
        }
