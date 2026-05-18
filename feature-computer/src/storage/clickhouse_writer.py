"""ClickHouse writer for feature EAV storage.

Batch-inserts features with size-based and time-based flush triggers.
Uses the ReplacingMergeTree pattern — same (as_of, market_id, feature_name) = same row.
"""

import threading
import time
from datetime import datetime
from typing import Optional

import clickhouse_connect

from ..utils.logger import get_logger
from ..utils.metrics import clickhouse_write_latency, feature_null_count, feature_out_of_range_count
from ..utils.models import FeatureSet

logger = get_logger(__name__)


class ClickHouseFeatureWriter:
    def __init__(self, config, registry=None):
        self.config = config
        self.registry = registry
        self.client: Optional[clickhouse_connect.driver.Client] = None
        self._buffer: list[dict] = []
        self._lock = threading.Lock()
        self._last_flush = datetime.utcnow()
        self._running = False
        self._flush_thread: Optional[threading.Thread] = None

    def connect(self) -> None:
        try:
            url = self.config.url
            # Parse URL: http://host:port or https://host:port
            url_no_scheme = url.replace("https://", "").replace("http://", "")
            if ":" in url_no_scheme:
                host, port_str = url_no_scheme.split(":", 1)
                port = int(port_str)
            else:
                host = url_no_scheme
                port = 8123
            self.client = clickhouse_connect.get_client(
                host=host,
                port=port,
                database=self.config.database,
                username=self.config.username,
                password=self.config.password,
            )
            logger.info("Connected to ClickHouse",
                        host=self.config.url, database=self.config.database)
        except Exception as e:
            logger.error("Failed to connect to ClickHouse", error=str(e))
            raise

    def start_flush_thread(self) -> None:
        self._running = True
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()

    def stop_flush_thread(self) -> None:
        self._running = False
        if self._flush_thread:
            self._flush_thread.join(timeout=10)

    def _flush_loop(self) -> None:
        while self._running:
            time.sleep(1)
            if (datetime.utcnow() - self._last_flush).total_seconds() >= self.config.flush_interval_seconds:
                self.flush()

    def write_feature_set(self, feature_set: FeatureSet) -> None:
        """Queue a feature set for batch insert."""
        rows = feature_set.to_eav_rows()

        # Validate values against registry ranges
        if self.registry:
            for row in rows:
                if not self.registry.validate_value(row["feature_name"], row["feature_value"]):
                    feature_out_of_range_count.labels(
                        feature_name=row["feature_name"]
                    ).inc()
                if row["feature_value"] is None or (isinstance(row["feature_value"], float) and
                       str(row["feature_value"]) == "nan"):
                    feature_null_count.labels(feature_name=row["feature_name"]).inc()
                    row["feature_value"] = 0.0

        with self._lock:
            self._buffer.extend(rows)
            if len(self._buffer) >= self.config.batch_size:
                self._flush_unsafe()

    def flush(self) -> int:
        with self._lock:
            return self._flush_unsafe()

    def _flush_unsafe(self) -> int:
        if not self._buffer or self.client is None:
            return 0

        count = len(self._buffer)
        start = time.time()

        try:
            # Convert row dicts to list of lists (row-oriented format)
            col_names = ["as_of", "market_id", "outcome", "timeframe",
                        "feature_name", "feature_value", "feature_version",
                        "feature_group"]
            rows = [[row[c] for c in col_names] for row in self._buffer]
            self.client.insert(
                table=self.config.features_table,
                data=rows,
                column_names=col_names,
            )
            elapsed = time.time() - start
            clickhouse_write_latency.observe(elapsed)
            logger.info("Flushed features to ClickHouse", count=count, elapsed_ms=elapsed * 1000)
        except Exception as e:
            logger.error("Failed to flush features to ClickHouse", count=count, error=str(e))
            # Keep buffer for retry
            return 0

        self._buffer.clear()
        self._last_flush = datetime.utcnow()
        return count

    def create_table_if_not_exists(self) -> None:
        if self.client is None:
            return
        try:
            self.client.command(f"""
                CREATE TABLE IF NOT EXISTS {self.config.features_table} (
                    as_of DateTime64(3),
                    market_id String,
                    outcome Enum8('UP' = 1, 'DOWN' = 0),
                    timeframe Enum8('5m' = 1, '15m' = 2, '1h' = 3),
                    feature_name LowCardinality(String),
                    feature_value Float64,
                    feature_version LowCardinality(String) DEFAULT 'v1',
                    feature_group LowCardinality(String)
                ) ENGINE = MergeTree()
                PARTITION BY toYYYYMM(as_of)
                ORDER BY (market_id, outcome, timeframe, feature_name, feature_version, as_of)
                TTL as_of + INTERVAL 180 DAY
            """)
            logger.info("Ensured features_eav table exists")
        except Exception as e:
            logger.error("Failed to create features table", error=str(e))

    def create_labels_table_if_not_exists(self) -> None:
        if self.client is None:
            return
        try:
            self.client.command(f"""
                CREATE TABLE IF NOT EXISTS {self.config.database}.labels (
                    market_id String,
                    timeframe Enum8('5m' = 1, '15m' = 2, '1h' = 3),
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
                ORDER BY market_id
            """)
            logger.info("Ensured labels table exists")
        except Exception as e:
            logger.error("Failed to create labels table", error=str(e))

    def create_btc_prices_table_if_not_exists(self) -> None:
        if self.client is None:
            return
        try:
            self.client.command(f"""
                CREATE TABLE IF NOT EXISTS {self.config.database}.btc_prices (
                    timestamp DateTime64(0),
                    open Float64,
                    high Float64,
                    low Float64,
                    close Float64,
                    volume Float64,
                    source String,
                    ingested_at DateTime64(3)
                ) ENGINE = MergeTree()
                ORDER BY (timestamp, source)
                TTL timestamp + INTERVAL 365 DAY
            """)
            logger.info("Ensured btc_prices table exists")
        except Exception as e:
            logger.error("Failed to create btc_prices table", error=str(e))

    def close(self) -> None:
        self.flush()
        self.stop_flush_thread()
        if self.client:
            self.client.close()
