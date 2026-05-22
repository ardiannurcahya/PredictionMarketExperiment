"""Prometheus metrics for the feature computer."""

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Info,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

_registry = CollectorRegistry()


# Data quality metrics
feature_compute_count = Counter(
    "feature_compute_total",
    "Total features computed",
    ["feature_name", "timeframe"],
    registry=_registry,
)

feature_null_count = Counter(
    "feature_null_total",
    "Features that returned None/NaN",
    ["feature_name"],
    registry=_registry,
)

feature_out_of_range_count = Counter(
    "feature_out_of_range_total",
    "Features outside valid range",
    ["feature_name"],
    registry=_registry,
)

# Pipeline metrics
messages_processed = Counter(
    "feature_messages_processed_total",
    "Total messages processed",
    ["stream", "type"],
    registry=_registry,
)

feature_compute_latency = Histogram(
    "feature_compute_latency_seconds",
    "Feature computation latency",
    ["feature_group"],
    buckets=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1],
    registry=_registry,
)

clickhouse_write_latency = Histogram(
    "feature_clickhouse_write_latency_seconds",
    "ClickHouse write latency",
    buckets=[0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
    registry=_registry,
)

# State metrics
active_states = Gauge(
    "feature_active_states",
    "Number of active market states in memory",
    registry=_registry,
)

state_age_seconds = Gauge(
    "feature_state_age_seconds",
    "Age of oldest active state",
    registry=_registry,
)

# Redis metrics
redis_pending_entries = Gauge(
    "feature_redis_pending_entries",
    "Pending entries in Redis consumer group",
    ["stream"],
    registry=_registry,
)

redis_consumer_lag = Gauge(
    "feature_redis_consumer_lag_seconds",
    "Consumer lag behind stream head",
    ["stream"],
    registry=_registry,
)

# BTC feed metrics
btc_feed_latency_seconds = Gauge(
    "btc_feed_latency_seconds",
    "Staleness of BTC price data",
    registry=_registry,
)

btc_feed_gaps = Counter(
    "btc_feed_gaps_total",
    "Gaps detected in BTC feed",
    registry=_registry,
)

# Label metrics
labels_generated = Counter(
    "labels_generated_total",
    "Total labels generated",
    ["timeframe"],
    registry=_registry,
)

label_generation_lag = Histogram(
    "label_generation_lag_seconds",
    "Time between resolution and label generation",
    ["timeframe"],
    buckets=[1, 5, 10, 30, 60, 300, 600],
    registry=_registry,
)

label_stale_count = Counter(
    "label_stale_total",
    "Labels that were updated after initial generation",
    registry=_registry,
)

# Checkpoint metrics
checkpoint_last_timestamp = Gauge(
    "feature_checkpoint_last_timestamp_seconds",
    "Unix timestamp of last checkpoint",
    registry=_registry,
)

# Feature drift metrics (for SPC)
feature_current_mean = Gauge(
    "feature_current_mean",
    "Current 60-minute rolling mean of feature value",
    ["feature_name", "timeframe"],
    registry=_registry,
)

feature_baseline_mean = Gauge(
    "feature_baseline_mean",
    "7-day baseline mean of feature value",
    ["feature_name", "timeframe"],
    registry=_registry,
)

# Service info
service_info = Info(
    "feature_computer",
    "Feature computer service info",
    registry=_registry,
)

# Uptime
service_uptime = Gauge(
    "feature_computer_uptime_seconds",
    "Service uptime in seconds",
    registry=_registry,
)

# Online/offline parity check
online_offline_discrepancy = Counter(
    "feature_online_offline_discrepancy_total",
    "Discrepancies between online and batch feature values",
    ["feature_name"],
    registry=_registry,
)


def get_metrics() -> bytes:
    return generate_latest(_registry)


def get_metrics_content_type() -> str:
    return CONTENT_TYPE_LATEST
