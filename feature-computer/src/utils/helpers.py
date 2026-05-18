"""Utility helpers for the feature computer."""

from datetime import datetime
from typing import Any, Optional


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0.0:
        return default
    return numerator / denominator


def floor_timestamp(ts: datetime, interval_seconds: int) -> datetime:
    """Floor a timestamp to the nearest interval boundary."""
    epoch = int(ts.timestamp())
    floored = (epoch // interval_seconds) * interval_seconds
    return datetime.utcfromtimestamp(floored)


def parse_outcome(raw: str) -> str:
    """Normalize outcome string to UP or DOWN."""
    raw = raw.upper().strip()
    if raw in ("UP", "YES", "1", "TRUE"):
        return "UP"
    if raw in ("DOWN", "NO", "0", "FALSE"):
        return "DOWN"
    return raw


def parse_market_timeframe(market_id: str) -> Optional[str]:
    """Extract timeframe from market ID/slug patterns like btc-updown-5m."""
    import re
    match = re.search(r"(\d+)\s*m", market_id.lower())
    if match:
        return f"{match.group(1)}m"
    match = re.search(r"(\d+)\s*h", market_id.lower())
    if match:
        return f"{match.group(1)}h"
    return None


def format_iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
