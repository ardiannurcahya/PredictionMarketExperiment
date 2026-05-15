"""Helper functions for candle engine."""

from datetime import datetime, timedelta
from typing import Optional


def floor_timestamp(dt: datetime, interval_seconds: int) -> datetime:
    """Floor timestamp to interval boundary."""
    epoch = datetime(2024, 1, 1)  # Use a fixed epoch for consistency
    seconds_since_epoch = (dt - epoch).total_seconds()
    floored_seconds = (seconds_since_epoch // interval_seconds) * interval_seconds
    return epoch + timedelta(seconds=floored_seconds)


def get_candle_end_time(start_time: datetime, interval_seconds: int) -> datetime:
    """Get candle end time from start time."""
    return start_time + timedelta(seconds=interval_seconds)


def is_candle_complete(
    candle_time: datetime,
    interval_seconds: int,
    current_time: Optional[datetime] = None,
) -> bool:
    """Check if a candle period is complete."""
    if current_time is None:
        current_time = datetime.utcnow()
    
    candle_end = get_candle_end_time(candle_time, interval_seconds)
    return current_time >= candle_end


def parse_market_timeframe(market_id: str) -> Optional[str]:
    """Extract timeframe from market ID."""
    market_id_lower = market_id.lower()
    
    if "5m" in market_id_lower or "5min" in market_id_lower:
        return "5m"
    elif "15m" in market_id_lower or "15min" in market_id_lower:
        return "15m"
    elif "1h" in market_id_lower or "1hour" in market_id_lower:
        return "1h"
    
    return None


def safe_float(value: any, default: float = 0.0) -> float:
    """Safely convert value to float."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int(value: any, default: int = 0) -> int:
    """Safely convert value to int."""
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default
