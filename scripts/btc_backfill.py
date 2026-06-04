#!/usr/bin/env python3
"""Backfill BTC 1m OHLCV candles from Kraken into ClickHouse.

Usage:
  python btc_backfill.py [--hours 48] [--ch-url http://clickhouse:8123]

Fetches historical 1m candles from Kraken OHLC API and inserts into
the polymarket.btc_prices table. Safe to run multiple times — uses
INSERT with dedup via source+timestamp check.
"""

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

try:
    import clickhouse_connect
except ImportError:
    print("Installing clickhouse-connect...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "clickhouse-connect"])
    import clickhouse_connect


KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"
PAIR = "XBTUSD"
INTERVAL = 1  # 1 minute
MAX_ROWS_PER_REQUEST = 720  # Kraken limit


def fetch_kraken_ohlc(since: int) -> list[dict]:
    """Fetch 1m OHLCV candles from Kraken. Returns list of dicts."""
    params = {"pair": PAIR, "interval": INTERVAL, "since": since}
    try:
        resp = requests.get(KRAKEN_OHLC_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        errors = data.get("error") or []
        if errors:
            print(f"  Kraken API errors: {errors}")
            return []

        result = data.get("result", {})
        pair_keys = [k for k in result.keys() if k != "last"]
        if not pair_keys:
            return []

        candles = result.get(pair_keys[0], [])
        if len(candles) < 2:
            return []

        # Last candle is incomplete (current timeframe), skip it
        parsed = []
        for c in candles[:-1]:
            parsed.append({
                "timestamp": datetime.fromtimestamp(int(float(c[0])), tz=timezone.utc),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[6]),
                "source": "kraken",
            })
        return parsed
    except Exception as e:
        print(f"  Kraken fetch error: {e}")
        return []


def insert_to_clickhouse(client, candles: list[dict]) -> int:
    """Insert candles into btc_prices, skipping duplicates."""
    if not candles:
        return 0

    # Check existing timestamps to avoid duplicates
    timestamps = [c["timestamp"].strftime("%Y-%m-%d %H:%M:%S") for c in candles]
    ts_list = ", ".join(f"'{t}'" for t in timestamps)
    existing = client.query(
        f"SELECT timestamp FROM polymarket.btc_prices "
        f"WHERE source = 'kraken' AND timestamp IN ({ts_list})"
    )
    existing_ts = set()
    for row in existing.result_rows:
        existing_ts.add(row[0].strftime("%Y-%m-%d %H:%M:%S") if hasattr(row[0], 'strftime') else str(row[0]))

    new_candles = [c for c in candles if c["timestamp"].strftime("%Y-%m-%d %H:%M:%S") not in existing_ts]
    if not new_candles:
        return 0

    columns = ["timestamp", "open", "high", "low", "close", "volume", "source", "ingested_at"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    data = []
    for c in new_candles:
        data.append([
            c["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
            c["open"], c["high"], c["low"], c["close"],
            c["volume"], c["source"], now,
        ])

    client.insert("polymarket.btc_prices", data, column_names=columns)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description="Backfill BTC prices from Kraken")
    parser.add_argument("--hours", type=int, default=48, help="Hours of history to fetch (default: 48)")
    parser.add_argument("--ch-url", default="http://clickhouse:8123", help="ClickHouse HTTP URL")
    parser.add_argument("--max-requests", type=int, default=20, help="Max API requests (rate limit safety)")
    args = parser.parse_args()

    print(f"BTC Backfill — fetching {args.hours}h of 1m candles from Kraken")
    print(f"ClickHouse: {args.ch_url}")

    # Connect to ClickHouse
    try:
        ch = clickhouse_connect.get_client(host=args.ch_url.replace("http://", "").split(":")[0],
                                            port=int(args.ch_url.split(":")[-1].rstrip("/")))
        ch.command("SELECT 1")
        print("ClickHouse connection OK")
    except Exception as e:
        print(f"ClickHouse connection failed: {e}")
        sys.exit(1)

    # Calculate start timestamp
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=args.hours)
    since_ts = int(start.timestamp())

    total_inserted = 0
    requests_made = 0

    while requests_made < args.max_requests:
        print(f"\nRequest {requests_made + 1}: fetching since {datetime.fromtimestamp(since_ts, tz=timezone.utc).isoformat()}")
        candles = fetch_kraken_ohlc(since_ts)
        requests_made += 1

        if not candles:
            print("  No more candles returned, stopping.")
            break

        first_ts = candles[0]["timestamp"].isoformat()
        last_ts = candles[-1]["timestamp"].isoformat()
        print(f"  Got {len(candles)} candles: {first_ts} → {last_ts}")

        inserted = insert_to_clickhouse(ch, candles)
        total_inserted += inserted
        print(f"  Inserted {inserted} new candles (total: {total_inserted})")

        # Move since to after the last candle
        since_ts = int(candles[-1]["timestamp"].timestamp()) + 60

        # If we've reached close to now, stop
        if candles[-1]["timestamp"] >= now - timedelta(minutes=5):
            print("  Reached current time, stopping.")
            break

        # Rate limit: Kraken allows ~1 req/sec for public endpoints
        time.sleep(1.5)

    # Verify
    result = ch.query("SELECT count(), min(timestamp), max(timestamp) FROM polymarket.btc_prices WHERE source = 'kraken'")
    if result.result_rows:
        row = result.result_rows[0]
        print(f"\n=== Backfill Complete ===")
        print(f"Total kraken candles in DB: {row[0]}")
        print(f"Date range: {row[1]} → {row[2]}")
        print(f"Inserted this run: {total_inserted}")

    ch.close()


if __name__ == "__main__":
    main()
