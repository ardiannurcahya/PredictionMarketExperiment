"""Label generator — generates binary labels from BTC price data and market resolutions.

Labels are ONLY generated after market resolution is confirmed by the oracle.
Labels are stored in ClickHouse with ReplacingMergeTree for correction support.
"""

from datetime import datetime, timezone, timedelta
from typing import Optional

from ..utils.logger import get_logger
from ..utils.metrics import labels_generated, label_generation_lag, label_stale_count

logger = get_logger(__name__)


class LabelGenerator:
    def __init__(self, config, clickhouse_client=None):
        self.config = config
        self.ch = clickhouse_client
        self._generated_market_ids: set = set()

    def run(self) -> int:
        """Generate labels for newly resolved markets. Returns count of labels generated."""
        if self.ch is None:
            logger.warning("No ClickHouse client, skipping label generation")
            return 0

        try:
            newly_resolved = self._fetch_newly_resolved()
        except Exception as e:
            logger.error("Failed to fetch newly resolved markets", error=str(e))
            return 0

        count = 0
        for resolution in newly_resolved:
            try:
                label = self._generate_label(resolution)
                if label is not None:
                    self._write_label(label)
                    count += 1
            except Exception as e:
                logger.error("Failed to generate label",
                             market_id=resolution.get("market_id"), error=str(e))

        if count == 0 and newly_resolved:
            logger.info("No labels generated — BTC price data may not cover resolution timestamps yet",
                       candidates=len(newly_resolved))

        return count

    def _fetch_newly_resolved(self) -> list[dict]:
        """Fetch market resolutions that need labels."""
        query = f"""
        SELECT
            market_id,
            winner,
            series_slug,
            resolved_at
        FROM market_resolutions
        WHERE resolved_at IS NOT NULL
          AND (
              market_id,
              if(
                  match(lower(series_slug), '(\\\\d+)m'),
                  concat(extract(lower(series_slug), '(\\\\d+)m'), 'm'),
                  '5m'
              )
          ) NOT IN (
              SELECT market_id, toString(timeframe)
              FROM {self.config.labels_table}
          )
        ORDER BY resolved_at DESC
        LIMIT 50
        """
        result = self.ch.query(query)
        return [
            {
                "market_id": row[0],
                "winner": row[1],
                "series_slug": row[2],
                "resolved_at": row[3],
            }
            for row in result.result_rows
        ]

    def _generate_label(self, resolution: dict) -> Optional[dict]:
        market_id = resolution["market_id"]
        resolved_at_str = str(resolution["resolved_at"])

        if isinstance(resolution["resolved_at"], datetime):
            resolved_at = resolution["resolved_at"]
        else:
            try:
                resolved_at = datetime.fromisoformat(resolved_at_str.replace("Z", "+00:00"))
                if resolved_at.tzinfo is not None:
                    resolved_at = resolved_at.replace(tzinfo=None)
            except ValueError:
                resolved_at = datetime.utcnow()

        # Determine timeframe from series_slug or market_id
        timeframe = self._extract_timeframe(resolution.get("series_slug", ""))
        market_duration_min = {"5m": 5, "15m": 15}.get(timeframe, 5)
        market_start_est, market_end_est = self._derive_market_window(
            resolution=resolution,
            resolved_at=resolved_at,
            timeframe=timeframe,
            duration_minutes=market_duration_min,
        )

        # Get BTC prices at market start and resolution
        btc_open = self._get_btc_price(market_start_est)
        btc_close = self._get_btc_price(market_end_est)

        if btc_open is None or btc_close is None:
            logger.warning("Missing BTC price for label",
                           market_id=market_id,
                           btc_open=btc_open is not None,
                           btc_close=btc_close is not None)
            return None

        winner = str(resolution.get("winner", "")).upper()
        if winner in ("UP", "DOWN"):
            label = 1 if winner == "UP" else 0
        else:
            logger.warning(
                "Resolution winner missing or unexpected, falling back to BTC price label",
                market_id=market_id,
                winner=winner,
            )
            label = 1 if btc_close > btc_open else 0

        oracle_delay = max(
            int((resolved_at - market_end_est).total_seconds()),
            0
        )

        now = datetime.utcnow()
        label_lag = (now - resolved_at).total_seconds()
        label_generation_lag.labels(timeframe=timeframe).observe(label_lag)
        labels_generated.labels(timeframe=timeframe).inc()

        logger.info("Label generated",
                    market_id=market_id,
                    timeframe=timeframe,
                    label=label,
                    winner=winner,
                    btc_open=btc_open,
                    btc_close=btc_close)

        return {
            "market_id": market_id,
            "timeframe": timeframe,
            "market_start": market_start_est,
            "market_end": market_end_est,
            "btc_price_open": btc_open,
            "btc_price_close": btc_close,
            "btc_price_source": "oracle_winner_with_btc_audit",
            "label": label,
            "resolution_confirmed_at": resolved_at,
            "oracle_delay_seconds": oracle_delay,
            "label_generated_at": now,
        }

    def _get_btc_price(self, ts: datetime, tolerance_seconds: int = 120) -> Optional[float]:
        """Get BTC close price nearest to a timestamp from ClickHouse."""
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        query = f"""
        SELECT close FROM btc_prices
        WHERE timestamp >= toDateTime('{ts_str}') - INTERVAL {tolerance_seconds} SECOND
          AND timestamp <= toDateTime('{ts_str}') + INTERVAL {tolerance_seconds} SECOND
        ORDER BY abs(timestamp - toDateTime('{ts_str}'))
        LIMIT 1
        """
        try:
            result = self.ch.query(query)
            rows = result.result_rows
            if rows and len(rows) > 0:
                return float(rows[0][0])
        except Exception as e:
            logger.error("Failed to get BTC price", timestamp=ts_str, error=str(e))
        return None

    def _write_label(self, label: dict) -> None:
        try:
            self.ch.command(f"""
                INSERT INTO {self.config.labels_table}
                (market_id, timeframe, market_start, market_end,
                 btc_price_open, btc_price_close, btc_price_source,
                 label, resolution_confirmed_at, oracle_delay_seconds, label_generated_at)
                VALUES (
                    '{label["market_id"]}',
                    '{label["timeframe"]}',
                    '{label["market_start"].strftime("%Y-%m-%d %H:%M:%S")}',
                    '{label["market_end"].strftime("%Y-%m-%d %H:%M:%S")}',
                    {label["btc_price_open"]},
                    {label["btc_price_close"]},
                    '{label["btc_price_source"]}',
                    {label["label"]},
                    '{label["resolution_confirmed_at"].strftime("%Y-%m-%d %H:%M:%S")}',
                    {label["oracle_delay_seconds"]},
                    now64(3)
                )
            """)
        except Exception as e:
            logger.error("Failed to write label", market_id=label["market_id"], error=str(e))
            raise

    @staticmethod
    def _extract_timeframe(slug: str) -> str:
        import re
        match = re.search(r"(\d+)m", slug.lower())
        if match:
            return f"{match.group(1)}m"
        match = re.search(r"(\d+)h", slug.lower())
        if match:
            return f"{match.group(1)}h"
        return "5m"

    @staticmethod
    def _derive_market_window(
        resolution: dict,
        resolved_at: datetime,
        timeframe: str,
        duration_minutes: int,
    ) -> tuple[datetime, datetime]:
        """Derive the market window used as the dataset feature cutoff."""
        import re

        duration_seconds = duration_minutes * 60
        candidates = (
            str(resolution.get("slug", "")),
            str(resolution.get("series_slug", "")),
            str(resolution.get("market_id", "")),
        )
        for candidate in candidates:
            match = re.search(r"btc-updown-(?:\d+[mh])-([0-9]{10})", candidate.lower())
            if match:
                start = datetime.utcfromtimestamp(int(match.group(1)))
                return start, start + timedelta(seconds=duration_seconds)

        ts = int(resolved_at.replace(tzinfo=timezone.utc).timestamp())
        end_epoch = ts - (ts % duration_seconds)
        market_end = datetime.utcfromtimestamp(end_epoch)
        market_start = market_end - timedelta(seconds=duration_seconds)
        return market_start, market_end
