"""ClickHouse data fetcher for dataset building.

Provides structured access to features_eav, labels, and market_resolutions tables.

Usage (preferred — context manager):
    with ClickHouseFetcher(cfg.clickhouse) as fetcher:
        labels = fetcher.fetch_labels("5m")

Usage (manual):
    fetcher = ClickHouseFetcher(cfg.clickhouse)
    fetcher.connect()
    try:
        labels = fetcher.fetch_labels("5m")
    finally:
        fetcher.close()
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Optional

import clickhouse_connect
import pandas as pd
import structlog

from .config import ClickHouseConfig

logger = structlog.get_logger()


def _sql_string(value: str) -> str:
    """Return a safely-escaped ClickHouse string literal."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _sql_datetime(value: datetime) -> str:
    return _sql_string(value.strftime("%Y-%m-%d %H:%M:%S"))


class ClickHouseFetcher:
    """Fetches training data from ClickHouse.

    Thread-safety: a single ClickHouseFetcher instance is NOT thread-safe.
    Create one per thread/process if needed.
    """

    def __init__(self, config: ClickHouseConfig):
        self.config = config
        self.client: Optional[clickhouse_connect.driver.Client] = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "ClickHouseFetcher":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def connect(self, max_retries: int = 3, retry_delay: float = 2.0) -> None:
        """Connect to ClickHouse with exponential-backoff retries.

        Args:
            max_retries: Number of connection attempts before raising.
            retry_delay: Initial delay in seconds between retries (doubles each attempt).
        """
        last_exc: Optional[Exception] = None
        delay = retry_delay

        for attempt in range(1, max_retries + 1):
            try:
                self.client = clickhouse_connect.get_client(
                    host=self.config.host,
                    port=self.config.port,
                    database=self.config.database,
                    username=self.config.username,
                    password=self.config.password,
                    connect_timeout=10,
                    send_receive_timeout=300,
                )
                # Lightweight ping to confirm the connection is alive
                self.client.ping()
                logger.info(
                    "Connected to ClickHouse",
                    host=self.config.host,
                    db=self.config.database,
                    attempt=attempt,
                )
                return
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    logger.warning(
                        "ClickHouse connection failed, retrying",
                        attempt=attempt,
                        max_retries=max_retries,
                        retry_in=delay,
                        error=str(exc),
                    )
                    time.sleep(delay)
                    delay *= 2  # exponential backoff

        raise ConnectionError(
            f"Failed to connect to ClickHouse at {self.config.host}:{self.config.port} "
            f"after {max_retries} attempts"
        ) from last_exc

    def close(self) -> None:
        """Close the ClickHouse connection."""
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass  # best-effort
            finally:
                self.client = None

    def is_connected(self) -> bool:
        """Return True if the connection is alive."""
        if self.client is None:
            return False
        try:
            self.client.ping()
            return True
        except Exception:
            return False

    def _require_client(self) -> clickhouse_connect.driver.Client:
        """Return the active client or raise if not connected."""
        if self.client is None:
            raise RuntimeError(
                "ClickHouseFetcher is not connected. Call .connect() or use as a context manager."
            )
        return self.client

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------

    def fetch_labels(
        self,
        timeframe: Optional[str] = None,
        start_dt: Optional[datetime] = None,
        end_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch resolved market labels.

        Each row represents one resolved market with its binary UP/DOWN label.
        The label column encodes: 1 = UP outcome won, 0 = DOWN outcome won.

        Args:
            timeframe: Filter to a specific timeframe ('5m', '15m').
            start_dt: Inclusive lower bound on market_start.
            end_dt: Inclusive upper bound on market_end.

        Returns:
            DataFrame with columns:
                market_id, timeframe, market_start, market_end,
                btc_price_open, btc_price_close, label
        """
        client = self._require_client()
        conds: list[str] = []
        if timeframe:
            conds.append(f"timeframe = {_sql_string(timeframe)}")
        if start_dt:
            conds.append(f"market_start >= {_sql_datetime(start_dt)}")
        if end_dt:
            conds.append(f"market_end <= {_sql_datetime(end_dt)}")
        where = ("WHERE " + " AND ".join(conds)) if conds else ""

        query = f"""
        SELECT
            market_id,
            toString(timeframe)  AS timeframe,
            market_start,
            market_end,
            btc_price_open,
            btc_price_close,
            label
        FROM labels
        {where}
        ORDER BY market_start ASC
        """
        result = client.query(query)
        df = pd.DataFrame(
            result.result_rows,
            columns=[
                "market_id",
                "timeframe",
                "market_start",
                "market_end",
                "btc_price_open",
                "btc_price_close",
                "label",
            ],
        )
        df["market_start"] = pd.to_datetime(df["market_start"])
        df["market_end"] = pd.to_datetime(df["market_end"])
        df["label"] = df["label"].astype(int)
        logger.info("Fetched labels", count=len(df), timeframe=timeframe)
        return df

    # ------------------------------------------------------------------
    # Features (EAV)
    # ------------------------------------------------------------------

    def fetch_features_eav(
        self,
        timeframe: Optional[str] = None,
        start_dt: Optional[datetime] = None,
        end_dt: Optional[datetime] = None,
        market_ids: Optional[list[str]] = None,
        gap_seconds: int = 0,
        pre_window_offset_seconds: int = 0,
        min_elapsed_seconds: int = 0,
    ) -> pd.DataFrame:
        """Fetch raw EAV feature rows from features_eav table.

        Pass ``market_ids`` to scope the query to specific markets — this avoids
        a full table scan and is strongly recommended when labels are available.

        Args:
            timeframe: Filter to a specific timeframe.
            start_dt: Lower bound on the as_of timestamp.
            end_dt: Upper bound on the as_of timestamp.
            market_ids: List of market IDs to restrict to (use after fetch_labels).
            gap_seconds: Minimum seconds before market end.
            pre_window_offset_seconds: Offset before market start.
            min_elapsed_seconds: Minimum seconds since market start.

        Returns:
            DataFrame with columns:
                as_of, market_id, outcome, timeframe, feature_name, feature_value
        """
        client = self._require_client()

        # Build optimized query if we want to get only the latest pre-resolution snapshots
        if gap_seconds > 0 or pre_window_offset_seconds > 0 or min_elapsed_seconds > 0:
            conds_sub: list[str] = []
            if timeframe:
                conds_sub.append(f"f2.timeframe = {_sql_string(timeframe)}")
            if start_dt:
                conds_sub.append(f"f2.as_of >= {_sql_datetime(start_dt)}")
            if end_dt:
                conds_sub.append(f"f2.as_of <= {_sql_datetime(end_dt)}")
            if market_ids:
                ids_str = ", ".join(_sql_string(str(m)) for m in market_ids)
                conds_sub.append(f"f2.market_id IN ({ids_str})")

            # Leakage / pre-window filtering
            if pre_window_offset_seconds > 0:
                conds_sub.append(f"f2.as_of <= l.market_start - INTERVAL {pre_window_offset_seconds} SECOND")
            elif gap_seconds > 0:
                conds_sub.append(f"f2.as_of <= l.market_end - INTERVAL {gap_seconds} SECOND")
            else:
                conds_sub.append(f"f2.as_of < l.market_end")

            # Elapsed time filtering
            if min_elapsed_seconds > 0:
                conds_sub.append(f"f2.as_of >= l.market_start + INTERVAL {min_elapsed_seconds} SECOND")

            where_sub = ("WHERE " + " AND ".join(conds_sub)) if conds_sub else ""

            query = f"""
            SELECT
                f.as_of AS as_of,
                f.market_id AS market_id,
                toString(f.outcome) AS outcome,
                toString(f.timeframe) AS timeframe,
                f.feature_name AS feature_name,
                f.feature_value AS feature_value
            FROM features_eav AS f
            INNER JOIN (
                SELECT
                    f2.market_id,
                    f2.outcome,
                    f2.timeframe,
                    max(f2.as_of) AS max_as_of
                FROM features_eav AS f2
                INNER JOIN labels AS l
                    ON f2.market_id = l.market_id AND f2.timeframe = l.timeframe
                {where_sub}
                GROUP BY f2.market_id, f2.outcome, f2.timeframe
            ) AS m
              ON f.market_id = m.market_id
              AND f.outcome = m.outcome
              AND f.timeframe = m.timeframe
              AND f.as_of = m.max_as_of
            """
        else:
            conds: list[str] = []
            if timeframe:
                conds.append(f"timeframe = {_sql_string(timeframe)}")
            if start_dt:
                conds.append(f"as_of >= {_sql_datetime(start_dt)}")
            if end_dt:
                conds.append(f"as_of <= {_sql_datetime(end_dt)}")
            if market_ids:
                ids_str = ", ".join(_sql_string(str(m)) for m in market_ids)
                conds.append(f"market_id IN ({ids_str})")
            where = ("WHERE " + " AND ".join(conds)) if conds else ""

            query = f"""
            SELECT
                as_of,
                market_id,
                toString(outcome)   AS outcome,
                toString(timeframe) AS timeframe,
                feature_name,
                feature_value
            FROM features_eav
            {where}
            ORDER BY market_id, outcome, timeframe, as_of ASC
            """

        result = client.query(query)
        df = pd.DataFrame(
            result.result_rows,
            columns=[
                "as_of",
                "market_id",
                "outcome",
                "timeframe",
                "feature_name",
                "feature_value",
            ],
        )
        df["as_of"] = pd.to_datetime(df["as_of"])
        df["feature_value"] = df["feature_value"].astype(float)
        logger.info("Fetched features_eav", rows=len(df), timeframe=timeframe)
        return df

    def fetch_candles(
        self,
        timeframe: str,
        market_ids: list[str],
    ) -> pd.DataFrame:
        client = self._require_client()
        ids_str = ", ".join(_sql_string(str(m)) for m in market_ids)
        query = f"""
        SELECT
            timestamp,
            market_id,
            toString(outcome) AS outcome,
            toString(timeframe) AS timeframe,
            open_odds,
            high_odds,
            low_odds,
            close_odds,
            volume_shares,
            midpoint
        FROM polymarket_candles
        WHERE timeframe = {_sql_string(timeframe)}
          AND market_id IN ({ids_str})
        ORDER BY market_id, outcome, timestamp ASC
        """
        result = client.query(query)
        df = pd.DataFrame(
            result.result_rows,
            columns=[
                "timestamp",
                "market_id",
                "outcome",
                "timeframe",
                "open_odds",
                "high_odds",
                "low_odds",
                "close_odds",
                "volume_shares",
                "midpoint",
            ],
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def fetch_orderbook(
        self,
        market_ids: list[str],
    ) -> pd.DataFrame:
        client = self._require_client()
        ids_str = ", ".join(_sql_string(str(m)) for m in market_ids)
        query = f"""
        SELECT
            timestamp,
            market_id,
            toString(outcome) AS outcome,
            best_bid,
            best_ask,
            bid_size,
            ask_size,
            midpoint,
            spread
        FROM polymarket_orderbook
        WHERE market_id IN ({ids_str})
        ORDER BY market_id, outcome, timestamp ASC
        """
        result = client.query(query)
        df = pd.DataFrame(
            result.result_rows,
            columns=[
                "timestamp",
                "market_id",
                "outcome",
                "best_bid",
                "best_ask",
                "bid_size",
                "ask_size",
                "midpoint",
                "spread",
            ],
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def fetch_trades(self, market_ids: list[str]) -> pd.DataFrame:
        client = self._require_client()
        ids_str = ", ".join(_sql_string(str(m)) for m in market_ids)
        query = f"""
        SELECT
            timestamp,
            market_id,
            toString(outcome) AS outcome,
            price,
            size,
            toString(side) AS side
        FROM polymarket_trades
        WHERE market_id IN ({ids_str})
        ORDER BY market_id, outcome, timestamp ASC
        """
        result = client.query(query)
        df = pd.DataFrame(
            result.result_rows,
            columns=["timestamp", "market_id", "outcome", "price", "size", "side"],
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def fetch_btc_prices(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        client = self._require_client()
        query = f"""
        SELECT timestamp, close
        FROM btc_prices
        WHERE timestamp >= {_sql_datetime(start_dt)}
          AND timestamp <= {_sql_datetime(end_dt)}
        ORDER BY timestamp ASC
        """
        result = client.query(query)
        df = pd.DataFrame(result.result_rows, columns=["timestamp", "close"])
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["close"] = df["close"].astype(float)
        return df

    # ------------------------------------------------------------------
    # Stats / availability
    # ------------------------------------------------------------------

    def count_labels(self, timeframe: Optional[str] = None) -> int:
        """Count available resolved market labels."""
        client = self._require_client()
        where = f"WHERE timeframe = {_sql_string(timeframe)}" if timeframe else ""
        result = client.query(f"SELECT count() FROM labels {where}")
        return int(result.result_rows[0][0])

    def count_feature_markets(self, timeframe: Optional[str] = None) -> int:
        """Count distinct markets that have feature data."""
        client = self._require_client()
        where = f"WHERE timeframe = {_sql_string(timeframe)}" if timeframe else ""
        result = client.query(f"SELECT uniqExact(market_id) FROM features_eav {where}")
        return int(result.result_rows[0][0])

    def get_label_date_range(
        self, timeframe: Optional[str] = None
    ) -> tuple[Optional[datetime], Optional[datetime]]:
        """Return (earliest market_start, latest market_end) across all labels."""
        client = self._require_client()
        where = f"WHERE timeframe = {_sql_string(timeframe)}" if timeframe else ""
        result = client.query(f"SELECT min(market_start), max(market_end) FROM labels {where}")
        rows = result.result_rows
        if not rows or rows[0][0] is None:
            return None, None
        return rows[0][0], rows[0][1]

    def get_data_summary(self) -> dict:
        """Return per-timeframe counts and date ranges.

        Useful for the `status` CLI command and pre-build sanity checks.

        Returns:
            Dict keyed by timeframe ('5m', '15m') with sub-keys:
                labels, feature_markets, date_min, date_max, days_covered
        """
        summary: dict = {}
        for tf in ("5m", "15m"):
            n_labels = self.count_labels(tf)
            n_feature_markets = self.count_feature_markets(tf)
            date_min, date_max = self.get_label_date_range(tf)
            days_covered = 0
            if date_min is not None and date_max is not None:
                days_covered = (date_max.date() - date_min.date()).days + 1
            summary[tf] = {
                "labels": n_labels,
                "feature_markets": n_feature_markets,
                "date_min": date_min,
                "date_max": date_max,
                "days_covered": days_covered,
            }
        return summary
