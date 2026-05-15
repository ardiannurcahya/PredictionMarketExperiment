"""Data archiver service for exporting ClickHouse data to Parquet files"""

import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import clickhouse_connect
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import structlog
import yaml
from dotenv import load_dotenv

logger = structlog.get_logger()

load_dotenv()


class DataArchiver:
    """Archives data from ClickHouse to Parquet files"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.client = self._connect_clickhouse()
        self.output_dir = Path(self.config.get("data", {}).get("output_dir", "./data"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file"""
        with open(config_path, "r") as f:
            return yaml.safe_load(f)

    def _connect_clickhouse(self) -> clickhouse_connect.driver.Client:
        """Connect to ClickHouse"""
        ch_config = self.config.get("clickhouse", {})
        url = ch_config.get("url", "http://localhost:8123")
        database = ch_config.get("database", "polymarket")
        username = ch_config.get("username", "default")
        password = ch_config.get("password", "")

        client = clickhouse_connect.get_client(
            host=url.replace("http://", "").replace(":8123", ""),
            port=8123,
            database=database,
            username=username,
            password=password,
        )

        logger.info("Connected to ClickHouse", url=url, database=database)
        return client

    def archive_trades(
        self,
        start_date: datetime,
        end_date: datetime,
        output_path: Optional[str] = None,
    ) -> Path:
        """Archive trades to Parquet"""
        query = """
        SELECT 
            timestamp,
            market_id,
            outcome,
            price,
            size,
            side,
            trade_id
        FROM polymarket_trades
        WHERE timestamp >= %(start_date)s
          AND timestamp < %(end_date)s
        ORDER BY timestamp
        """

        result = self.client.query(
            query,
            parameters={"start_date": start_date, "end_date": end_date},
        )

        df = pd.DataFrame(
            result.result_rows,
            columns=[
                "timestamp",
                "market_id",
                "outcome",
                "price",
                "size",
                "side",
                "trade_id",
            ],
        )

        if output_path is None:
            output_path = (
                self.output_dir
                / "trades"
                / f"{start_date.strftime('%Y-%m-%d')}_{end_date.strftime('%Y-%m-%d')}.parquet"
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(df)
        pq.write_table(table, output_path, compression="snappy")

        logger.info(
            "Archived trades",
            path=str(output_path),
            rows=len(df),
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
        )

        return output_path

    def archive_orderbook(
        self,
        start_date: datetime,
        end_date: datetime,
        output_path: Optional[str] = None,
    ) -> Path:
        """Archive orderbook to Parquet"""
        query = """
        SELECT 
            timestamp,
            market_id,
            outcome,
            best_bid,
            best_ask,
            bid_size,
            ask_size,
            midpoint,
            spread
        FROM polymarket_orderbook
        WHERE timestamp >= %(start_date)s
          AND timestamp < %(end_date)s
        ORDER BY timestamp
        """

        result = self.client.query(
            query,
            parameters={"start_date": start_date, "end_date": end_date},
        )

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

        if output_path is None:
            output_path = (
                self.output_dir
                / "orderbook"
                / f"{start_date.strftime('%Y-%m-%d')}_{end_date.strftime('%Y-%m-%d')}.parquet"
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(df)
        pq.write_table(table, output_path, compression="snappy")

        logger.info(
            "Archived orderbook",
            path=str(output_path),
            rows=len(df),
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
        )

        return output_path

    def archive_daily(self, date: datetime) -> dict:
        """Archive all data for a specific day"""
        start_date = date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = start_date + timedelta(days=1)

        trades_path = self.archive_trades(start_date, end_date)
        orderbook_path = self.archive_orderbook(start_date, end_date)

        return {
            "date": date.strftime("%Y-%m-%d"),
            "trades_path": str(trades_path),
            "orderbook_path": str(orderbook_path),
        }

    def archive_date_range(
        self, start_date: datetime, end_date: datetime
    ) -> list[dict]:
        """Archive data for a date range"""
        results = []
        current_date = start_date

        while current_date < end_date:
            result = self.archive_daily(current_date)
            results.append(result)
            current_date += timedelta(days=1)

        logger.info(
            "Archived date range",
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
            days=len(results),
        )

        return results

    def get_data_stats(self) -> dict:
        """Get statistics about data in ClickHouse"""
        trades_count = self.client.query("SELECT count() FROM polymarket_trades")
        orderbook_count = self.client.query("SELECT count() FROM polymarket_orderbook")

        trades_min_max = self.client.query(
            "SELECT min(timestamp), max(timestamp) FROM polymarket_trades"
        )
        orderbook_min_max = self.client.query(
            "SELECT min(timestamp), max(timestamp) FROM polymarket_orderbook"
        )

        return {
            "trades": {
                "count": trades_count.result_rows[0][0],
                "min_timestamp": str(trades_min_max.result_rows[0][0]),
                "max_timestamp": str(trades_min_max.result_rows[0][1]),
            },
            "orderbook": {
                "count": orderbook_count.result_rows[0][0],
                "min_timestamp": str(orderbook_min_max.result_rows[0][0]),
                "max_timestamp": str(orderbook_min_max.result_rows[0][1]),
            },
        }


def main():
    """Main entry point for data archiver"""
    import argparse

    parser = argparse.ArgumentParser(description="Data Archiver")
    parser.add_argument(
        "--config", default="config.yaml", help="Config file path"
    )
    parser.add_argument(
        "--date", help="Date to archive (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--start-date", help="Start date for range (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end-date", help="End date for range (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--stats", action="store_true", help="Show data statistics"
    )

    args = parser.parse_args()

    archiver = DataArchiver(args.config)

    if args.stats:
        stats = archiver.get_data_stats()
        print(f"Trades: {stats['trades']['count']}")
        print(f"  From: {stats['trades']['min_timestamp']}")
        print(f"  To: {stats['trades']['max_timestamp']}")
        print(f"Orderbook: {stats['orderbook']['count']}")
        print(f"  From: {stats['orderbook']['min_timestamp']}")
        print(f"  To: {stats['orderbook']['max_timestamp']}")
        return

    if args.date:
        date = datetime.strptime(args.date, "%Y-%m-%d")
        result = archiver.archive_daily(date)
        print(f"Archived: {result}")
        return

    if args.start_date and args.end_date:
        start_date = datetime.strptime(args.start_date, "%Y-%m-%d")
        end_date = datetime.strptime(args.end_date, "%Y-%m-%d")
        results = archiver.archive_date_range(start_date, end_date)
        print(f"Archived {len(results)} days")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
