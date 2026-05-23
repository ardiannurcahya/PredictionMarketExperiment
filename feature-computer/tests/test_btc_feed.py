from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta

from src.btc.feed import BTCFeed


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _config(**overrides):
    values = {
        "source": "kraken",
        "symbol": "XBTUSD",
        "interval": "1m",
        "base_url": "https://api.kraken.com",
        "fallback_url": "https://api.coinbase.com",
        "btc_prices_table": "btc_prices",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_kraken_uses_latest_committed_candle():
    feed = BTCFeed(_config())
    payload = {
        "error": [],
        "result": {
            "XXBTZUSD": [
                [1710000000, "100", "110", "90", "105", "101", "12.5", 10],
                [1710000060, "105", "115", "95", "108", "106", "9.0", 8],
                [1710000120, "108", "120", "100", "119", "112", "1.0", 2],
            ],
            "last": "1710000120",
        },
    }

    with patch("src.btc.feed.requests.get", return_value=_Response(payload)):
        candle = feed._poll_kraken()

    assert candle["timestamp"] == datetime.utcfromtimestamp(1710000060)
    assert candle["open"] == 105.0
    assert candle["high"] == 115.0
    assert candle["low"] == 95.0
    assert candle["close"] == 108.0
    assert candle["volume"] == 9.0
    assert candle["source"] == "kraken"


def test_coinbase_uses_latest_completed_public_candle():
    feed = BTCFeed(_config(source="coinbase"))
    end = datetime.utcnow().replace(second=0, microsecond=0)
    current = int(end.timestamp())
    previous = int((end - timedelta(minutes=1)).timestamp())
    payload = {
        "candles": [
            {"start": str(current), "open": "108", "high": "120", "low": "100", "close": "119", "volume": "1.0"},
            {"start": str(previous), "open": "105", "high": "115", "low": "95", "close": "108", "volume": "9.0"},
        ]
    }

    with patch("src.btc.feed.requests.get", return_value=_Response(payload)):
        candle = feed._poll_coinbase()

    assert candle["timestamp"] == datetime.utcfromtimestamp(previous)
    assert candle["close"] == 108.0
    assert candle["source"] == "coinbase"


def test_poll_writes_each_candle_once_but_publishes_latest():
    ch = MagicMock()
    redis = MagicMock()
    feed = BTCFeed(_config(), redis_client=redis, clickhouse_client=ch)
    candle = {
        "timestamp": __import__("datetime").datetime.utcfromtimestamp(1710000060),
        "open": 105.0,
        "high": 115.0,
        "low": 95.0,
        "close": 108.0,
        "volume": 9.0,
        "source": "kraken",
    }

    with patch.object(feed, "_poll_primary_candles", return_value=[candle]):
        feed.poll()
        feed.poll()

    assert ch.command.call_count == 1
    assert redis.hset.call_count == 2


def test_poll_backfills_missed_exchange_candles():
    ch = MagicMock()
    redis = MagicMock()
    feed = BTCFeed(_config(), redis_client=redis, clickhouse_client=ch)
    from datetime import datetime

    feed._last_timestamp = datetime.utcfromtimestamp(1710000000)
    candles = [
        {
            "timestamp": datetime.utcfromtimestamp(1710000060),
            "open": 101.0,
            "high": 102.0,
            "low": 100.0,
            "close": 101.5,
            "volume": 1.0,
            "source": "kraken",
        },
        {
            "timestamp": datetime.utcfromtimestamp(1710000120),
            "open": 101.5,
            "high": 103.0,
            "low": 101.0,
            "close": 102.0,
            "volume": 2.0,
            "source": "kraken",
        },
    ]

    with patch.object(feed, "_poll_primary_candles", return_value=candles):
        latest = feed.poll()

    assert latest["timestamp"] == datetime.utcfromtimestamp(1710000120)
    assert ch.command.call_count == 2
    assert redis.hset.call_count == 1


def test_poll_resumes_from_latest_clickhouse_timestamp():
    ch = MagicMock()
    ch.query.return_value.result_rows = [
        (__import__("datetime").datetime.utcfromtimestamp(1710000000), 100.5)
    ]
    redis = MagicMock()
    feed = BTCFeed(_config(), redis_client=redis, clickhouse_client=ch)
    from datetime import datetime

    candles = [
        {
            "timestamp": datetime.utcfromtimestamp(1710000000),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1.0,
            "source": "kraken",
        },
        {
            "timestamp": datetime.utcfromtimestamp(1710000060),
            "open": 100.5,
            "high": 102.0,
            "low": 100.0,
            "close": 101.0,
            "volume": 2.0,
            "source": "kraken",
        },
    ]

    with patch.object(feed, "_poll_primary_candles", return_value=candles):
        latest = feed.poll()

    assert latest["timestamp"] == datetime.utcfromtimestamp(1710000060)
    assert ch.command.call_count == 1


def test_poll_inserts_zero_volume_fillers_for_missing_minutes():
    ch = MagicMock()
    redis = MagicMock()
    feed = BTCFeed(_config(), redis_client=redis, clickhouse_client=ch)
    from datetime import datetime

    feed._last_timestamp = datetime.utcfromtimestamp(1710000000)
    feed._last_close = 100.5
    candles = [
        {
            "timestamp": datetime.utcfromtimestamp(1710000180),
            "open": 101.0,
            "high": 102.0,
            "low": 100.0,
            "close": 101.5,
            "volume": 1.0,
            "source": "kraken",
        },
    ]

    with patch.object(feed, "_poll_primary_candles", return_value=candles):
        feed.poll()

    assert ch.command.call_count == 3
    statements = [call.args[0] for call in ch.command.call_args_list]
    assert any("kraken_ffill" in stmt for stmt in statements)
