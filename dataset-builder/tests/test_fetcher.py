"""Tests for src/fetcher.py — uses mocked clickhouse_connect, no real DB needed."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, call, patch

import pandas as pd
import pytest

from src.config import ClickHouseConfig
from src.fetcher import ClickHouseFetcher, _sql_datetime, _sql_string

# ── _sql_string / _sql_datetime helpers ───────────────────────────────────────


def test_sql_string_basic():
    assert _sql_string("hello") == "'hello'"


def test_sql_string_escapes_single_quote():
    assert _sql_string("it's") == "'it\\'s'"


def test_sql_string_escapes_backslash():
    assert _sql_string("a\\b") == "'a\\\\b'"


def test_sql_datetime_format():
    dt = datetime(2024, 1, 15, 10, 30, 0)
    assert _sql_datetime(dt) == "'2024-01-15 10:30:00'"


# ── connection management ─────────────────────────────────────────────────────


def _make_fetcher() -> ClickHouseFetcher:
    return ClickHouseFetcher(ClickHouseConfig(host="testhost", port=8123))


def _mock_client() -> MagicMock:
    client = MagicMock()
    client.ping.return_value = True
    return client


def test_connect_sets_client():
    fetcher = _make_fetcher()
    with patch("clickhouse_connect.get_client", return_value=_mock_client()) as mock_get:
        fetcher.connect()
        assert fetcher.client is not None
        mock_get.assert_called_once()


def test_connect_calls_ping():
    """connect() should ping to verify the connection is alive."""
    fetcher = _make_fetcher()
    mock_client = _mock_client()
    with patch("clickhouse_connect.get_client", return_value=mock_client):
        fetcher.connect()
        mock_client.ping.assert_called_once()


def test_close_clears_client():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.close()
    assert fetcher.client is None


def test_close_is_idempotent():
    """close() on an already-closed fetcher should not raise."""
    fetcher = _make_fetcher()
    fetcher.close()  # client is None
    fetcher.close()  # should not raise


def test_is_connected_true():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    assert fetcher.is_connected() is True


def test_is_connected_false_when_no_client():
    fetcher = _make_fetcher()
    assert fetcher.is_connected() is False


def test_is_connected_false_when_ping_fails():
    fetcher = _make_fetcher()
    client = _mock_client()
    client.ping.side_effect = Exception("Connection reset")
    fetcher.client = client
    assert fetcher.is_connected() is False


def test_connect_retries_on_failure():
    """connect() should retry up to max_retries times before raising."""
    fetcher = _make_fetcher()
    fail_client = MagicMock()
    fail_client.ping.side_effect = Exception("Timeout")

    with patch("clickhouse_connect.get_client", side_effect=Exception("Timeout")) as mock_get:
        with patch("time.sleep"):  # don't actually sleep in tests
            with pytest.raises(ConnectionError):
                fetcher.connect(max_retries=3, retry_delay=0.01)
            assert mock_get.call_count == 3


def test_connect_succeeds_on_second_attempt():
    """connect() should succeed if the second attempt works."""
    fetcher = _make_fetcher()
    good_client = _mock_client()

    call_count = {"n": 0}

    def flaky_get_client(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise Exception("Transient error")
        return good_client

    with patch("clickhouse_connect.get_client", side_effect=flaky_get_client):
        with patch("time.sleep"):
            fetcher.connect(max_retries=3, retry_delay=0.01)
    assert fetcher.client is good_client


# ── context manager ───────────────────────────────────────────────────────────


def test_context_manager_connects_and_closes():
    good_client = _mock_client()
    with patch("clickhouse_connect.get_client", return_value=good_client):
        with ClickHouseFetcher(ClickHouseConfig()) as fetcher:
            assert fetcher.client is not None
        assert fetcher.client is None


def test_context_manager_closes_on_exception():
    """Context manager should call close() even if an exception occurs inside."""
    good_client = _mock_client()
    with patch("clickhouse_connect.get_client", return_value=good_client):
        with pytest.raises(ValueError):
            with ClickHouseFetcher(ClickHouseConfig()) as fetcher:
                raise ValueError("something went wrong")
        # client should still be closed
        assert fetcher.client is None


# ── _require_client ───────────────────────────────────────────────────────────


def test_require_client_raises_when_not_connected():
    fetcher = _make_fetcher()
    with pytest.raises(RuntimeError, match="not connected"):
        fetcher._require_client()


# ── fetch_labels ──────────────────────────────────────────────────────────────


def _mock_labels_result(n: int = 3):
    """Return a mock query result for the labels table."""
    rows = [
        (
            f"market_{i:03d}",
            "5m",
            datetime(2024, 1, 1, 12, i * 5),
            datetime(2024, 1, 1, 12, i * 5 + 5),
            50000.0,
            50100.0,
            1 if i % 2 == 0 else 0,
        )
        for i in range(n)
    ]
    mock_result = MagicMock()
    mock_result.result_rows = rows
    return mock_result


def test_fetch_labels_returns_dataframe():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.client.query.return_value = _mock_labels_result(3)

    df = fetcher.fetch_labels(timeframe="5m")

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df.columns) == [
        "market_id",
        "timeframe",
        "market_start",
        "market_end",
        "btc_price_open",
        "btc_price_close",
        "label",
    ]


def test_fetch_labels_casts_label_to_int():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.client.query.return_value = _mock_labels_result(2)
    df = fetcher.fetch_labels()
    assert df["label"].dtype in (int, "int64", "int32")


def test_fetch_labels_filters_timeframe():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.client.query.return_value = _mock_labels_result(0)
    fetcher.fetch_labels(timeframe="15m")
    query_str: str = fetcher.client.query.call_args[0][0]
    assert "'15m'" in query_str


def test_fetch_labels_empty_result():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    mock_result = MagicMock()
    mock_result.result_rows = []
    fetcher.client.query.return_value = mock_result
    df = fetcher.fetch_labels()
    assert df.empty


# ── fetch_features_eav ────────────────────────────────────────────────────────


def _mock_features_result(n_markets: int = 2, n_features: int = 3):
    rows = []
    for i in range(n_markets):
        for fname in [f"feat_{j}" for j in range(n_features)]:
            for outcome in ("UP", "DOWN"):
                rows.append(
                    (
                        datetime(2024, 1, 1, 12, 4),  # as_of
                        f"market_{i:03d}",
                        outcome,
                        "5m",
                        fname,
                        0.5,
                    )
                )
    mock_result = MagicMock()
    mock_result.result_rows = rows
    return mock_result


def test_fetch_features_eav_returns_dataframe():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.client.query.return_value = _mock_features_result(2, 3)
    df = fetcher.fetch_features_eav()
    assert isinstance(df, pd.DataFrame)
    assert "as_of" in df.columns
    assert "feature_name" in df.columns
    assert "feature_value" in df.columns


def test_fetch_features_eav_scopes_to_market_ids():
    """When market_ids are provided, the WHERE clause should contain them."""
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.client.query.return_value = _mock_features_result(0)
    fetcher.fetch_features_eav(market_ids=["m001", "m002"])
    query_str: str = fetcher.client.query.call_args[0][0]
    assert "'m001'" in query_str
    assert "'m002'" in query_str
    assert "market_id IN" in query_str


def test_fetch_features_eav_as_of_is_datetime():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()
    fetcher.client.query.return_value = _mock_features_result(1, 1)
    df = fetcher.fetch_features_eav()
    assert pd.api.types.is_datetime64_any_dtype(df["as_of"])


# ── get_data_summary ──────────────────────────────────────────────────────────


def test_get_data_summary_returns_all_timeframes():
    fetcher = _make_fetcher()
    fetcher.client = _mock_client()

    # Mock the three helper methods
    fetcher.count_labels = MagicMock(return_value=10)
    fetcher.count_feature_markets = MagicMock(return_value=5)
    fetcher.get_label_date_range = MagicMock(
        return_value=(datetime(2024, 1, 1), datetime(2024, 1, 15))
    )

    summary = fetcher.get_data_summary()
    assert set(summary.keys()) == {"5m", "15m"}
    for tf in ("5m", "15m"):
        assert "labels" in summary[tf]
        assert "feature_markets" in summary[tf]
        assert "date_min" in summary[tf]
        assert "date_max" in summary[tf]
