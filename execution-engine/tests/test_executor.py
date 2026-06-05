import os
import sys
import pytest
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from unittest.mock import MagicMock, patch

# Add execution-engine path to python sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.executor import LiveExecutionAgent, is_market_in_active_window, POST_END_GRACE_SECONDS, STREAM_LOOKBACK_SECONDS

@pytest.fixture
def mock_gamma_response():
    return {
        "id": "market-123",
        "slug": "btc-updown-5m-1717540200",
        "title": "Will Bitcoin price be UP at 01:35 KST?",
        "question": "Will BTC price be UP at 01:35 KST?",
        "active": True,
        "closed": False,
        "startDate": "2026-06-04T01:30:00Z",
        "eventStartTime": "2026-06-05T01:30:00Z",
        "endDate": "2026-06-05T01:35:00Z",
        "conditionId": "cond-abc",
        "clobTokenIds": '["token-yes-123", "token-no-123"]'
    }

def test_get_current_kst_cycle_id():
    agent = LiveExecutionAgent()
    cycle_id = agent._get_current_kst_cycle_id()
    # Cycle ID should be string of digits representing YYYYMMDDHHMM
    assert len(cycle_id) == 12
    assert cycle_id.isdigit()
    # Minute part of cycle ID should be aligned to 5 minutes
    assert int(cycle_id[-2:]) % 5 == 0


def test_stream_lookback_constant_is_reasonable():
    """STREAM_LOOKBACK_SECONDS must exceed POST_END_GRACE_SECONDS so the
    active-window check has a chance to accept fresh events, but should
    be small enough to skip days of stale historical events."""
    assert STREAM_LOOKBACK_SECONDS > POST_END_GRACE_SECONDS
    assert STREAM_LOOKBACK_SECONDS <= 900  # 15 min upper bound

@patch("requests.get")
def test_is_market_in_active_window_success(mock_get, mock_gamma_response):
    # Setup mock response
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # Set mock current time inside the active window (2026-06-05 01:32:00 UTC / 10:32:00 KST)
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 32, 0, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp
        
        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is True

@patch("requests.get")
def test_is_market_in_active_window_before_start(mock_get, mock_gamma_response):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # KST is UTC+9, so startDate "2026-06-05T01:30:00Z" is "2026-06-05 10:30:00 KST"
    # Mock current time is 10:29:59 KST (before start)
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 29, 59, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp
        
        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False

@patch("requests.get")
def test_is_market_in_active_window_after_end(mock_get, mock_gamma_response):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # endDate "2026-06-05T01:35:00Z" is "2026-06-05 10:35:00 KST"
    # Mock current time is 10:35:00 KST (exactly end time, should be strictly < end)
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 35, 0, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp
        
        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False

@patch("requests.get")
def test_is_market_in_active_window_disallow_15m(mock_get, mock_gamma_response):
    # Change slug and dates to a 15-minute market
    mock_gamma_response["slug"] = "btc-updown-15m-1717540200"
    mock_gamma_response["eventStartTime"] = "2026-06-05T01:30:00Z"
    mock_gamma_response["endDate"] = "2026-06-05T01:45:00Z"
    
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 32, 0, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp
        
        # Even if candle_timeframe is passed as 5m, it should reject because market duration is 15m
        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False

@patch("requests.get")
def test_is_market_in_active_window_non_btc(mock_get, mock_gamma_response):
    # Change slug and title to represent eth instead of btc
    mock_gamma_response["slug"] = "eth-updown-5m-1717540200"
    mock_gamma_response["title"] = "Will Ethereum price be UP at 01:35 KST?"
    mock_gamma_response["question"] = "Will ETH price be UP at 01:35 KST?"
    
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 32, 0, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp
        
        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False

@patch("requests.post")
@patch("src.executor.is_market_in_active_window")
@patch("src.executor.get_market_tokens")
@pytest.mark.asyncio
async def test_process_candle_event_idempotency_and_no_trade(mock_get_tokens, mock_active_window, mock_post):
    # Setup mocks
    mock_active_window.return_value = True
    mock_get_tokens.return_value = ("token-yes", "token-no")

    # Mock inference service response for the first run: NO_TRADE
    mock_resp_no_trade = MagicMock()
    mock_resp_no_trade.status_code = 200
    mock_resp_no_trade.json.return_value = {
        "probability_up": 0.5,
        "confidence": 0.8,
        "suggested_action": "NO_TRADE"
    }

    # Mock inference service response for the second run: BUY_YES
    mock_resp_buy_yes = MagicMock()
    mock_resp_buy_yes.status_code = 200
    mock_resp_buy_yes.json.return_value = {
        "probability_up": 0.85,
        "confidence": 0.9,
        "suggested_action": "BUY_YES"
    }

    mock_post.side_effect = [mock_resp_no_trade, mock_resp_buy_yes, mock_resp_buy_yes]

    agent = LiveExecutionAgent()
    agent.confidence_threshold = 0.60

    payload = {
        "market_id": "market-123",
        "timeframe": "5m",
        "is_complete": "true",
        "close_odds": "0.52"
    }

    # Run 1: Signal is NO_TRADE. Neither set should be mutated - no trade was triggered.
    await agent.process_candle_event(payload)
    assert len(agent.executed_cycles) == 0
    assert "market-123" not in agent.executed_markets

    # Run 2: Signal is BUY_YES. Dry-run triggers and BOTH sets are recorded.
    await agent.process_candle_event(payload)
    assert len(agent.executed_cycles) == 1
    assert "market-123" in agent.executed_markets
    cycle_id = list(agent.executed_cycles)[0]

    # Run 3: Same cycle, BUY_YES again. Cycle guard rejects - no mutation.
    await agent.process_candle_event(payload)
    assert len(agent.executed_cycles) == 1
    assert list(agent.executed_cycles)[0] == cycle_id
    assert "market-123" in agent.executed_markets


@patch("src.executor.get_market_tokens")
@pytest.mark.asyncio
async def test_process_candle_event_low_confidence_does_not_lock(mock_get_tokens):
    """A low-confidence signal must not lock the market or the cycle."""
    from src.executor import LiveExecutionAgent

    agent = LiveExecutionAgent()
    agent.confidence_threshold = 0.60

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "probability_up": 0.55,
        "confidence": 0.10,  # well below 0.60
        "suggested_action": "BUY_YES",
    }

    payload = {
        "market_id": "market-456",
        "timeframe": "5m",
        "is_complete": "false",
        "close_odds": "0.50",
    }

    with patch("src.executor.is_market_in_active_window", return_value=True), \
         patch("requests.post", return_value=mock_resp):
        await agent.process_candle_event(payload)

    assert len(agent.executed_cycles) == 0
    assert "market-456" not in agent.executed_markets


@patch("src.executor.get_market_tokens")
@pytest.mark.asyncio
async def test_process_candle_event_token_failure_does_not_lock(mock_get_tokens):
    """A token-resolution failure must not lock the market or the cycle."""
    from src.executor import LiveExecutionAgent

    mock_get_tokens.return_value = (None, None)

    agent = LiveExecutionAgent()
    agent.confidence_threshold = 0.60

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "probability_up": 0.85,
        "confidence": 0.9,
        "suggested_action": "BUY_YES",
    }

    payload = {
        "market_id": "market-789",
        "timeframe": "5m",
        "is_complete": "false",
        "close_odds": "0.50",
    }

    with patch("src.executor.is_market_in_active_window", return_value=True), \
         patch("requests.post", return_value=mock_resp):
        await agent.process_candle_event(payload)

    assert len(agent.executed_cycles) == 0
    assert "market-789" not in agent.executed_markets


@pytest.mark.asyncio
async def test_process_candle_event_missing_market_id_skips():
    """A payload without market_id must be skipped with a log, not crash."""
    from src.executor import LiveExecutionAgent

    agent = LiveExecutionAgent()
    payload = {"timeframe": "5m", "is_complete": "true", "close_odds": "0.5"}
    await agent.process_candle_event(payload)
    assert len(agent.executed_cycles) == 0
    assert len(agent.executed_markets) == 0


@pytest.mark.asyncio
async def test_process_candle_event_wrong_timeframe_skips():
    """A 15m candle event must be skipped (this executor only handles 5m)."""
    from src.executor import LiveExecutionAgent

    agent = LiveExecutionAgent()
    payload = {
        "market_id": "market-abc",
        "timeframe": "15m",
        "is_complete": "true",
        "close_odds": "0.5",
    }
    with patch("src.executor.is_market_in_active_window") as mock_window:
        await agent.process_candle_event(payload)
        mock_window.assert_not_called()  # short-circuit on timeframe
    assert len(agent.executed_cycles) == 0
    assert "market-abc" not in agent.executed_markets


@pytest.mark.asyncio
async def test_process_candle_event_inactive_market_skips():
    """If the active-window check fails, the event must be skipped with no mutation."""
    from src.executor import LiveExecutionAgent

    agent = LiveExecutionAgent()
    payload = {
        "market_id": "market-xyz",
        "timeframe": "5m",
        "is_complete": "false",
        "close_odds": "0.5",
    }
    with patch("src.executor.is_market_in_active_window", return_value=False):
        await agent.process_candle_event(payload)
    assert len(agent.executed_cycles) == 0
    assert "market-xyz" not in agent.executed_markets


@patch("requests.get")
def test_is_market_in_active_window_30s_safety(mock_get, mock_gamma_response):
    """Market with less than 30 seconds remaining must be rejected."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # endDate is 10:35:00 KST. Set time to 10:34:35 KST -> 25 seconds remaining.
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 34, 35, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m", min_remaining_seconds=30)
        assert is_active is False


@patch("requests.get")
def test_is_market_in_active_window_30s_safety_passes(mock_get, mock_gamma_response):
    """Market with exactly 30 seconds remaining must still be accepted."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # endDate is 10:35:00 KST. Set time to 10:34:30 KST -> 30 seconds remaining.
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 34, 30, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m", min_remaining_seconds=30)
        assert is_active is True


@patch("requests.get")
def test_is_market_in_active_window_accepts_closed_market_within_grace(mock_get, mock_gamma_response):
    """A market with closed=True but endDate within the post-end grace window
    must still be accepted. This is the normal state for a fresh completed
    5m candle event (Polymarket flips closed=True at resolution, but the
    candle event is the actionable signal)."""
    mock_gamma_response["closed"] = True  # mirror the production log state
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # endDate is 10:35:00 KST. Set time to 10:35:05 KST -> 5s after end,
    # well within POST_END_GRACE_SECONDS (default 10s).
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 35, 5, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime, \
         patch("src.executor.ALLOW_POST_WINDOW_ENTRY", True):
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is True


@patch("requests.get")
def test_is_market_in_active_window_rejects_stale_closed_market(mock_get, mock_gamma_response):
    """A market whose endDate is more than POST_END_GRACE_SECONDS in the past
    must be rejected as stale, even if closed=True."""
    mock_gamma_response["closed"] = True
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # endDate is 10:35:00 KST. Set time to 10:35:20 KST -> 20s after end,
    # which exceeds POST_END_GRACE_SECONDS (default 10s).
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 35, 20, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime, \
         patch("src.executor.ALLOW_POST_WINDOW_ENTRY", True):
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False


@patch("requests.get")
def test_is_market_in_active_window_rejects_pre_window_insufficient_elapsed(mock_get, mock_gamma_response):
    """A market that started less than MIN_ELAPSED_SECONDS (default 30) ago must be rejected."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # startDate is 10:30:00 KST. Set time to 10:30:15 KST -> only 15 seconds elapsed (below 30s threshold).
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 30, 15, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False


@patch("requests.get")
def test_is_market_in_active_window_rejects_inactive_market(mock_get, mock_gamma_response):
    """A market with active=False must still be rejected (it was never
    active or has been deactivated)."""
    mock_gamma_response["active"] = False
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 32, 0, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False


@patch("requests.get")
def test_is_market_in_active_window_rejects_not_yet_started(mock_get, mock_gamma_response):
    """A market whose startDate is in the future must be rejected."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = mock_gamma_response
    mock_get.return_value = mock_resp

    # startDate is 10:30:00 KST. Set time to 10:29:59 KST -> 1s before start.
    tz_kst = ZoneInfo("Asia/Seoul")
    mock_now = datetime(2026, 6, 5, 10, 29, 59, tzinfo=tz_kst)

    with patch("src.executor.datetime") as mock_datetime:
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat
        mock_datetime.fromtimestamp = datetime.fromtimestamp

        is_active = is_market_in_active_window("market-123", "5m")
        assert is_active is False
