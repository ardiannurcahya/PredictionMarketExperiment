"""Paper trading dashboard FastAPI service with real-time UI"""

import time
from datetime import datetime
from typing import Optional
import structlog

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .engine import PaperTradingEngine, PaperSimulationConfig, PaperPosition
from .tracker import PositionTracker

logger = structlog.get_logger()

app = FastAPI(title="Polymarket Paper Trading Dashboard")

# Global dicts for multi-config engines
engines: dict[str, PaperTradingEngine] = {}
trackers: dict[str, PositionTracker] = {}

# Audit log for evaluated prediction signals (stores both skipped and traded signals)
signal_logs: list[dict] = []

# Latest market prices dictionary to compute real-time unrealized PnL
latest_market_prices: dict[str, float] = {}

# Cache of market_id -> (up_token_id, down_token_id) from Gamma API clobTokenIds
clob_token_ids_cache: dict[str, tuple[str, str]] = {}


def save_state():
    """Serialize and save the current state of engines, trackers, and signal logs to disk atomically."""
    import os
    import json
    
    data_dir = "/app/data"
    os.makedirs(data_dir, exist_ok=True)
    state_file = os.path.join(data_dir, "state.json")
    temp_file = os.path.join(data_dir, "state.json.tmp")
    
    state = {
        "engines": {},
        "signal_logs": signal_logs
    }
    
    for cid, engine in engines.items():
        # Serialize open positions
        open_positions = []
        for pos in engine.positions.values():
            pos_dict = {
                "id": pos.id,
                "market_id": pos.market_id,
                "outcome": pos.outcome,
                "side": pos.side,
                "entry_price_raw": pos.entry_price_raw,
                "fill_price": pos.fill_price,
                "shares": pos.shares,
                "size": pos.size,
                "entry_time": pos.entry_time.isoformat(),
                "exit_price": pos.exit_price,
                "exit_time": pos.exit_time.isoformat() if pos.exit_time else None,
                "pnl": pos.pnl,
                "status": pos.status
            }
            open_positions.append(pos_dict)
            
        # Serialize closed positions
        closed_positions = []
        for pos in engine.closed_positions:
            pos_dict = {
                "id": pos.id,
                "market_id": pos.market_id,
                "outcome": pos.outcome,
                "side": pos.side,
                "entry_price_raw": pos.entry_price_raw,
                "fill_price": pos.fill_price,
                "shares": pos.shares,
                "size": pos.size,
                "entry_time": pos.entry_time.isoformat(),
                "exit_price": pos.exit_price,
                "exit_time": pos.exit_time.isoformat() if pos.exit_time else None,
                "pnl": pos.pnl,
                "status": pos.status
            }
            closed_positions.append(pos_dict)
            
        state["engines"][cid] = {
            "capital": engine.capital,
            "trade_history": engine.trade_history,
            "equity_curve": engine.equity_curve,
            "positions": open_positions,
            "closed_positions": closed_positions
        }
        
    try:
        # Write to temporary file first
        with open(temp_file, "w") as f:
            json.dump(state, f, indent=2)
        # Atomically replace the target file
        os.replace(temp_file, state_file)
        logger.info("Saved paper trading state successfully")
    except Exception as e:
        logger.error("Failed to save state to disk", error=str(e))
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except Exception:
                pass


def load_state():
    """Load the state of engines, trackers, and signal logs from disk if it exists."""
    import os
    import json
    from datetime import datetime
    
    state_file = "/app/data/state.json"
    if not os.path.exists(state_file):
        logger.info("No state file found at startup, starting fresh")
        return False
        
    try:
        with open(state_file, "r") as f:
            state = json.load(f)
            
        global signal_logs
        signal_logs = state.get("signal_logs", [])
        
        engines_data = state.get("engines", {})
        for cid, engine in engines.items():
            tracker = trackers[cid]
            cdata = engines_data.get(cid)
            if not cdata:
                continue
                
            engine.capital = cdata["capital"]
            engine.trade_history = cdata["trade_history"]
            engine.equity_curve = cdata["equity_curve"]
            
            # Reconstruct open positions
            engine.positions = {}
            tracker.positions = {}
            for pos_dict in cdata.get("positions", []):
                pos = PaperPosition(
                    id=pos_dict["id"],
                    market_id=pos_dict["market_id"],
                    outcome=pos_dict["outcome"],
                    side=pos_dict["side"],
                    entry_price_raw=pos_dict["entry_price_raw"],
                    fill_price=pos_dict["fill_price"],
                    shares=pos_dict["shares"],
                    size=pos_dict["size"],
                    entry_time=datetime.fromisoformat(pos_dict["entry_time"]),
                    exit_price=pos_dict["exit_price"],
                    exit_time=datetime.fromisoformat(pos_dict["exit_time"]) if pos_dict["exit_time"] else None,
                    pnl=pos_dict["pnl"],
                    status=pos_dict["status"]
                )
                engine.positions[pos.id] = pos
                
                # Update tracker open positions
                tracker.add_position(pos.id, {
                    "id": pos.id,
                    "market_id": pos.market_id,
                    "outcome": pos.outcome,
                    "fill_price": pos.fill_price,
                    "size": pos.size,
                    "shares": pos.shares,
                    "entry_time": pos.entry_time.isoformat(),
                    "status": pos.status
                })
                
            # Reconstruct closed positions
            engine.closed_positions = []
            for pos_dict in cdata.get("closed_positions", []):
                pos = PaperPosition(
                    id=pos_dict["id"],
                    market_id=pos_dict["market_id"],
                    outcome=pos_dict["outcome"],
                    side=pos_dict["side"],
                    entry_price_raw=pos_dict["entry_price_raw"],
                    fill_price=pos_dict["fill_price"],
                    shares=pos_dict["shares"],
                    size=pos_dict["size"],
                    entry_time=datetime.fromisoformat(pos_dict["entry_time"]),
                    exit_price=pos_dict["exit_price"],
                    exit_time=datetime.fromisoformat(pos_dict["exit_time"]) if pos_dict["exit_time"] else None,
                    pnl=pos_dict["pnl"],
                    status=pos_dict["status"]
                )
                engine.closed_positions.append(pos)
                
        logger.info("Restored paper trading state successfully from disk")
        return True
    except Exception as e:
        logger.error("Failed to load state from disk, starting fresh", error=str(e))
        return False


def record_and_evaluate_signal(market_id: str, probability_up: float, confidence: float, current_price: float, orderbook: Optional[dict] = None, up_price: Optional[float] = None, down_price: Optional[float] = None) -> list[dict]:
    """Evaluate a prediction signal across all 6 engines, record decisions, and open matching positions."""
    global signal_logs
    
    # Resolve outcome-specific share prices
    resolved_up_price = up_price if up_price is not None else current_price
    resolved_down_price = down_price if down_price is not None else (1.0 - current_price)
    
    signal_record = {
        "timestamp": datetime.utcnow().isoformat(),
        "market_id": market_id,
        "probability_up": probability_up,
        "confidence": confidence,
        "current_price": current_price,
        "up_price": resolved_up_price,
        "down_price": resolved_down_price,
        "evaluations": {}
    }
    
    trades_executed = []
    
    for cid, engine in engines.items():
        tracker = trackers[cid]
        
        # Pre-evaluate for logging purposes
        if confidence < 0.5:
            reason = "Skipped: Confidence < 0.5"
        elif any(p.market_id == market_id for p in engine.positions.values()):
            # Market-wide block: any existing position on this market prevents new entries
            existing_outcome = next(p.outcome for p in engine.positions.values() if p.market_id == market_id)
            reason = f"Skipped: Position already open for this market ({existing_outcome})"
        elif probability_up >= engine.confidence_threshold:
            reason = "BUY_YES (Trade Opened)"
        elif probability_up <= (1.0 - engine.confidence_threshold):
            reason = "BUY_NO (Trade Opened)"
        else:
            reason = f"No Trade: Prob {probability_up*100:.1f}% inside filter"
            
        signal_record["evaluations"][cid] = {
            "engine_name": engine.name,
            "decision": reason
        }
        
        # Execute the actual trade
        position = engine.process_signal(
            market_id=market_id,
            probability_up=probability_up,
            confidence=confidence,
            current_price=current_price,
            orderbook=orderbook
        )
        
        if position:
            tracker.add_position(position.id, {
                "id": position.id,
                "market_id": position.market_id,
                "outcome": position.outcome,
                "fill_price": position.fill_price,
                "size": position.size,
                "shares": position.shares,
                "entry_time": position.entry_time.isoformat(),
                "status": "OPEN"
            })
            trades_executed.append({
                "config_id": cid,
                "config_name": engine.name,
                "position_id": position.id,
                "outcome": position.outcome,
                "fill_price": position.fill_price
            })
            
    signal_logs.insert(0, signal_record)
    if len(signal_logs) > 100:
        del signal_logs[100:]
        
    save_state()
    return trades_executed


class SignalRequest(BaseModel):
    market_id: str
    probability_up: float
    confidence: float
    current_price: float
    orderbook: Optional[dict] = None


class CloseRequest(BaseModel):
    market_id: str
    resolved_outcome: str  # "UP" or "DOWN"
    exit_price: float = 1.0


def is_market_in_active_window(market_id: str, candle_timeframe: str) -> bool:
    """Validate that the market is in the active trading window, matching the live execution engine."""
    import os
    import urllib.request
    import json
    import re
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    
    gamma_api_url = os.getenv("GAMMA_API_URL", "https://gamma-api.polymarket.com")
    url = f"{gamma_api_url}/markets/{market_id}"
    
    # Load settings from environment variables to match live execution
    min_remaining_seconds = int(os.getenv("MIN_REMAINING_SECONDS", "60"))
    min_elapsed_seconds = int(os.getenv("MIN_ELAPSED_SECONDS", "30"))
    allow_post_window_entry = os.getenv("ALLOW_POST_WINDOW_ENTRY", "false").lower() == "true"
    post_end_grace_seconds = 10
    
    tz_kst = ZoneInfo("Asia/Seoul")
    now_kst = datetime.now(tz_kst)
    
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                logger.error("Active window check failed: Gamma API non-200", market_id=market_id, status=resp.status)
                return False
            data = json.loads(resp.read().decode())
            
        slug = data.get("slug", "").lower()
        title = data.get("title", "").lower()
        question = data.get("question", "").lower()
        active = data.get("active", False)
        
        if not active:
            logger.info("Skip: market is not active", market_id=market_id)
            return False
            
        is_btc = (
            "btc" in slug or "bitcoin" in slug
            or "btc" in question or "bitcoin" in question
            or "btc" in title or "bitcoin" in title
        )
        if not is_btc:
            logger.info("Skip: market is not a BTC market", market_id=market_id, slug=slug)
            return False
            
        if candle_timeframe != "5m":
            logger.info("Skip: candle timeframe is not 5m", market_id=market_id, timeframe=candle_timeframe)
            return False
            
        if "15m" in slug or "15-minute" in slug or "15-min" in slug:
            logger.info("Skip: market is a 15m market based on slug", market_id=market_id, slug=slug)
            return False
            
        start_kst = None
        end_kst = None
        duration_sec = None
        
        start_date_str = data.get("eventStartTime") or data.get("startDate")
        end_date_str = data.get("endDate")
        
        if start_date_str and end_date_str:
            try:
                start_dt = datetime.fromisoformat(start_date_str.replace("Z", "+00:00"))
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                start_kst = start_dt.astimezone(tz_kst)
                end_kst = end_dt.astimezone(tz_kst)
                duration_sec = int((end_dt - start_dt).total_seconds())
            except Exception as ex:
                logger.warning("Failed to parse market start/end dates, falling back to slug parsing", market_id=market_id, error=str(ex))
                
        if not start_kst or not end_kst:
            match = re.search(r"btc-updown-(5m|15m)-(\d+)", slug)
            if match:
                tf = match.group(1)
                epoch = int(match.group(2))
                start_dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
                duration = 300 if tf == "5m" else 900
                end_dt = datetime.fromtimestamp(epoch + duration, tz=timezone.utc)
                start_kst = start_dt.astimezone(tz_kst)
                end_kst = end_dt.astimezone(tz_kst)
                duration_sec = duration
                
        if not start_kst or not end_kst:
            logger.error("Active window check failed: could not determine market start/end times", market_id=market_id, slug=slug)
            return False
            
        if duration_sec is not None and duration_sec != 300:
            logger.info("Skip: market duration is not 5 minutes", market_id=market_id, duration_seconds=duration_sec)
            return False
            
        seconds_since_end = (now_kst - end_kst).total_seconds()
        elapsed_seconds = (now_kst - start_kst).total_seconds()
        remaining_seconds = (end_kst - now_kst).total_seconds()
        
        if now_kst < start_kst:
            logger.info("Skip: market not yet started", market_id=market_id, start_kst=start_kst.isoformat(), now_kst=now_kst.isoformat())
            return False
            
        if elapsed_seconds < min_elapsed_seconds:
            logger.info("Skip: market has not elapsed minimum duration", market_id=market_id, elapsed_seconds=elapsed_seconds, min_elapsed_seconds=min_elapsed_seconds)
            return False
            
        if remaining_seconds <= 0 and not allow_post_window_entry:
            logger.info("Skip: market is closed and post-window entry is disallowed", market_id=market_id, remaining_seconds=remaining_seconds)
            return False
            
        if seconds_since_end > post_end_grace_seconds:
            logger.info("Skip: market outside active window (post-end grace exceeded)", market_id=market_id, seconds_since_end=seconds_since_end)
            return False
            
        if remaining_seconds >= 0 and remaining_seconds < min_remaining_seconds:
            logger.info("Skip: market has less than minimum remaining seconds", market_id=market_id, remaining_seconds=remaining_seconds, min_remaining_seconds=min_remaining_seconds)
            return False
            
        logger.info("Market validated in active window for paper trading", market_id=market_id, remaining_seconds=remaining_seconds)
        return True
    except Exception as e:
        logger.error("Active window check failed: exception", market_id=market_id, error=str(e))
        return False


def fetch_polymarket_price(market_id: str) -> Optional[dict]:
    """Fetch the current share prices from Polymarket Gamma API for the given market.
    Returns a dict with: up_price, down_price, best_bid, best_ask.
    Prices reflect the actual Polymarket order book, NOT always 0.50."""
    import urllib.request
    import json
    import os
    
    gamma_api_url = os.getenv("GAMMA_API_URL", "https://gamma-api.polymarket.com")
    url = f"{gamma_api_url}/markets/{market_id}"
    
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode())
        
        result = {}
        
        # Extract UP/DOWN prices from outcomePrices ["UP_price", "DOWN_price"]
        outcome_prices_str = data.get("outcomePrices")
        if outcome_prices_str:
            try:
                prices = json.loads(outcome_prices_str) if isinstance(outcome_prices_str, str) else outcome_prices_str
                if isinstance(prices, list) and len(prices) >= 2:
                    result["up_price"] = float(prices[0])
                    result["down_price"] = float(prices[1])
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        
        # Extract best bid/ask from the CLOB order book
        best_bid = data.get("bestBid")
        best_ask = data.get("bestAsk")
        if best_bid is not None:
            try:
                result["best_bid"] = float(best_bid)
            except (ValueError, TypeError):
                pass
        if best_ask is not None:
            try:
                result["best_ask"] = float(best_ask)
            except (ValueError, TypeError):
                pass
        
        if result.get("up_price") or result.get("best_ask"):
            return result
                
        return None
    except Exception as e:
        logger.debug("Failed to fetch Polymarket price", market_id=market_id, error=str(e))
        return None


def fetch_market_data_combined(market_id: str) -> Optional[dict]:
    """Fetch market data from Gamma API once, returning both price info AND
    active-window validation fields. This avoids the duplicate API call that
    fetch_polymarket_price + is_market_in_active_window used to make."""
    import urllib.request
    import json
    import os
    
    gamma_api_url = os.getenv("GAMMA_API_URL", "https://gamma-api.polymarket.com")
    url = f"{gamma_api_url}/markets/{market_id}"
    
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode())
        
        result = {"_raw": data}
        
        # Extract UP/DOWN prices from outcomePrices
        outcome_prices_str = data.get("outcomePrices")
        if outcome_prices_str:
            try:
                prices = json.loads(outcome_prices_str) if isinstance(outcome_prices_str, str) else outcome_prices_str
                if isinstance(prices, list) and len(prices) >= 2:
                    result["up_price"] = float(prices[0])
                    result["down_price"] = float(prices[1])
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        
        # Extract best bid/ask
        best_bid = data.get("bestBid")
        best_ask = data.get("bestAsk")
        if best_bid is not None:
            try:
                result["best_bid"] = float(best_bid)
            except (ValueError, TypeError):
                pass
        if best_ask is not None:
            try:
                result["best_ask"] = float(best_ask)
            except (ValueError, TypeError):
                pass
        
        return result
    except Exception as e:
        logger.debug("Failed to fetch market data", market_id=market_id, error=str(e))
        return None


def fetch_clob_midpoint(token_id: str) -> Optional[float]:
    """Fetch real-time midpoint price from Polymarket CLOB API.
    This is the most accurate real-time price source — direct from the orderbook.
    
    Response format: {"midpoint": "0.52", ...} or {"midpoint": 0.52, ...}
    The value can be a string or number (the API is inconsistent)."""
    import urllib.request
    import json
    
    try:
        url = f"https://clob.polymarket.com/midpoint?token_id={token_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode())
                # Field is 'midpoint', value can be string "0.52" or number 0.52
                raw = data.get("midpoint", data.get("mid", 0))
                mid = float(raw) if raw else 0.0
                if mid > 0:
                    return mid
        return None
    except Exception as e:
        logger.debug("Failed to fetch CLOB midpoint", token_id=token_id[:16], error=str(e))
        return None


def validate_active_window_from_data(market_id: str, data: dict, candle_timeframe: str) -> bool:
    """Validate active trading window using already-fetched Gamma API data.
    Same logic as is_market_in_active_window but avoids a second HTTP call."""
    import re
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    import os
    
    min_remaining_seconds = int(os.getenv("MIN_REMAINING_SECONDS", "60"))
    min_elapsed_seconds = int(os.getenv("MIN_ELAPSED_SECONDS", "30"))
    allow_post_window_entry = os.getenv("ALLOW_POST_WINDOW_ENTRY", "false").lower() == "true"
    post_end_grace_seconds = 10
    
    tz_kst = ZoneInfo("Asia/Seoul")
    now_kst = datetime.now(tz_kst)
    
    slug = data.get("slug", "").lower()
    title = data.get("title", "").lower()
    question = data.get("question", "").lower()
    active = data.get("active", False)
    
    if not active:
        logger.info("Skip: market is not active", market_id=market_id)
        return False
    
    is_btc = (
        "btc" in slug or "bitcoin" in slug
        or "btc" in question or "bitcoin" in question
        or "btc" in title or "bitcoin" in title
    )
    if not is_btc:
        logger.info("Skip: market is not a BTC market", market_id=market_id, slug=slug)
        return False
    
    if candle_timeframe != "5m":
        logger.info("Skip: candle timeframe is not 5m", market_id=market_id, timeframe=candle_timeframe)
        return False
    
    if "15m" in slug or "15-minute" in slug or "15-min" in slug:
        logger.info("Skip: market is a 15m market based on slug", market_id=market_id, slug=slug)
        return False
    
    start_kst = None
    end_kst = None
    duration_sec = None
    
    start_date_str = data.get("eventStartTime") or data.get("startDate")
    end_date_str = data.get("endDate")
    
    if start_date_str and end_date_str:
        try:
            start_dt = datetime.fromisoformat(start_date_str.replace("Z", "+00:00"))
            end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
            start_kst = start_dt.astimezone(tz_kst)
            end_kst = end_dt.astimezone(tz_kst)
            duration_sec = int((end_dt - start_dt).total_seconds())
        except Exception as ex:
            logger.warning("Failed to parse market start/end dates", market_id=market_id, error=str(ex))
    
    if not start_kst or not end_kst:
        match = re.search(r"btc-updown-(5m|15m)-(\d+)", slug)
        if match:
            tf = match.group(1)
            epoch = int(match.group(2))
            start_dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
            duration = 300 if tf == "5m" else 900
            end_dt = datetime.fromtimestamp(epoch + duration, tz=timezone.utc)
            start_kst = start_dt.astimezone(tz_kst)
            end_kst = end_dt.astimezone(tz_kst)
            duration_sec = duration
    
    if not start_kst or not end_kst:
        logger.error("Active window check failed: could not determine market start/end times", market_id=market_id, slug=slug)
        return False
    
    if duration_sec is not None and duration_sec != 300:
        logger.info("Skip: market duration is not 5 minutes", market_id=market_id, duration_seconds=duration_sec)
        return False
    
    elapsed_seconds = (now_kst - start_kst).total_seconds()
    remaining_seconds = (end_kst - now_kst).total_seconds()
    seconds_since_end = (now_kst - end_kst).total_seconds()
    
    if now_kst < start_kst:
        logger.info("Skip: market not yet started", market_id=market_id)
        return False
    
    if elapsed_seconds < min_elapsed_seconds:
        logger.info("Skip: market has not elapsed minimum duration", market_id=market_id, elapsed_seconds=elapsed_seconds)
        return False
    
    if remaining_seconds <= 0 and not allow_post_window_entry:
        logger.info("Skip: market is closed and post-window entry is disallowed", market_id=market_id, remaining_seconds=remaining_seconds)
        return False
    
    if seconds_since_end > post_end_grace_seconds:
        logger.info("Skip: market outside active window (post-end grace exceeded)", market_id=market_id, seconds_since_end=seconds_since_end)
        return False
    
    if remaining_seconds >= 0 and remaining_seconds < min_remaining_seconds:
        logger.info("Skip: market has less than minimum remaining seconds", market_id=market_id, remaining_seconds=remaining_seconds)
        return False
    
    logger.info("Market validated in active window for paper trading", market_id=market_id, remaining_seconds=remaining_seconds)
    return True


def make_prediction_request(url, data_bytes):
    import urllib.request
    req = urllib.request.Request(
        url,
        data=data_bytes,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.read().decode()


async def run_prediction_bridge():
    """Listens to the market:features stream to trigger prediction and forward signal to paper trading.
    
    Optimizations vs naive per-message processing:
      1. Reads large batches (count=100) and deduplicates by market_id — only the
         latest message per market is processed, skipping redundant intermediate updates.
      2. Combines fetch_polymarket_price + is_market_in_active_window into a single
         Gamma API call (fetch_market_data_combined + validate_active_window_from_data).
      3. Caches recently-closed market IDs for 60s to skip them without any API call.
    """
    import os
    import redis.asyncio as aioredis
    import json
    import asyncio

    redis_url = os.getenv("REDIS_URL", "redis://redis:6379")
    inference_url = os.getenv("INFERENCE_URL", "http://inference-service:9102/predict")

    logger.info("Starting prediction bridge background task", redis_url=redis_url, inference_url=inference_url)

    # Cache of recently-closed market IDs to skip without API calls: {market_id: expiry_timestamp}
    closed_market_cache: dict[str, float] = {}
    CLOSED_CACHE_TTL = 60.0  # seconds to remember a closed market

    while True:
        try:
            r = aioredis.from_url(redis_url, decode_responses=True)
            await r.ping()
            
            stream_name = "market:features"
            
            # Ensure the stream exists or create it
            if not await r.exists(stream_name):
                await r.xadd(stream_name, {"dummy": "init"}, maxlen=1)
                
            last_id = "$"
            
            logger.info("Connected to Redis in prediction bridge. Waiting for feature events...")
            
            while True:
                response = await r.xread({stream_name: last_id}, count=100, block=2000)
                if not response:
                    await asyncio.sleep(0.1)
                    continue
                
                # --- Phase 1: Collect and deduplicate by market_id ---
                # Only keep the LATEST message per market_id (skip all earlier duplicates)
                latest_by_market: dict[str, tuple[str, dict]] = {}  # market_id -> (msg_id, payload)
                
                for stream, messages in response:
                    for msg_id, payload in messages:
                        last_id = msg_id
                        
                        if "market_id" not in payload:
                            continue
                        
                        timeframe = payload.get("timeframe")
                        if timeframe != "5m":
                            continue
                        
                        outcome = payload.get("outcome", "UP")
                        if outcome != "UP":
                            continue
                        
                        market_id = payload.get("market_id")
                        latest_by_market[market_id] = (msg_id, payload)
                
                skipped_count = sum(1 for _ in response[0][1] if len(response) > 0) - len(latest_by_market) if response else 0
                if skipped_count > 0:
                    logger.info("Deduplicated feature batch", total_messages=len(response[0][1]) if response else 0, unique_markets=len(latest_by_market), skipped=skipped_count)
                
                # --- Phase 2: Process each unique market_id ---
                now_ts = time.time()
                
                # Evict expired entries from closed market cache
                expired_keys = [k for k, v in closed_market_cache.items() if now_ts > v]
                for k in expired_keys:
                    del closed_market_cache[k]
                
                for market_id, (msg_id, payload) in latest_by_market.items():
                    stream_price = float(payload.get("price", 0.5))
                    timeframe = payload.get("timeframe", "5m")
                    outcome = payload.get("outcome", "UP")
                    
                    # Fast skip: if this market was recently confirmed closed, skip without API call
                    if market_id in closed_market_cache:
                        logger.debug("Skip: market in closed cache", market_id=market_id)
                        continue
                    
                    # Single combined API call: fetch price data AND active-window fields
                    loop = asyncio.get_running_loop()
                    combined_data = await loop.run_in_executor(
                        None, fetch_market_data_combined, market_id
                    )
                    
                    # Extract price info and cache CLOB token IDs
                    live_data = None
                    if combined_data:
                        live_data = {k: v for k, v in combined_data.items() if k != "_raw"}
                        # Cache CLOB token IDs for real-time price lookups
                        raw = combined_data.get("_raw", {})
                        clob_ids_str = raw.get("clobTokenIds")
                        if clob_ids_str and market_id not in clob_token_ids_cache:
                            try:
                                clob_ids = json.loads(clob_ids_str) if isinstance(clob_ids_str, str) else clob_ids_str
                                if isinstance(clob_ids, list) and len(clob_ids) >= 2:
                                    clob_token_ids_cache[market_id] = (clob_ids[0], clob_ids[1])
                                    logger.info("Cached CLOB token IDs", market_id=market_id)
                            except (ValueError, TypeError, json.JSONDecodeError):
                                pass
                    
                    # PRIMARY PRICE: use stream_price (real-time orderbook midpoint from
                    # feature-computer's odds_level feature). This is calculated from the
                    # live (best_bid + best_ask) / 2 of the CLOB orderbook and is the most
                    # up-to-date price source we have. DO NOT overwrite with Gamma API's
                    # outcomePrices which is a slow-updating cached value.
                    price = stream_price
                    
                    # Build orderbook dict from real Polymarket data for fill simulation
                    orderbook = None
                    if live_data:
                        orderbook = {
                            "best_ask": live_data.get("best_ask", price),
                            "best_bid": live_data.get("best_bid", price),
                            "ask_size": 1000.0,
                            "bid_size": 1000.0,
                        }
                    
                    # Store latest UP price for real-time portfolio tracking
                    latest_market_prices[market_id] = price
                    
                    # Validate active window using the same API response (no second HTTP call)
                    raw_data = combined_data.get("_raw", {}) if combined_data else {}
                    if not raw_data or not validate_active_window_from_data(market_id, raw_data, timeframe):
                        # Cache this market as closed to avoid re-checking on next batch
                        closed_market_cache[market_id] = now_ts + CLOSED_CACHE_TTL
                        continue
                    
                    logger.info("5m features calculated, triggering inference instantly",
                                market_id=market_id, price=price, outcome=outcome,
                                best_bid=live_data.get("best_bid") if live_data else None,
                                best_ask=live_data.get("best_ask") if live_data else None)
                    
                    try:
                        req_data = json.dumps({
                            "market_id": market_id,
                            "timeframe": "5m",
                            "outcome": outcome
                        }).encode("utf-8")
                        
                        loop = asyncio.get_running_loop()
                        resp_body = await loop.run_in_executor(None, make_prediction_request, inference_url, req_data)
                        pred_res = json.loads(resp_body)
                            
                        probability_up = float(pred_res.get("probability_up", 0.5))
                        confidence = float(pred_res.get("confidence", 0.0))
                        suggested_action = pred_res.get("suggested_action")
                        
                        logger.info("Prediction successful", market_id=market_id, prob_up=probability_up, confidence=confidence, action=suggested_action)
                        
                        # Resolve outcome-specific share prices for the signal record
                        # Use stream price (real-time) for both UP and DOWN
                        signal_up_price = price
                        signal_down_price = 1.0 - price
                        
                        # Forward prediction signal to the paper trading engines in-memory and evaluate
                        record_and_evaluate_signal(
                            market_id=market_id,
                            probability_up=probability_up,
                            confidence=confidence,
                            current_price=price,
                            orderbook=orderbook,
                            up_price=signal_up_price,
                            down_price=signal_down_price
                        )
                                
                    except Exception as e:
                        logger.error("Failed to run prediction via bridge", market_id=market_id, error=str(e))
                
                # Yield control to the event loop after processing a batch
                await asyncio.sleep(0)
                            
        except Exception as e:
            logger.error("Redis connection error in prediction bridge, retrying in 5s", error=str(e))
            await asyncio.sleep(5)


async def run_resolution_bridge():
    """Periodically queries ClickHouse to resolve open paper trading positions"""
    import os
    import urllib.request
    import urllib.parse
    import json
    import asyncio

    ch_url_base = os.getenv("CLICKHOUSE_URL", "http://clickhouse:8123")
    logger.info("Starting resolution bridge background task", ch_url=ch_url_base)

    while True:
        try:
            open_market_ids = set()
            for tracker in trackers.values():
                for pos in tracker.get_open_positions().values():
                    open_market_ids.add(pos.get("market_id"))
            
            if open_market_ids:
                market_list_str = ", ".join([f"'{m}'" for m in open_market_ids])
                query = f"SELECT market_id, winner FROM polymarket.market_resolutions WHERE market_id IN ({market_list_str})"
                
                ch_url = f"{ch_url_base}/?query=" + urllib.parse.quote(query) + "&default_format=JSON"
                req = urllib.request.Request(ch_url)
                
                try:
                    with urllib.request.urlopen(req, timeout=5) as response:
                        result = json.loads(response.read().decode())
                        rows = result.get("data", [])
                        
                    closed_any = False
                    for row in rows:
                        market_id = row.get("market_id")
                        winner = row.get("winner")
                        
                        if market_id and winner:
                            logger.info("Resolution detected for market", market_id=market_id, winner=winner)
                            
                            for cid, engine in engines.items():
                                tracker = trackers[cid]
                                open_positions = tracker.get_open_positions()
                                target_pos_id = None
                                for pid, pos in open_positions.items():
                                    if pos.get("market_id") == market_id:
                                        target_pos_id = pid
                                        break
                                        
                                if target_pos_id:
                                    position = engine.close_position(
                                        position_id=target_pos_id,
                                        exit_price=1.0,
                                        resolved_outcome=winner
                                    )
                                    if position:
                                        tracker.remove_position(target_pos_id)
                                        closed_any = True
                                        logger.info("Position closed via bridge", config=engine.name, market_id=market_id, pnl=position.pnl)
                            if closed_any:
                                save_state()
                                        
                except Exception as e:
                    logger.error("Failed to query resolutions from ClickHouse", error=str(e))
                    
            await asyncio.sleep(15)
            
        except Exception as e:
            logger.error("Error in resolution bridge loop, retrying in 10s", error=str(e))
            await asyncio.sleep(10)


async def run_autosave_loop():
    """Background task to periodically save the paper trading state to disk."""
    import asyncio
    logger.info("Starting periodic autosave loop (interval=10s)")
    while True:
        try:
            await asyncio.sleep(10)
            save_state()
        except asyncio.CancelledError:
            logger.info("Autosave loop cancelled")
            break
        except Exception as e:
            logger.error("Error in autosave loop", error=str(e))


@app.on_event("startup")
async def startup():
    global engines, trackers
    
    # Single Configuration matching the live execution engine parameters
    configs = [
        {
            "id": "real_execution",
            "name": "Live Execution Simulation",
            "pos_size": 0.05,
            "threshold": 0.60,
            "sim": PaperSimulationConfig(spread_cost=0.002, slippage_base=0.0005, slippage_factor=0.05, trading_fee=0.0)
        }
    ]

    for c in configs:
        engines[c["id"]] = PaperTradingEngine(
            name=c["name"],
            initial_capital=10.0,
            position_size=c["pos_size"],
            confidence_threshold=c["threshold"],
            sim_config=c["sim"]
        )
        trackers[c["id"]] = PositionTracker()

    # Load state from disk if exists
    load_state()

    logger.info("Startup complete: Initialized 1 configuration (Live Execution Simulation) for paper trading")

    # Start the prediction, resolution, and autosave loops as background tasks
    import asyncio
    asyncio.create_task(run_prediction_bridge())
    asyncio.create_task(run_resolution_bridge())
    asyncio.create_task(run_autosave_loop())


@app.on_event("shutdown")
async def shutdown():
    logger.info("Shutdown detected. Saving paper trading state before exiting...")
    try:
        save_state()
    except Exception as e:
        logger.error("Failed to save state on shutdown", error=str(e))


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/api/metrics")
async def get_metrics():
    """Retrieve metrics for all 6 configurations"""
    res = {}
    for cid, engine in engines.items():
        res[cid] = engine.get_metrics()
    return res


@app.get("/api/positions")
async def get_all_positions():
    """Retrieve all open positions enriched with real-time price & PnL"""
    import asyncio
    
    res = {}
    
    # Collect all unique open market IDs to batch-fetch prices
    open_market_ids = set()
    for tracker in trackers.values():
        for pos in tracker.get_open_positions().values():
            open_market_ids.add(pos.get("market_id"))
    
    # Fetch live prices for all open markets using CLOB API (real-time) or Gamma API (fallback)
    if open_market_ids:
        loop = asyncio.get_running_loop()
        
        for mid in open_market_ids:
            try:
                # Prefer CLOB API midpoint (real-time from orderbook)
                token_ids = clob_token_ids_cache.get(mid)
                if not token_ids:
                    # Cache is cold (e.g. after restart), fetch and populate token IDs
                    combined_data = await loop.run_in_executor(None, fetch_market_data_combined, mid)
                    if combined_data:
                        raw = combined_data.get("_raw", {})
                        clob_ids_str = raw.get("clobTokenIds")
                        if clob_ids_str:
                            try:
                                clob_ids = json.loads(clob_ids_str) if isinstance(clob_ids_str, str) else clob_ids_str
                                if isinstance(clob_ids, list) and len(clob_ids) >= 2:
                                    clob_token_ids_cache[mid] = (clob_ids[0], clob_ids[1])
                                    token_ids = clob_token_ids_cache[mid]
                            except Exception:
                                pass
                                
                if token_ids:
                    up_token_id = token_ids[0]
                    clob_mid = await loop.run_in_executor(None, fetch_clob_midpoint, up_token_id)
                    if clob_mid is not None:
                        latest_market_prices[mid] = clob_mid
                        continue
                
                # Fallback to Gamma API
                live_data = await loop.run_in_executor(None, fetch_polymarket_price, mid)
                if live_data and live_data.get("up_price"):
                    latest_market_prices[mid] = live_data["up_price"]
            except Exception:
                pass
    
    for cid, tracker in trackers.items():
        open_positions = {}
        for pid, pos in tracker.get_open_positions().items():
            pos_copy = pos.copy()
            market_id = pos.get("market_id")
            outcome = pos.get("outcome")
            
            # Get latest price — UP is the stored price, DOWN is 1 - UP
            up_price = latest_market_prices.get(market_id, pos.get("fill_price"))
            if outcome == "DOWN":
                cur_price = 1.0 - up_price
            else:
                cur_price = up_price
                
            pos_copy["current_price"] = cur_price
            
            # Calculate unrealized PnL
            shares = pos.get("shares", 0.0)
            fill_price = pos.get("fill_price", 0.5)
            pos_copy["unrealized_pnl"] = shares * (cur_price - fill_price)
            
            open_positions[pid] = pos_copy
        res[cid] = open_positions
    return res


@app.get("/api/signals")
async def get_signals_log():
    """Retrieve audit logs of all evaluated prediction signals"""
    return signal_logs


@app.post("/api/signal")
async def process_signal(request: SignalRequest):
    """Feed a signal into all 6 configurations"""
    trades_executed = record_and_evaluate_signal(
        market_id=request.market_id,
        probability_up=request.probability_up,
        confidence=request.confidence,
        current_price=request.current_price,
        orderbook=request.orderbook
    )
    return {
        "status": "processed",
        "market_id": request.market_id,
        "trades_executed": trades_executed
    }


@app.post("/api/close")
async def close_positions(request: CloseRequest):
    """Close positions across all engines matching market_id"""
    closed_details = []
    
    for cid, engine in engines.items():
        tracker = trackers[cid]
        # Find position matching market_id in active positions
        open_positions = tracker.get_open_positions()
        target_pos_id = None
        for pid, pos in open_positions.items():
            if pos.get("market_id") == request.market_id:
                target_pos_id = pid
                break
                
        if target_pos_id:
            position = engine.close_position(
                position_id=target_pos_id,
                exit_price=request.exit_price,
                resolved_outcome=request.resolved_outcome
            )
            if position:
                tracker.remove_position(target_pos_id)
                closed_details.append({
                    "config_id": cid,
                    "config_name": engine.name,
                    "position_id": position.id,
                    "pnl": position.pnl,
                    "final_capital": engine.capital
                })
                
    if closed_details:
        save_state()
                
    return {
        "status": "resolved",
        "market_id": request.market_id,
        "outcome": request.resolved_outcome,
        "closed_details": closed_details
    }


@app.get("/api/history")
async def get_combined_history():
    """Retrieve full trade logs for all configurations"""
    res = {}
    for cid, engine in engines.items():
        res[cid] = engine.trade_history
    return res


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve a beautiful, rich dark-mode real-time dashboard UI"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Polymarket AI Paper Trading Dashboard</title>
        
        <!-- Google Fonts: Inter & Outfit -->
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap" rel="stylesheet">
        
        <!-- Tailwind CSS & FontAwesome -->
        <script src="https://cdn.tailwindcss.com"></script>
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
        
        <!-- Chart.js for real-time charting -->
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        
        <script>
            tailwind.config = {
                theme: {
                    extend: {
                        fontFamily: {
                            sans: ['Inter', 'sans-serif'],
                            outfit: ['Outfit', 'sans-serif'],
                        }
                    }
                }
            }
        </script>
        <style>
            /* Custom Scrollbar for sleek UI */
            ::-webkit-scrollbar { width: 6px; height: 6px; }
            ::-webkit-scrollbar-track { background: #0f172a; }
            ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
            ::-webkit-scrollbar-thumb:hover { background: #475569; }
            
            /* Background gradient animate */
            body {
                background: radial-gradient(circle at 50% 0%, #1e1b4b 0%, #09090b 70%);
                min-height: 100vh;
            }
        </style>
    </head>
    <body class="text-slate-100 font-sans antialiased overflow-x-hidden pb-12">
        <header class="border-b border-indigo-950/60 bg-black/40 backdrop-blur-md sticky top-0 z-50">
            <div class="max-w-7xl mx-auto px-6 py-4 flex flex-col sm:flex-row justify-between items-center gap-4">
                <div class="flex items-center gap-3">
                    <div class="h-10 w-10 rounded-xl bg-gradient-to-tr from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
                        <i class="fa-solid fa-chart-line text-lg"></i>
                    </div>
                    <div>
                        <h1 class="text-xl font-bold font-outfit tracking-wide bg-gradient-to-r from-indigo-200 via-indigo-100 to-purple-300 bg-clip-text text-transparent">Polymarket AI Trading</h1>
                        <p class="text-xs text-indigo-400 font-medium tracking-wider">REAL-TIME LIVE SIMULATION TRADING</p>
                    </div>
                </div>
                <div class="flex items-center gap-4">
                    <div id="connection-status" class="px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-xs font-semibold text-emerald-400 flex items-center gap-2">
                        <span class="h-2 w-2 rounded-full bg-emerald-400 animate-pulse"></span> SYSTEM RUNNING
                    </div>
                    <button onclick="refreshData()" class="px-3.5 py-1.5 rounded-lg bg-indigo-950/80 border border-indigo-800/40 text-xs font-semibold text-indigo-300 hover:bg-indigo-900 transition flex items-center gap-1.5">
                        <i id="sync-icon" class="fa-solid fa-rotate"></i> Refresh
                    </button>
                </div>
            </div>
        </header>

        <main class="max-w-7xl mx-auto px-6 mt-8 space-y-8">
            <!-- Summary Stats of Best Config -->
            <div class="grid grid-cols-1 md:grid-cols-4 gap-6">
                <div class="bg-black/30 border border-indigo-950/50 rounded-2xl p-6 backdrop-blur-md flex items-center justify-between">
                    <div>
                        <p class="text-xs font-bold text-indigo-400 uppercase tracking-widest">Active Configurations</p>
                        <h3 class="text-3xl font-bold font-outfit mt-1">1 Config</h3>
                    </div>
                    <div class="text-3xl text-indigo-500"><i class="fa-solid fa-layer-group"></i></div>
                </div>
                <div class="bg-black/30 border border-indigo-950/50 rounded-2xl p-6 backdrop-blur-md flex items-center justify-between">
                    <div>
                        <p class="text-xs font-bold text-indigo-400 uppercase tracking-widest">Aggregate Trades</p>
                        <h3 id="agg-trades" class="text-3xl font-bold font-outfit mt-1">0</h3>
                    </div>
                    <div class="text-3xl text-indigo-500"><i class="fa-solid fa-bolt"></i></div>
                </div>
                <div class="bg-black/30 border border-indigo-950/50 rounded-2xl p-6 backdrop-blur-md flex items-center justify-between">
                    <div>
                        <p class="text-xs font-bold text-indigo-400 uppercase tracking-widest">Win Rate</p>
                        <h3 id="best-win-rate" class="text-3xl font-bold font-outfit mt-1">0.00%</h3>
                    </div>
                    <div class="text-3xl text-indigo-500"><i class="fa-solid fa-trophy"></i></div>
                </div>
                <div class="bg-black/30 border border-indigo-950/50 rounded-2xl p-6 backdrop-blur-md flex items-center justify-between">
                    <div>
                        <p class="text-xs font-bold text-indigo-400 uppercase tracking-widest">Net Profit</p>
                        <h3 id="best-net-pnl" class="text-3xl font-bold font-outfit mt-1">+$0.00</h3>
                    </div>
                    <div class="text-3xl text-indigo-500"><i class="fa-solid fa-wallet"></i></div>
                </div>
            </div>

            <!-- Equity Curves Chart -->
            <div class="bg-black/30 border border-indigo-950/40 rounded-2xl p-6 backdrop-blur-md">
                <div class="flex justify-between items-center mb-6">
                    <div>
                        <h2 class="text-lg font-bold font-outfit tracking-wide">Real-time Equity Growth</h2>
                        <p class="text-xs text-slate-400 mt-0.5">Tracking balance growth curve starting from $10.00 base</p>
                    </div>
                    <span class="text-[10px] uppercase font-bold text-indigo-400 bg-indigo-950/60 px-2.5 py-1 rounded border border-indigo-800/40">Y-Axis: Balance ($) | X-Axis: Time</span>
                </div>
                <div class="h-[400px] w-full">
                    <canvas id="equityChart"></canvas>
                </div>
            </div>

            <!-- Configurations Overview Matrix -->
            <div class="space-y-4">
                <div>
                    <h2 class="text-lg font-bold font-outfit tracking-wide">Live Simulation Configuration Matrix</h2>
                    <p class="text-xs text-slate-400">Detailed metric overview of the live execution simulation engine</p>
                </div>
                <div class="grid grid-cols-1 md:grid-cols-3 gap-6" id="configs-matrix">
                    <!-- Config cards dynamically loaded -->
                </div>
            </div>

            <!-- Active Positions and Trades History -->
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <!-- Open Positions -->
                <div class="bg-black/30 border border-indigo-950/40 rounded-2xl p-6 backdrop-blur-md flex flex-col h-[400px]">
                    <div class="flex justify-between items-center mb-4">
                        <h2 class="text-md font-bold font-outfit tracking-wide"><i class="fa-solid fa-folder-open text-indigo-400 mr-2"></i> Active Open Positions</h2>
                        <span id="open-positions-count" class="px-2 py-0.5 rounded bg-indigo-950 text-indigo-400 text-xs font-bold border border-indigo-800/40">0 Active</span>
                    </div>
                    <div class="overflow-y-auto flex-1 pr-1">
                        <table class="w-full text-left border-collapse">
                            <thead>
                                <tr class="text-xs font-bold uppercase text-slate-400 border-b border-indigo-950/80">
                                    <th class="pb-3 w-[12%]">Time</th>
                                    <th class="pb-3">Config</th>
                                    <th class="pb-3">Market ID</th>
                                    <th class="pb-3">Outcome</th>
                                    <th class="pb-3">Fill Price</th>
                                    <th class="pb-3">Shares</th>
                                    <th class="pb-3">Cur Price</th>
                                    <th class="pb-3">Size</th>
                                    <th class="pb-3">Unrealized</th>
                                </tr>
                            </thead>
                            <tbody id="open-positions-body" class="text-sm divide-y divide-indigo-950/40">
                                <!-- Loaded dynamically -->
                                <tr>
                                    <td colspan="5" class="py-6 text-center text-slate-500 text-xs">No active positions currently open</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <!-- Recent Trade History -->
                <div class="bg-black/30 border border-indigo-950/40 rounded-2xl p-6 backdrop-blur-md flex flex-col h-[400px]">
                    <div class="flex justify-between items-center mb-4">
                        <h2 class="text-md font-bold font-outfit tracking-wide"><i class="fa-solid fa-history text-indigo-400 mr-2"></i> Recent Trade Resolutions</h2>
                        <span class="text-xs text-slate-400">Last 10 trades</span>
                    </div>
                    <div class="overflow-y-auto flex-1 pr-1">
                        <table class="w-full text-left border-collapse">
                            <thead>
                                <tr class="text-xs font-bold uppercase text-slate-400 border-b border-indigo-950/80">
                                    <th class="pb-3 w-[15%]">Time</th>
                                    <th class="pb-3">Config</th>
                                    <th class="pb-3">Market</th>
                                    <th class="pb-3">Outcome</th>
                                    <th class="pb-3">Result</th>
                                    <th class="pb-3">Net PnL</th>
                                </tr>
                            </thead>
                            <tbody id="trade-history-body" class="text-sm divide-y divide-indigo-950/40">
                                <!-- Loaded dynamically -->
                                <tr>
                                    <td colspan="5" class="py-6 text-center text-slate-500 text-xs">No trade history recorded yet</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
            
            <!-- Signal Audit Log -->
            <div class="bg-black/30 border border-indigo-950/40 rounded-2xl p-6 backdrop-blur-md flex flex-col h-[400px] mt-6">
                <div class="flex justify-between items-center mb-4">
                    <div>
                        <h2 class="text-md font-bold font-outfit tracking-wide"><i class="fa-solid fa-satellite-dish text-indigo-400 mr-2"></i> Signal Audit Log (Predictions & Decisions)</h2>
                        <p class="text-xs text-slate-400 mt-0.5">Real-time audit log of all processed predictions from the inference service</p>
                    </div>
                    <span id="signals-count" class="px-2 py-0.5 rounded bg-indigo-950 text-indigo-400 text-xs font-bold border border-indigo-800/40">0 Processed</span>
                </div>
                <div class="overflow-y-auto flex-1 pr-1">
                    <table class="w-full text-left border-collapse">
                        <thead>
                            <tr class="text-xs font-bold uppercase text-slate-400 border-b border-indigo-950/80">
                                <th class="pb-3 w-[10%]">Time</th>
                                <th class="pb-3 w-[22%]">Market ID</th>
                                <th class="pb-3 w-[8%] text-center">Prob (UP)</th>
                                <th class="pb-3 w-[8%] text-center">Confidence</th>
                                <th class="pb-3 w-[8%] text-center">UP Price</th>
                                <th class="pb-3 w-[8%] text-center">DOWN Price</th>
                                <th class="pb-3 w-[36%]">Engine Decisions</th>
                            </tr>
                        </thead>
                        <tbody id="signals-log-body" class="text-sm divide-y divide-indigo-950/40 text-slate-300">
                            <tr>
                                <td colspan="7" class="py-6 text-center text-slate-500 text-xs">Waiting for prediction signals from the inference service stream...</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </main>

        <script>
            let chartInstance = null;
            const colors = ['#3b82f6'];
            const configKeys = ['real_execution'];
            
            // Format UTC ISO timestamp to Jakarta local time (Asia/Jakarta, UTC+7)
            function formatJakartaTime(isoString, includeDate = false) {
                if (!isoString) return '';
                // Append 'Z' to treat as UTC if timezone offset is not explicitly provided
                const cleanIso = isoString.endsWith('Z') || isoString.includes('+') ? isoString : isoString + 'Z';
                const dateObj = new Date(cleanIso);
                if (isNaN(dateObj.getTime())) return isoString;
                
                const options = {
                    timeZone: 'Asia/Jakarta',
                    hour: '2-digit',
                    minute: '2-digit',
                    hour12: false
                };
                
                if (includeDate) {
                    options.month = '2-digit';
                    options.day = '2-digit';
                    return dateObj.toLocaleString('en-GB', options).replace(',', '');
                } else {
                    options.second = '2-digit';
                    return dateObj.toLocaleTimeString('en-GB', options);
                }
            }
            
            // Initialization
            window.addEventListener('DOMContentLoaded', () => {
                initChart();
                refreshData();
                setInterval(refreshData, 10000); // refresh every 10 seconds
            });

            function initChart() {
                const ctx = document.getElementById('equityChart').getContext('2d');
                chartInstance = new Chart(ctx, {
                    type: 'line',
                    data: {
                        datasets: []
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        interaction: {
                            intersect: false,
                            mode: 'index',
                        },
                        plugins: {
                            legend: {
                                display: true,
                                position: 'top',
                                labels: { color: '#94a3b8', font: { family: 'Inter', size: 11 } }
                            },
                            tooltip: {
                                padding: 12,
                                bodyFont: { family: 'Inter' },
                                titleFont: { family: 'Inter', weight: 'bold' },
                                callbacks: {
                                    title: function(context) {
                                        if (context && context.length > 0) {
                                            const xValue = context[0].parsed.x;
                                            return formatJakartaTime(new Date(xValue).toISOString(), true);
                                        }
                                        return '';
                                    }
                                }
                            }
                        },
                        scales: {
                            x: {
                                type: 'linear',
                                grid: { color: '#1e293b', alpha: 0.1 },
                                ticks: { 
                                    color: '#64748b', 
                                    font: { family: 'Inter', size: 10 },
                                    callback: function(value) {
                                        return formatJakartaTime(new Date(value).toISOString(), true);
                                    }
                                }
                            },
                            y: {
                                grid: { color: '#1e293b', alpha: 0.1 },
                                ticks: { color: '#64748b', font: { family: 'Inter', size: 10 } }
                            }
                        }
                    }
                });
            }

            async function refreshData() {
                const syncIcon = document.getElementById('sync-icon');
                syncIcon.classList.add('fa-spin');
                
                try {
                    // 1. Fetch Metrics
                    const response = await fetch('/api/metrics');
                    const metrics = await response.json();
                    
                    // 2. Fetch Open Positions
                    const posResponse = await fetch('/api/positions');
                    const openPos = await posResponse.json();

                    // 3. Fetch History
                    const histResponse = await fetch('/api/history');
                    const historyData = await histResponse.json();
                    
                    // 4. Fetch Signals Log
                    const sigResponse = await fetch('/api/signals');
                    const signalsData = await sigResponse.json();

                    updateDashboard(metrics, openPos, historyData, signalsData);
                } catch (e) {
                    console.error("Error refreshing dashboard data:", e);
                } finally {
                    setTimeout(() => syncIcon.classList.remove('fa-spin'), 600);
                }
            }

            function updateDashboard(metrics, openPos, historyData, signalsData) {
                // Configs Matrix
                const matrixContainer = document.getElementById('configs-matrix');
                matrixContainer.innerHTML = '';
                
                let totalTradesCount = 0;
                let maxWinRate = 0.0;
                let maxNetPnl = -99999.0;
                let chartDatasets = [];
                
                let i = 0;
                for (const [cid, m] of Object.entries(metrics)) {
                    totalTradesCount += m.total_trades;
                    if (m.win_rate > maxWinRate) maxWinRate = m.win_rate;
                    if (m.total_pnl > maxNetPnl) maxNetPnl = m.total_pnl;

                    // Build dynamic config card
                    const returnColor = m.total_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
                    const sign = m.total_pnl >= 0 ? '+' : '';
                    
                    const card = `
                    <div class="bg-black/30 border border-indigo-950/40 rounded-2xl p-5 backdrop-blur-md flex flex-col justify-between hover:border-indigo-800/40 transition">
                        <div>
                            <div class="flex justify-between items-start gap-2">
                                <h4 class="font-semibold font-outfit text-sm text-slate-100">${m.name}</h4>
                                <span class="text-[9px] font-bold px-2 py-0.5 rounded bg-indigo-950 text-indigo-400 border border-indigo-950">ID: ${cid === 'real_execution' ? 'Live' : cid}</span>
                            </div>
                            <div class="mt-4 flex items-baseline gap-2">
                                <span class="text-2xl font-bold font-outfit ${returnColor}">${sign}$${m.total_pnl.toFixed(2)}</span>
                                <span class="text-xs font-semibold ${returnColor}">(${sign}${m.return_pct.toFixed(2)}%)</span>
                            </div>
                        </div>
                        <div class="grid grid-cols-3 gap-2 mt-5 pt-4 border-t border-indigo-950/40 text-center text-xs">
                            <div>
                                <p class="text-[10px] text-slate-400 uppercase tracking-wider font-bold">Trades</p>
                                <p class="font-bold text-slate-200 mt-1">${m.total_trades}</p>
                            </div>
                            <div>
                                <p class="text-[10px] text-slate-400 uppercase tracking-wider font-bold">Win Rate</p>
                                <p class="font-bold text-slate-200 mt-1">${(m.win_rate*100).toFixed(1)}%</p>
                            </div>
                            <div>
                                <p class="text-[10px] text-slate-400 uppercase tracking-wider font-bold">Active</p>
                                <p class="font-bold text-indigo-400 mt-1">${m.open_positions}</p>
                            </div>
                        </div>
                    </div>
                    `;
                    matrixContainer.insertAdjacentHTML('beforeend', card);

                    // Add to chart datasets
                    const curveData = m.equity_curve.map((eq) => {
                        const cleanIso = eq.timestamp.endsWith('Z') || eq.timestamp.includes('+') ? eq.timestamp : eq.timestamp + 'Z';
                        return {
                            x: new Date(cleanIso).getTime(),
                            y: eq.capital
                        };
                    });
                    
                    chartDatasets.push({
                        label: cid === 'real_execution' ? 'Live Simulation' : cid,
                        data: curveData,
                        borderColor: colors[i % colors.length],
                        backgroundColor: colors[i % colors.length] + '10',
                        borderWidth: 2,
                        tension: 0.1,
                        pointRadius: curveData.length < 20 ? 3 : 0
                    });

                    i++;
                }

                // Update Overview Cards
                document.getElementById('agg-trades').textContent = totalTradesCount;
                document.getElementById('best-win-rate').textContent = (maxWinRate * 100).toFixed(2) + '%';
                
                const pnlSign = maxNetPnl >= 0 ? '+' : '';
                const pnlColor = maxNetPnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
                const pnlEl = document.getElementById('best-net-pnl');
                pnlEl.textContent = `${pnlSign}$${maxNetPnl.toFixed(2)}`;
                pnlEl.className = `text-3xl font-bold font-outfit mt-1 ${pnlColor}`;

                // Update Chart
                if (chartInstance) {
                    chartInstance.data.datasets = chartDatasets;
                    chartInstance.update();
                }

                // Update Active Positions
                const posBody = document.getElementById('open-positions-body');
                posBody.innerHTML = '';
                let totalOpenCount = 0;
                
                for (const [cid, posDict] of Object.entries(openPos)) {
                    const engineName = metrics[cid].name;
                    for (const [pid, p] of Object.entries(posDict)) {
                        totalOpenCount++;
                        const timestampStr = formatJakartaTime(p.entry_time);
                        const unrealizedPnl = p.unrealized_pnl || 0.0;
                        const pnlColor = unrealizedPnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
                        const pnlSign = unrealizedPnl >= 0 ? '+' : '';
                        
                        const row = `
                        <tr class="hover:bg-indigo-950/10">
                            <td class="py-3 font-semibold text-xs text-slate-400">${timestampStr}</td>
                            <td class="py-3 font-semibold text-xs text-indigo-300">${cid === 'real_execution' ? 'Live' : engineName}</td>
                            <td class="py-3 font-mono text-xs">${p.market_id}</td>
                            <td class="py-3 text-xs"><span class="px-2 py-0.5 rounded text-[10px] font-bold ${p.outcome === 'UP' ? 'bg-emerald-500/10 text-emerald-400' : 'bg-rose-500/10 text-rose-400'}">${p.outcome}</span></td>
                            <td class="py-3 font-mono text-xs">$${p.fill_price.toFixed(4)}</td>
                            <td class="py-3 font-mono text-xs">${(p.shares || 0.0).toFixed(2)}</td>
                            <td class="py-3 font-mono text-xs">$${(p.current_price || p.fill_price).toFixed(4)}</td>
                            <td class="py-3 font-mono text-xs">$${p.size.toFixed(2)}</td>
                            <td class="py-3 font-mono text-xs font-bold ${pnlColor}">${pnlSign}$${unrealizedPnl.toFixed(2)}</td>
                        </tr>
                        `;
                        posBody.insertAdjacentHTML('beforeend', row);
                    }
                }
                
                document.getElementById('open-positions-count').textContent = `${totalOpenCount} Active`;
                if (totalOpenCount === 0) {
                    posBody.innerHTML = '<tr><td colspan="9" class="py-6 text-center text-slate-500 text-xs">No active positions currently open</td></tr>';
                }

                // Update Trade History
                const histBody = document.getElementById('trade-history-body');
                histBody.innerHTML = '';
                let historyList = [];
                
                for (const [cid, list] of Object.entries(historyData)) {
                    const engineName = metrics[cid].name;
                    list.forEach(h => {
                        historyList.push({
                            ...h,
                            engineName: engineName
                        });
                    });
                }

                // Sort history by resolved timestamp descending
                historyList.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
                const recentHistory = historyList.slice(0, 10);

                recentHistory.forEach(h => {
                    const pnlColor = h.pnl >= 0 ? 'text-emerald-400' : 'text-rose-400';
                    const pnlSign = h.pnl >= 0 ? '+' : '';
                    const timestampStr = formatJakartaTime(h.timestamp, true);
                    
                    const row = `
                    <tr class="hover:bg-indigo-950/10">
                        <td class="py-3 font-semibold text-xs text-slate-400">${timestampStr}</td>
                        <td class="py-3 font-semibold text-xs text-indigo-300">${h.engineName === 'Live Execution Simulation' ? 'Live' : h.engineName}</td>
                        <td class="py-3 font-mono text-xs">${h.market_id}</td>
                        <td class="py-3 text-xs"><span class="px-2 py-0.5 rounded text-[10px] font-bold ${h.outcome === 'UP' ? 'bg-emerald-500/10 text-emerald-400' : 'bg-rose-500/10 text-rose-400'}">${h.outcome}</span></td>
                        <td class="py-3 text-xs"><span class="px-2 py-0.5 rounded text-[10px] font-bold ${h.won ? 'bg-emerald-500/15 text-emerald-400' : 'bg-rose-500/15 text-rose-400'}">${h.won ? 'WIN' : 'LOSS'}</span></td>
                        <td class="py-3 font-mono text-xs font-bold ${pnlColor}">${pnlSign}$${h.pnl.toFixed(2)}</td>
                    </tr>
                    `;
                    histBody.insertAdjacentHTML('beforeend', row);
                });

                if (historyList.length === 0) {
                    histBody.innerHTML = '<tr><td colspan="5" class="py-6 text-center text-slate-500 text-xs">No trade history recorded yet</td></tr>';
                }

                // Update Signals Log
                const sigBody = document.getElementById('signals-log-body');
                if (sigBody && signalsData) {
                    sigBody.innerHTML = '';
                    document.getElementById('signals-count').textContent = `${signalsData.length} Processed`;
                    
                    signalsData.forEach(s => {
                        const timeStr = formatJakartaTime(s.timestamp);
                        
                        let evalHtml = '<div class="flex flex-col gap-1 text-[11px]">';
                        for (const [cid, evalInfo] of Object.entries(s.evaluations)) {
                            const configLabel = cid === 'real_execution' ? 'Live' : cid;
                            const decision = evalInfo.decision;
                            let bgClass = 'bg-slate-900/60 text-slate-400 border border-slate-900/50';
                            if (decision.includes('Opened')) {
                                bgClass = 'bg-emerald-950/60 text-emerald-400 border border-emerald-900/50 font-semibold';
                            } else if (decision.includes('already open')) {
                                bgClass = 'bg-amber-950/40 text-amber-500 border border-amber-950/50';
                            }
                            
                            evalHtml += `
                            <div class="flex items-center gap-1.5 justify-between">
                                <span class="text-slate-400 font-medium">${configLabel}:</span>
                                <span class="px-1.5 py-0.5 rounded text-[10px] ${bgClass} truncate max-w-[200px]" title="${decision}">${decision}</span>
                            </div>
                            `;
                        }
                        evalHtml += '</div>';
                        
                        // Determine which price is relevant based on model decision
                        const upPrice = s.up_price != null ? s.up_price : s.current_price;
                        const downPrice = s.down_price != null ? s.down_price : (1.0 - s.current_price);
                        // Highlight the active price: if prob >= 0.5 the model leans UP, else DOWN
                        const upHighlight = s.probability_up >= 0.5 ? 'text-emerald-400 font-semibold' : 'text-slate-400';
                        const downHighlight = s.probability_up < 0.5 ? 'text-rose-400 font-semibold' : 'text-slate-400';
                        
                        const row = `
                        <tr class="hover:bg-indigo-950/10 align-top">
                            <td class="py-3 font-semibold text-xs text-slate-400">${timeStr}</td>
                            <td class="py-3 font-mono text-xs text-indigo-200">${s.market_id}</td>
                            <td class="py-3 text-center font-mono text-xs font-semibold ${s.probability_up >= 0.5 ? 'text-emerald-400' : 'text-rose-400'}">${(s.probability_up * 100).toFixed(1)}%</td>
                            <td class="py-3 text-center font-mono text-xs">${(s.confidence * 100).toFixed(1)}%</td>
                            <td class="py-3 text-center font-mono text-xs ${upHighlight}">$${upPrice.toFixed(4)}</td>
                            <td class="py-3 text-center font-mono text-xs ${downHighlight}">$${downPrice.toFixed(4)}</td>
                            <td class="py-3">${evalHtml}</td>
                        </tr>
                        `;
                        sigBody.insertAdjacentHTML('beforeend', row);
                    });
                    
                    if (signalsData.length === 0) {
                        sigBody.innerHTML = '<tr><td colspan="7" class="py-6 text-center text-slate-500 text-xs">Waiting for prediction signals from the inference service stream...</td></tr>';
                    }
                }
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)
