"""Main live execution agent. Subscribes to signals, queries ML inference, and submits live orders."""

import os
import json
import time
import asyncio
import requests
import redis
import structlog
from eth_account import Account
from typing import Optional
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

logger = structlog.get_logger()

# Gamma API URL for dynamically resolving token IDs
GAMMA_API_URL = os.getenv("GAMMA_API_URL", "https://gamma-api.polymarket.com")

# Safety: do not enter a market with less than this many seconds remaining
# before its endDate. Gives orderbook/slippage checks time to settle.
MIN_REMAINING_SECONDS = int(os.getenv("MIN_REMAINING_SECONDS", "60"))

# Min seconds that must have elapsed after market start before we can enter
MIN_ELAPSED_SECONDS = int(os.getenv("MIN_ELAPSED_SECONDS", "30"))

# Whether to allow entering a market after its endDate (post-window / completed candles)
ALLOW_POST_WINDOW_ENTRY = os.getenv("ALLOW_POST_WINDOW_ENTRY", "false").lower() == "true"

# Polymarket flips a market's `closed` flag to True the instant it resolves,
# and the candle engine only publishes `is_complete=true` candles. By the
# time a completed-candle event reaches us, the Gamma API already reports
# `closed=True` — so we cannot use that flag as a gate. Instead we use
# `endDate` as the source of truth and allow a small post-end grace window
# so a fresh completed candle (published at/just-after close) is still
# actionable. Anything older than this is treated as stale and rejected.
#
# Keep this small: the executor's full flow (Gamma + inference + token
# resolution + orderbook + order placement) takes ~3-5s after receiving
# the candle event, so 10s is enough headroom for a fresh event while
# rejecting markets whose orderbooks have already drained.
POST_END_GRACE_SECONDS = 10

# How far back to look in the Redis stream on startup. Must be larger than
# POST_END_GRACE_SECONDS so the active-window check has a chance to accept
# fresh events, but small enough to skip days of stale historical events
# that would all be rejected anyway.
STREAM_LOOKBACK_SECONDS = 120

# Bound memory of the executed_cycles set by dropping entries older than this.
CYCLE_RETENTION = timedelta(hours=1)

# How long to wait after a candle event for the feature computer to publish
# the latest technical indicators into the Redis cache.
INFERENCE_WARMUP_SECONDS = 1.5


def get_market_tokens(market_id: str) -> tuple[Optional[str], Optional[str]]:
    """
    Fetch the YES and NO CLOB token IDs for a market from the Polymarket Gamma API.

    Returns:
        tuple: (yes_token_id, no_token_id) or (None, None) on failure.
    """
    url = f"{GAMMA_API_URL}/markets/{market_id}"
    try:
        logger.info("Resolving contract token IDs from Gamma API", market_id=market_id)
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            clob_tokens_raw = data.get("clobTokenIds", "[]")
            token_ids = json.loads(clob_tokens_raw)
            if len(token_ids) >= 2:
                return token_ids[0], token_ids[1]  # YES is index 0, NO is index 1
            logger.error(
                "Token resolution failed: Gamma API returned fewer than 2 token IDs",
                market_id=market_id, tokens=token_ids,
            )
            return None, None
        logger.error(
            "Token resolution failed: Gamma API non-200",
            market_id=market_id, status=resp.status_code, body=resp.text,
        )
    except Exception as e:
        logger.error(
            "Token resolution failed: exception calling Gamma API",
            market_id=market_id, error=str(e),
        )
    return None, None


def is_market_in_active_window(
    market_id: str,
    candle_timeframe: str,
    min_remaining_seconds: int = MIN_REMAINING_SECONDS,
) -> bool:
    """
    Check if the current time falls within the market's actual active trading interval.
    Validates that the market is a BTC 5-minute market, is active, and is not within
    ``min_remaining_seconds`` of its endDate. Uses Asia/Seoul / KST as the trading TZ
    and falls back to slug parsing when metadata dates are missing.
    """
    import re

    tz_kst = ZoneInfo("Asia/Seoul")
    now_kst = datetime.now(tz_kst)

    url = f"{GAMMA_API_URL}/markets/{market_id}"
    try:
        resp = requests.get(url, timeout=5)
        if resp.status_code != 200:
            logger.error(
                "Active window check failed: Gamma API non-200",
                market_id=market_id, status=resp.status_code,
            )
            return False

        data = resp.json()
        slug = data.get("slug", "").lower()
        title = data.get("title", "").lower()
        question = data.get("question", "").lower()
        active = data.get("active", False)
        closed = data.get("closed", False)

        # 1. Active check. We deliberately do NOT skip on `closed=True`:
        #    Polymarket flips that flag the instant a market resolves, and
        #    the candle engine only publishes `is_complete=true` candles,
        #    so every legitimate candle event arrives while `closed=True`.
        #    `endDate` below is the real timing guard.
        if not active:
            logger.info(
                "Skip: market is not active",
                market_id=market_id, active=active, closed=closed,
            )
            return False

        # 2. Asset validation (must be BTC/Bitcoin)
        is_btc = (
            "btc" in slug or "bitcoin" in slug
            or "btc" in question or "bitcoin" in question
            or "btc" in title or "bitcoin" in title
        )
        if not is_btc:
            logger.info(
                "Skip: market is not a BTC market",
                market_id=market_id, slug=slug, title=title,
            )
            return False

        # 3. Timeframe validation (must be 5m, no 15m or others allowed)
        if candle_timeframe != "5m":
            logger.info(
                "Skip: candle timeframe is not 5m",
                market_id=market_id, candle_timeframe=candle_timeframe,
            )
            return False

        if "15m" in slug or "15-minute" in slug or "15-min" in slug:
            logger.info(
                "Skip: market is a 15m market based on slug",
                market_id=market_id, slug=slug,
            )
            return False

        # 4. Retrieve start & end times from metadata or slug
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
                logger.warning(
                    "Failed to parse market start/end dates, falling back to slug parsing",
                    market_id=market_id, error=str(ex),
                )

        # Fallback to slug parsing if dates are missing or failed to parse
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
            logger.error(
                "Active window check failed: could not determine market start/end times",
                market_id=market_id, slug=slug,
            )
            return False

        # 5. Duration must be 5 minutes
        if duration_sec is not None and duration_sec != 300:
            logger.info(
                "Skip: market duration is not 5 minutes",
                market_id=market_id, duration_seconds=duration_sec,
            )
            return False

        # 6. Window validation using Asia/Seoul timezone as source of truth.
        #    Allow a small post-end grace window so a fresh completed candle
        #    (published at/just-after market close) is still actionable.
        seconds_since_end = (now_kst - end_kst).total_seconds()
        elapsed_seconds = (now_kst - start_kst).total_seconds()
        remaining_seconds = (end_kst - now_kst).total_seconds()

        # Check if market has not started yet
        if now_kst < start_kst:
            logger.info(
                "Skip: market not yet started",
                market_id=market_id,
                start_kst=start_kst.isoformat(),
                end_kst=end_kst.isoformat(),
                now_kst=now_kst.isoformat(),
            )
            return False

        # Enforce MIN_ELAPSED_SECONDS to avoid entering pre-window or at the very start of the window
        if elapsed_seconds < MIN_ELAPSED_SECONDS:
            logger.info(
                "Skip: market has not elapsed minimum duration",
                market_id=market_id,
                elapsed_seconds=elapsed_seconds,
                min_elapsed_seconds=MIN_ELAPSED_SECONDS,
            )
            return False

        # Enforce post-window entry block if ALLOW_POST_WINDOW_ENTRY is false
        if remaining_seconds <= 0 and not ALLOW_POST_WINDOW_ENTRY:
            logger.info(
                "Skip: market is closed and post-window entry is disallowed",
                market_id=market_id,
                remaining_seconds=remaining_seconds,
                allow_post_window_entry=ALLOW_POST_WINDOW_ENTRY,
            )
            return False

        # Enforce post-end grace check
        if seconds_since_end > POST_END_GRACE_SECONDS:
            logger.info(
                "Skip: market outside active window (post-end grace exceeded)",
                market_id=market_id,
                start_kst=start_kst.isoformat(),
                end_kst=end_kst.isoformat(),
                now_kst=now_kst.isoformat(),
                seconds_since_end=seconds_since_end,
                post_end_grace_seconds=POST_END_GRACE_SECONDS,
            )
            return False

        # 7. Safety check: never enter a market that is about to close.
        # Only applies while the market is still in its active window (remaining_seconds >= 0)
        if remaining_seconds >= 0 and remaining_seconds < min_remaining_seconds:
            logger.info(
                "Skip: market has less than minimum remaining seconds",
                market_id=market_id,
                remaining_seconds=remaining_seconds,
                min_remaining_seconds=min_remaining_seconds,
            )
            return False

        logger.info(
            "Market validated in active window",
            market_id=market_id,
            slug=slug,
            condition_id=data.get("conditionId"),
            start_kst=start_kst.isoformat(),
            end_kst=end_kst.isoformat(),
            now_kst=now_kst.isoformat(),
            remaining_seconds=remaining_seconds,
            seconds_since_end=seconds_since_end,
            duration_sec=duration_sec,
        )
        return True

    except Exception as e:
        logger.error(
            "Active window check failed: exception",
            market_id=market_id, error=str(e),
        )
    return False


class LiveExecutionAgent:
    def __init__(self):
        # 1. Load Configurations from environment variables
        self.redis_url = os.getenv("REDIS_URL", "redis://redis:6379")
        self.inference_url = os.getenv("INFERENCE_URL", "http://inference-service:9102/predict")

        # Polymarket Credentials
        self.api_key = os.getenv("POLYMARKET_API_KEY", "")
        self.api_secret = os.getenv("POLYMARKET_API_SECRET", os.getenv("POLYMARKET_SECRET", ""))
        self.api_passphrase = os.getenv("POLYMARKET_API_PASSPHRASE", os.getenv("POLYMARKET_PASSPHRASE", ""))
        self.private_key = os.getenv("POLYGON_PRIVATE_KEY", "")
        self.funder_address = os.getenv("POLYMARKET_FUNDER_ADDRESS", "")
        self.sig_type = 0

        # Risk Management Settings
        self.position_size_pct = float(os.getenv("POSITION_SIZE_PCT", "0.01"))  # 1% per trade
        self.confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))  # Min 60% confidence

        # Markets/cycles we have already triggered an actual dry-run or live
        # order for. These sets are only mutated AFTER a successful trigger so
        # that NO_TRADE / low-confidence / API-failure paths remain free to
        # re-evaluate on the next valid candle event.
        self.executed_markets: set[str] = set()
        self.executed_cycles: set[str] = set()
        self.orderbook_cache: dict[str, tuple[dict, float]] = {}

        # 2. Check if credentials are present and not placeholders
        self.has_credentials = all([self.api_key, self.api_secret, self.api_passphrase, self.private_key])
        if self.has_credentials:
            placeholders = ["your_", "placeholder", "here"]
            for val in [self.api_key, self.api_secret, self.api_passphrase, self.private_key]:
                if any(p in val.lower() for p in placeholders):
                    self.has_credentials = False
                    break

        # Derive wallet address
        self.wallet_address = Account.from_key(self.private_key).address if (self.private_key and self.has_credentials) else ""

        if not self.has_credentials:
            logger.warning(
                "Execution Engine started in DRY-RUN mode. Missing POLYMARKET_API_KEY or POLYGON_PRIVATE_KEY. No live trades will be submitted."
            )
            self.clob_client = None
        else:
            clob_url = os.getenv("POLYMARKET_CLOB_URL", "https://clob.polymarket.com")
            try:
                from py_clob_client_v2 import ClobClient, ApiCreds, SignatureTypeV2

                creds = ApiCreds(
                    api_key=self.api_key,
                    api_secret=self.api_secret,
                    api_passphrase=self.api_passphrase
                )

                sig_type = SignatureTypeV2.POLY_PROXY if self.funder_address else SignatureTypeV2.EOA
                self.sig_type = sig_type.value
                self.clob_client = ClobClient(
                    host=clob_url,
                    chain_id=137,
                    key=self.private_key,
                    creds=creds,
                    signature_type=sig_type,
                    funder=self.funder_address if self.funder_address else None
                )

                # Test connection & retrieve current balance
                balance = self.get_balance()
                logger.info("Live trading credentials validated", signer=self.wallet_address, funder=self.funder_address, usdc_balance=balance)
            except Exception as e:
                logger.error("Failed to initialize Polymarket CLOB client, falling back to DRY-RUN mode", error=str(e))
                self.has_credentials = False
                self.clob_client = None

    def get_balance(self) -> float:
        if not self.clob_client:
            return 0.0
        try:
            from py_clob_client_v2 import BalanceAllowanceParams, AssetType

            params = BalanceAllowanceParams(
                asset_type=AssetType.COLLATERAL,
                signature_type=self.sig_type
            )

            # Sync the balance cache with the blockchain
            try:
                self.clob_client.update_balance_allowance(params=params)
            except Exception as e:
                logger.warning("Failed to sync balance allowance with blockchain", error=str(e))

            res = self.clob_client.get_balance_allowance(params=params)
            raw_balance = float(res.get("balance", "0"))
            return raw_balance / 1000000.0
        except Exception as e:
            logger.error("Failed to fetch balance from CLOB", error=str(e))
            return 0.0

    def get_orderbook(self, token_id: str) -> Optional[dict]:
        # First check cache (valid for 5 minutes / 300 seconds)
        if token_id in self.orderbook_cache:
            book, ts = self.orderbook_cache[token_id]
            if time.time() - ts < 300:
                logger.info("Using cached orderbook snapshot", token_id=token_id, age=time.time() - ts)
                return book

        if not self.clob_client:
            return None
        try:
            book = self.clob_client.get_order_book(token_id=token_id)
            if book:
                self.orderbook_cache[token_id] = (book, time.time())
            return book
        except Exception as e:
            logger.error("Failed to fetch orderbook from CLOB", error=str(e))
            return None

    async def wait_for_fill(self, order_id: str, timeout: float = 3.0, interval: float = 0.5) -> bool:
        if not self.clob_client:
            return True # Dry run, assume filled
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                order_details = self.clob_client.get_order(order_id)
                status = order_details.get("status", "").upper()
                if status == "FILLED":
                    logger.info("Order fully filled", order_id=order_id)
                    return True
                if status == "CANCELED":
                    logger.warning("Order was canceled", order_id=order_id)
                    return False
                logger.debug("Polling order status", order_id=order_id, status=status)
            except Exception as e:
                logger.warning("Error polling order status", order_id=order_id, error=str(e))
            await asyncio.sleep(interval)
        return False

    async def prefetch_orderbooks_on_cycle(self):
        """When a new 5m cycle begins, pre-fetch orderbooks for all active 5m markets in parallel and cache them."""
        url = f"{GAMMA_API_URL}/markets?tag=btc&active=true&closed=false&limit=100"
        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code != 200:
                logger.error("Failed to fetch active markets for pre-fetch", status=resp.status_code)
                return
            markets = resp.json()
        except Exception as e:
            logger.error("Failed to call Gamma API for pre-fetch", error=str(e))
            return

        target_markets = []
        for market in markets:
            market_id = market.get("id")
            slug = market.get("slug", "").lower()
            
            # Duration check (must be 5m, meaning 300 seconds)
            start_date_str = market.get("eventStartTime") or market.get("startDate")
            end_date_str = market.get("endDate")
            is_5m = False
            if start_date_str and end_date_str:
                try:
                    start_dt = datetime.fromisoformat(start_date_str.replace("Z", "+00:00"))
                    end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                    duration = (end_dt - start_dt).total_seconds()
                    if duration == 300:
                        is_5m = True
                except Exception:
                    pass
            
            if "15m" in slug or "15-minute" in slug or "15-min" in slug:
                is_5m = False
                
            if is_5m and market_id:
                clob_tokens_raw = market.get("clobTokenIds", "[]")
                try:
                    token_ids = json.loads(clob_tokens_raw)
                    if len(token_ids) >= 2:
                        target_markets.append((market_id, token_ids[0], token_ids[1]))
                except Exception:
                    pass

        if not target_markets:
            logger.info("No active 5m markets found to pre-fetch")
            return

        logger.info("Pre-fetching orderbooks for active 5m markets", count=len(target_markets))

        async def fetch_one(market_id, yes_token, no_token):
            loop = asyncio.get_running_loop()
            try:
                yes_book = await loop.run_in_executor(None, self.get_orderbook, yes_token)
                no_book = await loop.run_in_executor(None, self.get_orderbook, no_token)
                if yes_book:
                    self.orderbook_cache[yes_token] = (yes_book, time.time())
                if no_book:
                    self.orderbook_cache[no_token] = (no_book, time.time())
            except Exception as e:
                logger.error("Failed to pre-fetch orderbook for market", market_id=market_id, error=str(e))

        tasks = [fetch_one(m_id, y_tok, n_tok) for m_id, y_tok, n_tok in target_markets]
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("Pre-fetched orderbooks complete", cache_size=len(self.orderbook_cache))

    async def prefetch_loop(self):
        """Background loop that triggers pre-fetching at the start of each KST 5m cycle."""
        logger.info("Starting orderbook pre-fetch background loop")
        last_cycle = ""
        while True:
            try:
                current_cycle = self._get_current_kst_cycle_id()
                if current_cycle != last_cycle:
                    last_cycle = current_cycle
                    await self.prefetch_orderbooks_on_cycle()
            except Exception as e:
                logger.error("Error in prefetch loop", error=str(e))
            await asyncio.sleep(10)

    def place_order(self, token_id: str, price: float, shares: float, side: str) -> Optional[dict]:
        if not self.clob_client:
            return None
        try:
            from py_clob_client_v2 import OrderArgs, PartialCreateOrderOptions, Side
            side_enum = Side.BUY if side.upper() == "BUY" else Side.SELL
            return self.clob_client.create_and_post_order(
                order_args=OrderArgs(
                    token_id=token_id,
                    price=price,
                    size=shares,
                    side=side_enum
                ),
                options=PartialCreateOrderOptions(tick_size="0.01", neg_risk=False)
            )
        except Exception as e:
            logger.error("Failed to place order via CLOB client", error=str(e))
            return None

    async def start(self):
        """Subscribe to Redis Stream and wait for signals to process."""
        logger.info("Starting live execution loop...")

        # Start pre-fetch background task (Option C)
        asyncio.create_task(self.prefetch_loop())

        while True:
            try:
                r = redis.from_url(self.redis_url, decode_responses=True)
                r.ping()

                stream_name = "market:candles"
                # Start from a recent timestamp (STREAM_LOOKBACK_SECONDS ago),
                # not from "$" (would miss events created just before startup)
                # and not from "0" (would drain days of stale events that
                # all fail the active-window check). Anything older than
                # STREAM_LOOKBACK_SECONDS will be rejected as stale by the
                # post-end grace check in is_market_in_active_window anyway.
                lookback_ms = int((time.time() - STREAM_LOOKBACK_SECONDS) * 1000)
                last_id = f"{lookback_ms}-0"
                logger.info(
                    "Connected to Redis. Waiting for 5m candle events...",
                    stream=stream_name,
                    starting_from=last_id,
                    lookback_seconds=STREAM_LOOKBACK_SECONDS,
                )
                last_heartbeat = time.time()

                while True:
                    # Periodic housekeeping: bound the executed_cycles set.
                    self._prune_old_cycles()
                    if time.time() - last_heartbeat > 30:
                        logger.info("Heartbeat: live execution loop is active. Waiting for 5m candle events...")
                        last_heartbeat = time.time()

                    # Non-blocking poll on stream (block 2s, then loop again).
                    response = r.xread({stream_name: last_id}, count=10, block=2000)

                    if not response:
                        await asyncio.sleep(0.1)
                        continue

                    for stream, messages in response:
                        for msg_id, payload in messages:
                            last_id = msg_id
                            await self.process_candle_event(payload)

            except Exception as e:
                logger.error("Redis stream polling connection lost. Reconnecting in 5s...", error=str(e))
                await asyncio.sleep(5)

    def _get_current_kst_cycle_id(self) -> str:
        tz_kst = ZoneInfo("Asia/Seoul")
        now_kst = datetime.now(tz_kst)
        minute = (now_kst.minute // 5) * 5
        cycle_start = now_kst.replace(minute=minute, second=0, microsecond=0)
        return cycle_start.strftime("%Y%m%d%H%M")

    def _prune_old_cycles(self) -> None:
        """Drop executed_cycles entries older than CYCLE_RETENTION to bound memory.

        Cycle IDs are zero-padded ``YYYYMMDDHHMM`` strings, so lexicographic
        comparison is equivalent to chronological comparison.
        """
        if not self.executed_cycles:
            return
        try:
            tz_kst = ZoneInfo("Asia/Seoul")
            cutoff = datetime.now(tz_kst) - CYCLE_RETENTION
            cutoff_id = cutoff.strftime("%Y%m%d%H%M")
            self.executed_cycles = {
                c for c in self.executed_cycles
                if (c.split(":", 1)[1] if ":" in c else c) >= cutoff_id
            }
        except Exception:
            # Best-effort cleanup; never let housekeeping kill the loop.
            pass

    async def process_candle_event(self, payload: dict):
        """Process a candle stream event, query the ML model, and trigger execution.

        Skips (with a structured log) are non-fatal: the next valid candle event
        for a later 5m KST cycle will be evaluated independently. The
        ``executed_markets`` / ``executed_cycles`` sets are only mutated AFTER
        a successful dry-run trigger or live order placement, so transient
        failures (NO_TRADE, low confidence, API errors) do not lock the market
        out of a retry within the same cycle.
        """
        market_id = payload.get("market_id")
        timeframe = payload.get("timeframe")
        is_complete = payload.get("is_complete")
        close_odds = float(payload.get("close_odds", 0.5))

        # 1. Required field validation
        if not market_id:
            logger.warning(
                "Skip: candle event missing market_id",
                payload_keys=list(payload.keys()),
            )
            return

        if timeframe != "5m":
            logger.info(
                "Skip: candle event timeframe is not 5m",
                market_id=market_id, timeframe=timeframe,
            )
            return

        # Note: we do NOT require is_complete == "true". A 5m candle only
        # completes AFTER the market has already closed, so waiting for it
        # makes us enter too late. The active-window + 30s safety checks
        # below are the real timing guard. We still log the state for
        # visibility.
        if is_complete == "true":
            logger.debug(
                "Processing completed 5m candle",
                market_id=market_id, close_odds=close_odds,
            )
        else:
            logger.debug(
                "Processing in-progress 5m candle",
                market_id=market_id, close_odds=close_odds,
            )

        # 2. Active window + 30s safety check (logs the specific skip reason).
        if not is_market_in_active_window(market_id, timeframe):
            return

        # 3. Per-market cycle guard: at most one execution per market per 5m KST cycle.
        cycle_id = self._get_current_kst_cycle_id()
        cycle_key = f"{market_id}:{cycle_id}"
        if cycle_key in self.executed_cycles:
            logger.info(
                "Skip: duplicate cycle for this market",
                market_id=market_id, cycle_id=cycle_id,
                executed_cycles_size=len(self.executed_cycles),
            )
            return

        # 4. Wait a short delay for the feature computer to publish features
        await asyncio.sleep(INFERENCE_WARMUP_SECONDS)

        # 5. Query the ML Inference Service
        try:
            req_data = {
                "market_id": market_id,
                "timeframe": "5m",
                "outcome": "UP"
            }
            resp = requests.post(self.inference_url, json=req_data, timeout=5)
            if resp.status_code != 200:
                logger.error(
                    "Inference service returned error",
                    market_id=market_id, status=resp.status_code, body=resp.text,
                )
                return

            pred_res = resp.json()
            probability_up = float(pred_res.get("probability_up", 0.5))
            confidence = float(pred_res.get("confidence", 0.0))
            suggested_action = pred_res.get("suggested_action")

            logger.info(
                "ML prediction received",
                market_id=market_id, prob_up=probability_up,
                confidence=confidence, action=suggested_action, cycle_id=cycle_id,
            )

            # 6. Confidence threshold / edge check (Option E)
            edge = abs(probability_up - 0.5)
            min_edge = self.confidence_threshold - 0.5
            if edge < min_edge:
                logger.info(
                    "Skip: low edge",
                    market_id=market_id,
                    probability_up=probability_up,
                    edge=edge,
                    min_edge=min_edge,
                    cycle_id=cycle_id,
                )
                return

            # 7. Action must be a BUY (anything else, including NO_TRADE, is a skip)
            if suggested_action not in ("BUY_YES", "BUY_NO"):
                logger.info(
                    "Skip: NO_TRADE signal",
                    market_id=market_id, action=suggested_action, cycle_id=cycle_id,
                )
                return

            outcome = "UP" if suggested_action == "BUY_YES" else "DOWN"
            side = "BUY"

            # 8. Resolve token IDs from Gamma API
            yes_token, no_token = get_market_tokens(market_id)
            if not yes_token or not no_token:
                logger.error(
                    "Skip: token resolution failure",
                    market_id=market_id, cycle_id=cycle_id,
                )
                return

            target_token_id = yes_token if outcome == "UP" else no_token

            # 9. Re-check the cycle guard: the long inference/API flow may
            # have caused a cycle rollover, in which case we must NOT record
            # this trade against the new (still-unfilled) cycle.
            current_cycle_id = self._get_current_kst_cycle_id()
            current_cycle_key = f"{market_id}:{current_cycle_id}"
            if current_cycle_key in self.executed_cycles:
                logger.info(
                    "Skip: duplicate cycle (post-inference) for this market",
                    market_id=market_id, cycle_id=current_cycle_id,
                )
                return

            # 10. Execute trade (Dry-Run vs Live)
            if not self.has_credentials:
                logger.info(
                    "DRY-RUN execution triggered",
                    market_id=market_id, token=target_token_id,
                    outcome=outcome, side=side, cycle_id=current_cycle_id,
                )
                # Only now do we lock the market/cycle.
                self.executed_markets.add(market_id)
                self.executed_cycles.add(f"{market_id}:{current_cycle_id}")
                return

            # Fetch latest balance to compute sizing dynamically
            wallet_balance = self.get_balance()
            if wallet_balance < 5.00:  # Raised from 1.01 to 5.00 for safety (Option B)
                logger.error(
                    "Skip: insufficient wallet balance for live trading",
                    market_id=market_id, balance=wallet_balance,
                    cycle_id=current_cycle_id,
                )
                return

            # Position size (stake) in USDC/pUSD
            stake = wallet_balance * self.position_size_pct
            # Cap stake size (safety filter)
            if stake > 50.0:  # Safety cap at $50 per trade
                stake = 50.0
                
            # If stake is less than minimum order size ($1.01) but raising it would exceed 25% of balance, reject (Option B)
            if stake < 1.01:
                if wallet_balance * 0.25 >= 1.01:
                    stake = 1.01
                else:
                    logger.error(
                        "Skip: stake sizing would exceed 25% safety limit of wallet balance",
                        market_id=market_id, stake=stake, balance=wallet_balance,
                    )
                    return

            # Check current orderbook to prevent market order slippage
            book = self.get_orderbook(target_token_id)
            if not book:
                logger.error(
                    "Skip: orderbook fetch failure",
                    market_id=market_id, token=target_token_id,
                    cycle_id=current_cycle_id,
                )
                return

            # Get best current ask price
            asks = book.get("asks", [])
            if not asks:
                logger.error(
                    "Skip: empty asks in orderbook",
                    market_id=market_id, token=target_token_id,
                    cycle_id=current_cycle_id,
                )
                return

            best_ask_price = min(float(a.get("price")) for a in asks)

            # Limit price is best ask + a tiny slippage buffer (e.g. +0.005) to guarantee fill
            limit_price = min(best_ask_price + 0.005, 0.99)

            # Number of shares to buy
            shares = stake / limit_price

            # Submit order
            logger.info(
                "Submitting live order to Polymarket CLOB",
                market_id=market_id, token=target_token_id,
                price=limit_price, shares=shares, cycle_id=current_cycle_id,
            )

            order_res = self.place_order(
                token_id=target_token_id,
                price=limit_price,
                shares=shares,
                side=side
            )

            if order_res:
                order_id = order_res.get("orderID")
                logger.info(
                    "Live trade submitted",
                    order_id=order_id, market_id=market_id,
                    cycle_id=current_cycle_id,
                )
                
                # Check for fill confirmation (Option F)
                filled = await self.wait_for_fill(order_id, timeout=3.0)
                if not filled:
                    logger.warning("Order not filled within timeout, canceling and re-quoting", order_id=order_id)
                    from types import SimpleNamespace
                    try:
                        self.clob_client.cancel_order(SimpleNamespace(orderID=order_id))
                    except Exception as e:
                        logger.error("Failed to cancel order", order_id=order_id, error=str(e))
                        
                    # Fetch status again to make sure it was not filled right before cancel
                    try:
                        final_details = self.clob_client.get_order(order_id)
                        status = final_details.get("status", "").upper()
                    except Exception:
                        status = "UNKNOWN"
                        
                    if status != "FILLED":
                        # Fetch the latest orderbook and re-quote with higher slippage (+0.02)
                        book = self.get_orderbook(target_token_id)
                        if book and book.get("asks"):
                            new_best_ask = float(book["asks"][0].get("price"))
                            limit_price = min(new_best_ask + 0.02, 0.99)
                            shares = stake / limit_price
                            logger.info(
                                "Re-submitting live order with higher slippage",
                                market_id=market_id, token=target_token_id,
                                price=limit_price, shares=shares,
                            )
                            order_res2 = self.place_order(
                                token_id=target_token_id,
                                price=limit_price,
                                shares=shares,
                                side=side
                            )
                            if order_res2:
                                order_id2 = order_res2.get("orderID")
                                logger.info("Re-submitted live trade executed", order_id=order_id2)
                            else:
                                logger.error("Re-submission failed")
                        else:
                            logger.error("Failed to fetch orderbook for re-submission")

                # Only now do we lock the market/cycle.
                self.executed_markets.add(market_id)
                self.executed_cycles.add(f"{market_id}:{current_cycle_id}")
            else:
                logger.error(
                    "Skip: live order placement failed",
                    market_id=market_id, cycle_id=current_cycle_id,
                )

        except Exception as e:
            logger.error(
                "Failed to process prediction and execute trade",
                market_id=market_id, cycle_id=cycle_id, error=str(e),
            )
