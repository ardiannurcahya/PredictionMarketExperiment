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

logger = structlog.get_logger()

# Gamma API URL for dynamically resolving token IDs
GAMMA_API_URL = os.getenv("GAMMA_API_URL", "https://gamma-api.polymarket.com")


def get_market_tokens(market_id: str) -> tuple[Optional[str], Optional[str]]:
    """
    Fetch the YES and NO CLOB token IDs for a market from the Polymarket Gamma API.
    
    Returns:
        tuple: (yes_token_id, no_token_id)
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
            else:
                logger.error("Gamma API returned less than 2 token IDs", market_id=market_id, tokens=token_ids)
        else:
            logger.error("Failed to resolve market tokens from Gamma API", status=resp.status_code, body=resp.text)
    except Exception as e:
        logger.error("Exception resolving market tokens from Gamma API", error=str(e))
    return None, None


def is_market_in_active_window(market_id: str) -> bool:
    """
    Check if the current time falls within the market's actual active trading interval.
    The interval is parsed directly from the market slug: btc-updown-{tf}-{epoch}.
    """
    import re
    from datetime import datetime, timezone
    
    url = f"{GAMMA_API_URL}/markets/{market_id}"
    try:
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            slug = data.get("slug", "")
            
            # Parse slug
            match = re.search(r"btc-updown-(5m|15m)-(\d+)", slug)
            if match:
                tf = match.group(1)
                epoch = int(match.group(2))
                
                start_ts = epoch
                duration = 300 if tf == "5m" else 900
                end_ts = epoch + duration
                
                now_ts = datetime.now(timezone.utc).timestamp()
                
                # Allow trading starting 5 seconds before the interval starts (clock drift) up to the interval end
                return (start_ts - 5) <= now_ts <= end_ts
    except Exception as e:
        logger.error("Exception checking active window from Gamma API", error=str(e))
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
        self.executed_markets = set()  # Track markets we have already processed to prevent duplicate executions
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
        if not self.clob_client:
            return None
        try:
            return self.clob_client.get_order_book(token_id=token_id)
        except Exception as e:
            logger.error("Failed to fetch orderbook from CLOB", error=str(e))
            return None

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
        
        while True:
            try:
                r = redis.from_url(self.redis_url, decode_responses=True)
                r.ping()
                
                stream_name = "market:candles"
                if not r.exists(stream_name):
                    r.xadd(stream_name, {"dummy": "init"}, maxlen=1)
                    
                last_id = "$"
                logger.info("Connected to Redis. Waiting for real-time candles stream...")
                last_heartbeat = time.time()
                
                while True:
                    # Non-blocking poll on stream
                    response = r.xread({stream_name: last_id}, count=10, block=2000)
                    
                    if time.time() - last_heartbeat > 30:
                        logger.info("Heartbeat: Live execution loop is active. Waiting for 5m candle events...")
                        last_heartbeat = time.time()
                        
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

    async def process_candle_event(self, payload: dict):
        """Process a candle stream event, query the ML model, and trigger execution."""
        market_id = payload.get("market_id")
        timeframe = payload.get("timeframe")
        is_complete = payload.get("is_complete")
        close_odds = float(payload.get("close_odds", 0.5))
        
        if not market_id or timeframe != "5m" or is_complete != "true":
            return
            
        # Check if the market is currently in its active trading window
        if not is_market_in_active_window(market_id):
            logger.info("Market is not in its active trading window yet, skipping execution", market_id=market_id)
            return
            
        # Prevent double-buying/duplicate execution for the same market
        if market_id in self.executed_markets:
            return
        self.executed_markets.add(market_id)
            
        logger.info("Processing completed 5m candle", market_id=market_id, close_odds=close_odds)
        
        # Wait a short delay for the feature computer to compile technical indicators
        await asyncio.sleep(1.5)
        
        # 1. Query the ML Inference Service
        try:
            req_data = {
                "market_id": market_id,
                "timeframe": "5m",
                "outcome": "UP"
            }
            resp = requests.post(self.inference_url, json=req_data, timeout=5)
            if resp.status_code != 200:
                logger.error("Inference service returned error", status=resp.status_code, body=resp.text)
                return
                
            pred_res = resp.json()
            probability_up = float(pred_res.get("probability_up", 0.5))
            confidence = float(pred_res.get("confidence", 0.0))
            suggested_action = pred_res.get("suggested_action")
            
            logger.info("ML Prediction signal received", market_id=market_id, prob_up=probability_up, confidence=confidence, action=suggested_action)
            
            # 2. Check model confidence threshold
            if confidence < self.confidence_threshold:
                logger.info("Model confidence below threshold, skipping execution", confidence=confidence, threshold=self.confidence_threshold)
                return
                
            # 3. Determine trade side
            # UP means BUY YES contract (outcome = UP)
            # DOWN means BUY NO contract (outcome = DOWN, which is equivalent to BUY NO in binary market)
            if probability_up >= self.confidence_threshold:
                outcome = "UP"
                side = "BUY"
            elif probability_up <= (1.0 - self.confidence_threshold):
                outcome = "DOWN"
                side = "BUY"
            else:
                logger.info("Signal neutral, no execution")
                return
                
            # 4. Resolve token IDs from Gamma API
            yes_token, no_token = get_market_tokens(market_id)
            if not yes_token or not no_token:
                logger.error("Failed to resolve token IDs, skipping trade", market_id=market_id)
                return
                
            target_token_id = yes_token if outcome == "UP" else no_token
            
            # 5. Execute Trade (Dry-Run vs Live)
            if not self.has_credentials:
                logger.info("DRY-RUN execution trigger", market_id=market_id, token=target_token_id, outcome=outcome, side=side)
                return
                
            # Fetch latest balance to compute sizing dynamically
            wallet_balance = self.get_balance()
            if wallet_balance < 1.01:  # Less than $1.01 USDC/pUSD
                logger.error("Insufficient wallet balance for live trading", balance=wallet_balance)
                return
                
            # Position size (stake) in USDC/pUSD
            stake = wallet_balance * self.position_size_pct
            # Cap stake size (safety filter)
            if stake > 50.0:  # Safety cap at $50 per trade
                stake = 50.0
            if stake < 1.01:  # Minimum Polymarket order size is $1.00 (using 1.01 to avoid rounding issues)
                stake = 1.01
                
            # Check current orderbook to prevent market order slippage
            book = self.get_orderbook(target_token_id)
            if not book:
                logger.error("Failed to fetch token orderbook, skipping trade to avoid slippage", token=target_token_id)
                return
                
            # Get best current ask price
            asks = book.get("asks", [])
            if not asks:
                logger.error("No active asks in orderbook, skipping trade", token=target_token_id)
                return
                
            best_ask_price = float(asks[0].get("price"))
            
            # Limit price is best ask + a tiny slippage buffer (e.g. +0.005) to guarantee fill
            limit_price = min(best_ask_price + 0.005, 0.99)
            
            # Number of shares to buy
            shares = stake / limit_price
            
            # Submit order
            logger.info("Submitting live order to Polymarket CLOB", token=target_token_id, price=limit_price, shares=shares)
            
            order_res = self.place_order(
                token_id=target_token_id,
                price=limit_price,
                shares=shares,
                side=side
            )
            
            if order_res:
                order_id = order_res.get("orderID")
                logger.info("Live trade executed successfully", order_id=order_id)
            else:
                logger.error("Failed to place live order", market_id=market_id)
                
        except Exception as e:
            logger.error("Failed to process prediction and execute trade", error=str(e))
