# PAPER TRADING OPERATIONAL GUIDE

**Report Date:** 2026-06-04
**Project:** Polymarket AI Trading Experiment (BTC Prediction Markets)
**Status:** Ready for Deployment (Simulated Mode)
**Target File:** `docs/REPORT_PAPER_TRADING.md`

This guide explains how to start, configure, and operate the **Paper Trading** environment to validate the `btc_5m_v1` prediction model in real-time under live market conditions without risking actual capital.

---

## 1. Why Paper Trading is Required

Backtests run on historical datasets are prone to pricing biases due to flat contract pricing (where `odds_level` defaults to \$0.50 in historical dumps). Paper trading runs in **real-time** and provides:
* **Dynamic Pricing Validation:** Evaluates predictions against actual, fluctuating contract prices on Polymarket's live orderbook.
* **Execution Latency Measurement:** Tracks Polygon blockchain transaction delays (typically 1–3 seconds) and API timeout failures.
* **Liquidity and Slippage Tracking:** Verifies if the order size cap prevents severe price impact.

---

## 2. Module Overview

The paper trading environment is designed as a standalone FastAPI microservice located in the `paper-trading/` folder.

```
       [ Live Market Scanner / Inference Service ]
                            │
              (Sends predictions to /signal)
                            │
                            ▼
              [ Paper Trading API (FastAPI) ]
              ├── engine.py    <-- Evaluates thresholds & holds virtual balance
              ├── tracker.py   <-- Persists open/closed positions
              └── dashboard.py <-- Exposes REST endpoints
```

### Supported API Endpoints:
* `GET /` - Serves the real-time visual web dashboard.
* `GET /health` - Service heartbeat check.
* `GET /api/metrics` - Performance metrics (total trades, win rate, return %, equity history) for all 6 configurations.
* `GET /api/positions` - Current list of active open positions for all configurations.
* `GET /api/history` - History of all resolved trades for all configurations.
* `POST /api/signal` - Distributes trading model signals to all 6 engines to evaluate opening positions.
* `POST /api/close` - Resolves and closes positions across all 6 engines when market outcomes resolve.

---

## 3. How to Set Up and Run Paper Trading

### Step 1: Install Python Requirements
Navigate to the `paper-trading` folder and install the necessary dependencies (ensure `uvicorn`, `fastapi`, `pydantic`, and `structlog` are installed):
```bash
cd paper-trading
pip install -r requirements.txt
```

### Step 2: Run the FastAPI Server
Start the Uvicorn web server to run the multi-configuration paper trading service:
```bash
uvicorn src.dashboard:app --host 127.0.0.1 --port 8000 --reload
```
* **Real-time Visual Dashboard:** Open your browser and navigate to `http://127.0.0.1:8000` to view the live charts, open positions, and returns for all 6 configurations.
* **Interactive API docs (Swagger UI):** Available at `http://127.0.0.1:8000/docs`

### Step 3: Running with Docker (Alternative)
If you prefer running the entire system or the paper trading module via Docker, a service has been configured in the main `docker-compose.yml` file.

1. **Build the container:**
   ```bash
   docker compose build paper-trading
   ```

2. **Start the paper-trading service:**
   ```bash
   docker compose up -d paper-trading
   ```

3. **Check the logs to verify startup:**
   ```bash
   docker compose logs -f paper-trading
   ```

4. **Verify via Browser / Endpoint:**
   Access the dashboard at `http://localhost:8000` or run a health check:
   ```bash
   curl http://localhost:8000/health
   ```


---

## 4. Operational Flow & Live Integration

To simulate paper trading, feed live market predictions into the paper trading service. Below is an operational loop template that you can run in your scheduler:

```python
import requests

# 1. Fetch live features and compute model prediction
# Let's say model output is: probability_up = 0.76, confidence = 0.82
# Current contract price in the live Polymarket orderbook = 0.53

# 2. Send signal payload to the Paper Trading Service
signal_payload = {
    "market_id": "btc_5m_2026_06_04_1000",
    "probability_up": 0.76,
    "confidence": 0.82,
    "current_price": 0.53,
    "orderbook": {
        "best_ask": 0.53,
        "best_bid": 0.52,
        "ask_size": 1000.0,
        "bid_size": 1000.0
    }
}

response = requests.post("http://127.0.0.1:8000/api/signal", json=signal_payload)
print(response.json())
# Returns: {"status": "processed", "market_id": "btc_5m_...", "trades_executed": [...]}
```

### Settling Positions:
Once the 5-minute candle resolves and the true outcome is determined (e.g., Bitcoin closed UP, meaning the `UP` outcome resolved to `YES`), close the positions across all configurations by providing the `market_id` and true `resolved_outcome`:

```python
# 3. Settle positions after 5-minute market resolution
close_payload = {
    "market_id": "btc_5m_2026_06_04_1000",
    "resolved_outcome": "UP",
    "exit_price": 1.0  # Contracts settle at 1.0 for YES, 0.0 for NO
}

response = requests.post("http://127.0.0.1:8000/api/close", json=close_payload)
print(response.json())
# Returns closed position metrics and calculated PnL for each config
```

---

## 5. Monitoring & Evaluation Guidelines

* **Real-Time Monitoring:** Open `http://127.0.0.1:8000` in any web browser to view the real-time comparative charts.
* **API Metrics Check:** Poll `GET http://127.0.0.1:8000/api/metrics` to check returns and win rates programmatically.
* **Duration:** Run the paper trading server continuously for **14 days**.
* **Success Criteria:** A successful paper test is defined by a **positive net profit (PnL > \$0.00)** on the realistic fees configurations.
