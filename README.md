# Polymarket AI Trading Experiment (BTC Prediction Markets)

[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Go Version](https://img.shields.io/badge/go-1.21+-blue.svg)](https://golang.org/)
[![Database](https://img.shields.io/badge/database-clickhouse-red.svg)](https://clickhouse.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An autonomous, machine-learning-driven trading system designed for Polymarket's binary prediction markets, specifically targeting Bitcoin (BTC) direction intervals. This repository contains the complete streaming data pipeline, feature computers, ML models, and trading simulator.

> [!WARNING]
> **CRITICAL DISCLAIMER: DO NOT TRADE WITH REAL CAPITAL IMMEDIATELY.**
> * **Run Live Paper Trading First:** You must run the system in live paper trading mode for at least 1–2 weeks to validate performance under dynamic orderbook pricing, network delays (1-3 seconds), and transaction execution limits. Backtest metrics are subject to stale pricing biases.
> * **Dataset Extension Recommendation:** It is highly recommended to expand the historical training dataset to **at least 30 days** of continuous data. This ensures the model learns features across diverse market regimes (trending, sideways, high-volatility) rather than overfitting to short-term data windows.
> * **Liquidity & Capital Risk:** Polymarket 5-minute contract books are extremely thin. Live trading involves extreme risk of complete capital loss due to slippage and size scaling limits. Refer to [Slippage & Scale Constraints](#slippage--scale-constraints) before executing any live orders.

---

## 🚀 Key Features

* **High-Frequency Data Collector:** Written in Go to stream live orderbooks, trades, and candles from Polymarket's CLOB API and Gamma API into Redis.
* **Vectorized Streaming Feature Computer:** Real-time computation of 27 technical, orderbook, and market microstructure features (e.g., Kyle's Lambda price impact, relative spread, orderbook imbalances).
* **ClickHouse Time-Series Warehouse:** Robust local storage for raw market ticks, EAV-formatted feature histories, and trade resolution records.
* **XGBoost ML Pipeline:** Adaptive walk-forward validation and training configurations built to classify YES/NO contract win probabilities.
* **Event-Driven Backtest Engine:** Accurate simulation of trades, payouts, commission fees, bid-ask spreads, and orderbook-depth-based slippage.

---

## 🛠️ Repository Architecture

```
                       Polymarket APIs (Gamma, CLOB)
                                     │
         ┌───────────────────────────┴───────────────────────────┐
         ▼                                                       ▼
   Collector (Go)                                       Trade Fetcher (Python)
         │                                                       │
  [Redis Streams]                                         [Redis Streams]
         │                                                       │
         ├───► ClickHouse Storage (Raw Orderbooks & Ticks) ◄─────┤
         ├───► Candle Engine (Python) ──► ClickHouse Candles      │
         └───► Feature Computer (Python) ────────────────────────┘
                     │
                     ├───► ClickHouse EAV Feature Store (ML Training)
                     └───► Redis Hash Cache (Real-time Live Inference)
```

---

## 📦 Project Directory Layout

```
.
├── backtesting/          # Event-driven trading simulator and backtest scripts
├── collector-go/         # Go-based real-time orderbook and trades collector
├── dataset-builder/      # Tooling to align features with market resolution labels
├── docs/                 # Detailed system documentation and backtest reports
│   ├── REPORT_BACKTEST.md       # Full walk-forward validation & simulator report
│   ├── README_OLD.md            # Archived technical configuration guide
│   ├── implementation_plan.md   # System architecture and deployment specifications
│   └── run_and_reset_fect_data.md # Operations manual for clickhouse data resets
├── feature-computer/     # Multi-timeframe streaming feature calculations
├── ml-training/          # ML model trainer and validator (XGBoost)
└── docker-compose.yml    # Database, Redis, and infrastructure orchestration
```

---

## ⚡ Quick Start

### 1. Prerequisites
Ensure you have the following installed on your machine:
* [Docker & Docker Compose](https://www.docker.com/)
* [Go 1.21+](https://go.dev/)
* [Python 3.12+](https://www.python.org/)

### 2. Infrastructure Setup
Clone the repository and start the background database and cache services:
```bash
# Clone the repository
git clone https://github.com/ardiannurcahya/polymarket-ai-trading-experiment.git
cd polymarket-ai-trading-experiment

# Setup environment variables
cp .env.example .env
# Edit .env to add your Polymarket credentials (optional for backtesting)

# Run ClickHouse, Redis, Grafana, and Prometheus containers
docker compose up -d
```

### 3. Build & Import Backtesting Data
To rebuild datasets or run historical backtests, import raw orderbook and trade dumps into ClickHouse:
```bash
# Execute the import utility script
.\scripts\import_clickhouse.bat
```

### 4. Train Model
Run the model training utility to train XGBoost on the local dataset:
```bash
cd ml-training
pip install -r requirements.txt
python main.py train-all --validate --auto-validate --output-dir ../models
```

### 5. Run Simulator Backtests
Run comprehensive experiments across multiple fee and capital constraints:
```bash
cd ../backtesting
pip install -r requirements.txt
python main.py backtest --timeframe 5m --initial-capital 100.0 --confidence-threshold 0.7
```

---

## 📈 Backtest Results Overview

Our walk-forward out-of-sample (OOS) testing on 5-minute Bitcoin markets reveals a strong baseline predictive edge:
* **Model OOS ROC AUC:** `0.7241`
* **Model OOS Accuracy:** `64.53%`
* **Financial Win Rate (70% Confidence Threshold):** `79.59%`

### Multi-Configuration PnL Profile
Starting from a realistic initial capital of \$100.00:

| ID | Configuration Name | Trades | Win Rate | Final Equity | Return | Max Drawdown | Sharpe | Profit Factor |
|:--:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | Low Fees (Polymarket Realistic) | 109 | 76.15% | \$360.69 | +260.69% | 1.01% | 5.01 | 13.64 |
| 2 | Medium Fees (Conservative) | 109 | 76.15% | \$244.73 | +144.73% | 1.02% | 5.50 | 9.32 |
| 3 | High Fees (Pessimistic) | 109 | 76.15% | \$239.83 | +139.83% | 1.04% | 5.42 | 9.11 |
| 4 | Aggressive Position Sizing (2.0% size) | 109 | 76.15% | \$521.69 | +421.69% | 4.04% | 6.28 | 5.27 |
| 5 | Broad Threshold (55% Confidence) | 113 | 75.22% | \$359.97 | +259.97% | 1.01% | 5.02 | 12.54 |
| 6 | Strict Threshold (70% Confidence) | 98 | 79.59% | \$360.20 | +260.20% | 1.00% | 5.05 | 17.29 |

> [!NOTE]
> For a full breakdown of the mathematical audit, simulator bug fixes, and feature importance rankings, refer to the **[docs/REPORT_BACKTEST.md](docs/REPORT_BACKTEST.md)**.

---

## ⚠️ Slippage & Scale Constraints

Due to the thin nature of short-term (5-minute) Polymarket contract books:
1. **Capacity Limit:** Increasing position size triggers severe negative price impact. A transaction of \$0.50 (ID 2) executes near mid-price, while a position of \$50.00 (ID 6) pushes prices up to the \$0.99 boundary, reducing returns from **+260%** to **+20%**.
2. **Execution Size Capping:** If deploying live, trade sizes **must be capped at \$10.00 to \$20.00 per trade** to avoid eating up the thin orderbook liquidity.
3. **Execution Delay:** Real-world transaction submission over blockchain APIs introduces 1-3 seconds of network delay. This execution latency must be accounted for before risking real capital.

---

## 📚 Detailed Documentation Index

For deeper investigations into specific modules, consult the archived resources:
* **[Comprehensive Model & Backtest Report](docs/REPORT_BACKTEST.md):** Analysis of the prediction metrics, feature rankings, and simulator audits.
* **[ML Model Performance & Validation Report](docs/REPORT_MODEL.md):** Detailed analysis of training vs. validation metrics, XGBoost parameters, and feature engineering.
* **[Temporal Robustness Validation Report](docs/REPORT_TEMPORAL_ROBUSTNESS.md):** Out-of-sample temporal cross-validation (Front, Middle, End splits) evaluating backtest robustness.
* **[Paper Trading Operational Guide](docs/REPORT_PAPER_TRADING.md):** Setup, configuration, and endpoint operational loop guide for real-time paper testing.
* **[System Implementation Plan](docs/implementation_plan.md):** Complete specifications of database schemas, Go collector details, and production API design.
* **[Operations & Reset Guide](docs/run_and_reset_fect_data.md):** Instructions for running data collectors, resetting database states, and synchronizing time-series indexes.
* **[Original Tech Stack Document](docs/README_OLD.md):** Details on Prometheus, Grafana, MLflow logging, and container setups.

---
*This repository is for educational and research purposes only. Use at your own risk.*
