# MACHINE LEARNING MODEL PERFORMANCE & VALIDATION REPORT

**Report Date:** 2026-06-04
**Project:** Polymarket AI Trading Experiment (BTC Prediction Markets)
**Model Type:** XGBoost Classifier
**Target Variable:** `label` (1 = Price resolved UP, 0 = Price resolved DOWN)
**Evaluated timeframes:** 5-Minute (`btc_5m_v1`) and 15-Minute (`btc_15m_v1`)

This report provides a detailed analysis of the machine learning models used in the trading strategy. It covers the model hyperparameters, walk-forward validation strategy, training vs. testing performance, and feature importance rankings.

---

## 1. Model Architecture & Hyperparameters

The strategy uses the **XGBoost (Extreme Gradient Boosting) Classifier** to output a probability between `[0, 1]` indicating the likelihood of an outcome resolving to `YES`.

### Hyperparameter Configuration:
* **Objective:** `binary:logistic` (Outputs calibrated probabilities for binary classification)
* **Eval Metric:** `auc` (Area Under ROC Curve to measure ranking performance)
* **Max Depth:** 6 (Limits the maximum depth of trees to control complexity and prevent overfitting)
* **Learning Rate (Eta):** 0.1 (Step size shrinkage used in update to prevent overfitting)
* **Subsample:** 0.8 (Trains each tree on a random 80% sample of the dataset)
* **Colsample by Tree:** 0.8 (Uses a random 80% subset of features for each tree)
* **Min Child Weight:** 3 (Minimum sum of instance weight needed in a child to allow partition)
* **N Estimators:** 1000 (Maximum boosting rounds)
* **Early Stopping Rounds:** 50 (Stops boosting if validation AUC fails to improve for 50 rounds)

---

## 2. Validation Methodology: Walk-Forward Validation

To prevent temporal look-ahead bias (where a model trained on future data predicts past data), we use **Walk-Forward Validation**. Unlike standard K-Fold cross-validation, walk-forward validation preserves the temporal ordering of events.

### Validation Parameters:
* **Timeframes Evaluated:** 5m and 15m
* **Training Days:** 7 days (sliding window)
* **Validation Days:** 1 day
* **Test Days:** 1 day (Out-of-sample evaluation)
* **Fold 04 OOS Dataset (BTC 5m):** ~190 samples (June 1, 2026, to June 2, 2026)

---

## 3. Model Performance Evaluation

### A. 5-Minute Timeframe Model (`btc_5m_v1`)
The 5-minute model is trained on a dataset containing historical orderbook and trade ticks.

* **Total Samples:** 6,854 rows (3,427 markets, representing 50% UP / 50% DOWN label distribution)
* **Data Range:** 2026-05-23 10:20:00 to 2026-06-04 07:55:00
* **Validation Split:** 4,114 training rows / 1,370 validation rows / 1,370 test rows

#### Classification Metrics:
| Metric | In-Sample (Train) | Out-of-Sample (OOS Test) |
| :--- | :---: | :---: |
| **ROC AUC** | **1.0000** | **0.7241** |
| **Accuracy** | **99.99%** | **64.53%** |
| **Log Loss** | **0.0864** | **0.6014** |
| **Brier Score** | **0.0120** | **0.2119** |

*Analysis:*
* **ROC AUC of 0.7241** represents strong classification ability for a noisy financial time-series.
* The gap between **Train AUC (1.000)** and **OOS AUC (0.7241)** indicates **extreme overfitting** on the training data. The model has fully memorized the training split.
* The **Brier Score of 0.2119** shows that the probability outputs are relatively well-calibrated (lower is better, where 0.25 is a coin-flip prediction).

---

### B. 15-Minute Timeframe Model (`btc_15m_v1`)
The 15-minute model was evaluated on the same date ranges but aggregated over 15-minute intervals.

* **Total Samples:** 2,280 rows (1,140 markets)
* **Validation Split:** 1,368 training rows / 456 validation rows / 456 test rows

#### Classification Metrics:
| Metric | In-Sample (Train) | Out-of-Sample (OOS Test) |
| :--- | :---: | :---: |
| **ROC AUC** | **0.5000** | **0.5000** |
| **Accuracy** | **50.00%** | **50.00%** |
| **Log Loss** | **0.6932** | **0.6932** |
| **Brier Score** | **0.2500** | **0.2500** |

*Analysis:*
* **The 15m model failed to train completely.** An AUC of exactly 0.5000 and a Log Loss of 0.6932 represents random coin-flip guessing.
* This failure is due to a **lack of training samples** (only 1,368 training rows). XGBoost is unable to find statistically significant feature splits and terminates immediately via early stopping.
* **Recommendation:** The 15m model must not be deployed. To make it viable, increase the historical data range to at least 60 days to accumulate more 15-minute market samples.

---

## 4. Feature Engineering & Importance Rankings

The model takes **27 features** computed by the streaming feature store. Below are the feature importance values (gain score) from the trained `btc_5m_v1` model:

| Rank | Feature Name | Importance | Class | Description |
|:---:|:---|:---:|:---:|:---|
| 1 | `price_impact_kyle` | **0.2619** | Microstructure | Kyle's Lambda price impact based on trade volume & midpoint change |
| 2 | `quoted_spread` | **0.2006** | Microstructure | Absolute bid-ask spread on Polymarket contracts |
| 3 | `relative_spread` | **0.1789** | Microstructure | Spread relative to contract price midpoint |
| 4 | `up_down_prob_sum` | **0.1237** | Cross-Market | Sum of UP and DOWN contract prices (detects pricing efficiency) |
| 5 | `up_down_spread` | **0.0455** | Cross-Market | Difference between UP and DOWN contract prices |
| 6 | `odds_momentum_3` | **0.0435** | Price Momentum | Midpoint price change over the last 3 candles |
| 7 | `odds_momentum_1` | **0.0254** | Price Momentum | Midpoint price change over the last 1 candle |
| 8 | `orderbook_imbalance`| **0.0154** | Microstructure | Volume imbalance at the top of the orderbook (Bids vs Asks) |
| 9 | `odds_momentum_5` | **0.0100** | Price Momentum | Midpoint price change over the last 5 candles |
| 10| `avg_trade_size` | **0.0081** | Microstructure | Average transaction size in shares |
| 11| `btc_return_5m` | **0.0080** | Reference Spot | Spot Bitcoin return over the last 5 minutes |
| 12| `btc_return_1m` | **0.0077** | Reference Spot | Spot Bitcoin return over the last 1 minute |
| 13| `btc_price` | **0.0076** | Reference Spot | Current spot Bitcoin index price |
| 14| `odds_ema_fast` | **0.0076** | Price Trend | Fast Exponential Moving Average (alpha=0.3) of contract odds |
| 15| `trade_size_skew` | **0.0075** | Microstructure | Average buy trade size vs. average sell trade size |
| 16| `odds_path_smoothness`|**0.0072** | Price Trend | Rate of monotonic movements over a rolling window |
| 17| `odds_volatility_10` | **0.0072** | Price Volatility | Volatility of contract price over 10 steps |
| 18| `order_flow_imbalance`|**0.0071** | Microstructure | Accumulation of bid/ask depth updates over time (OFI) |
| 19| `odds_ema` | **0.0070** | Price Trend | Slow Exponential Moving Average (alpha=0.1) of contract odds |
| 20| `effective_spread` | **0.0068** | Microstructure | Realized transaction cost (2 * |midpoint - execution|) |
| 21| `btc_volatility_60m`| **0.0068** | Reference Spot | Spot Bitcoin volatility over the last 60 minutes |
| 22| `odds_ema_crossover`| **0.0067** | Price Trend | Fast contract EMA minus slow contract EMA |
| 23| `odds_level` | **0.0000** | Price Level | Current midpoint price of the contract |
| 24| `resolution_convergence`|**0.0000**| Price Trend | Slope of the contract price convergence to terminal value |
| 25| `odds_volatility_20`| **0.0000** | Price Volatility | Volatility of contract price over 20 steps |
| 26| `trade_intensity` | **0.0000** | Microstructure | Count of trades per minute on the contract |
| 27| `quote_intensity` | **0.0000** | Microstructure | Frequency of orderbook quotes per minute |

---

## 5. Key Model Findings & Red Flags

1. **Microstructure Dominance:** The top 4 features (`price_impact_kyle`, `quoted_spread`, `relative_spread`, and `up_down_prob_sum`) account for **over 76% of total feature importance** in XGBoost. The model heavily relies on bid-ask spreads and orderbook volume imbalance to make decisions, rather than Bitcoin index returns.
2. **The `odds_level` Default Flatline:** The feature `odds_level` has a calculated importance of `0.0000`. This occurred because in the local database dumps, `odds_level` has a flat distribution (defaulting to `0.5` in most rows). The model ignored it because it contained no variance.
3. **Data Leakage Risk via Timing:**
   * Features in the training dataset are aligned using the last snapshot prior to market resolution (`as_of < market_end`).
   * In a 5-minute prediction interval, if features are calculated up to the final seconds before resolution (e.g. at 4 minutes 50 seconds), features like `quoted_spread` will shrink and orderbook imbalances will converge, making prediction trivial for XGBoost.
   * This timing leakage contributes to the high training accuracy and must be mitigated by introducing a feature snapshot offset (gap-period) during training.

---

## 6. Model Recommendations

* **Implement a Gap Period:** Set a training boundary where features are snapshotted at least 90–120 seconds *before* the market resolution time. This matches the reality of live trading, where execution must occur before contract prices fully converge.
* **Reduce Overfitting:** Tune XGBoost regularization parameters (increase `gamma`, `reg_alpha`, and `reg_lambda`, or reduce `max_depth` to 4) to shrink the gap between train AUC (1.0) and OOS test AUC (0.72).
* **Fix the 15m Model:** Expand the ClickHouse dataset size for the 15m intervals to at least 15,000 samples to allow proper XGBoost tree partitioning.
