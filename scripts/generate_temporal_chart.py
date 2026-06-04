import sys
import json
import xgboost as xgb
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Set paths
workspace_dir = Path("C:/work/project/polymarket-trading")
sys.path.append(str(workspace_dir))

from backtesting.src.engine import BacktestEngine, BacktestConfig
from backtesting.src.simulator import SimulationConfig

# Input files
dataset_file = workspace_dir / "data/datasets/5m/full/dataset_5m.parquet"
output_chart = workspace_dir / "docs/backtest_temporal_comparison.png"

# Load full dataset
print("Loading full dataset...")
df = pd.read_parquet(dataset_file)
df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed')

# Define features and label
features = [
    "odds_level", "odds_momentum_1", "odds_momentum_3", "odds_momentum_5",
    "odds_volatility_10", "odds_volatility_20", "odds_ema", "odds_ema_fast",
    "odds_ema_crossover", "odds_path_smoothness", "resolution_convergence",
    "effective_spread", "quoted_spread", "relative_spread", "order_flow_imbalance",
    "trade_intensity", "avg_trade_size", "trade_size_skew", "orderbook_imbalance",
    "quote_intensity", "price_impact_kyle", "btc_price", "btc_return_1m",
    "btc_return_5m", "btc_volatility_60m", "up_down_spread", "up_down_prob_sum"
]

# Set up splits
splits = [
    {
        "name": "Variation 1 (Front OOS: 28-May)",
        "train_start": "2026-05-23 00:00:00",
        "train_end": "2026-05-27 23:59:59",
        "test_start": "2026-05-28 00:00:00",
        "test_end": "2026-05-28 23:59:59"
    },
    {
        "name": "Variation 2 (Middle OOS: 31-May)",
        "train_start": "2026-05-26 00:00:00",
        "train_end": "2026-05-30 23:59:59",
        "test_start": "2026-05-31 00:00:00",
        "test_end": "2026-05-31 23:59:59"
    },
    {
        "name": "Variation 3 (End OOS: 03-Jun)",
        "train_start": "2026-05-29 00:00:00",
        "train_end": "2026-06-02 23:59:59",
        "test_start": "2026-06-03 00:00:00",
        "test_end": "2026-06-03 23:59:59"
    }
]

# Set up matplotlib style (sleek dark aesthetic)
plt.style.use('dark_background')
fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharey=False)

# Realistic Polymarket Config ($100 balance, 0.5% position, 70% threshold)
engine_config = BacktestConfig(initial_capital=100.0, position_size_fraction=0.005, max_position_per_market=0.01, confidence_threshold=0.7)
sim_config = SimulationConfig(spread_cost=0.002, slippage_base=0.0005, slippage_factor=0.05, trading_fee=0.0)

colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for idx, split in enumerate(splits):
    print(f"\nEvaluating: {split['name']}")
    
    # Slice dataset
    train_mask = (df['timestamp'] >= split['train_start']) & (df['timestamp'] <= split['train_end'])
    test_mask = (df['timestamp'] >= split['test_start']) & (df['timestamp'] <= split['test_end'])
    
    df_train = df.loc[train_mask].copy()
    df_test = df.loc[test_mask].copy()
    
    print(f"  Train samples: {len(df_train)}, Test samples: {len(df_test)}")
    if len(df_train) == 0 or len(df_test) == 0:
        print(f"  Skipping split due to empty data.")
        continue
        
    X_train, y_train = df_train[features].fillna(0.0), df_train['label'].astype(int)
    X_test, y_test = df_test[features].fillna(0.0), df_test['label'].astype(int)
    
    # Train XGBoost Model
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        random_state=42,
        n_estimators=150
    )
    model.fit(X_train, y_train)
    
    # Predict probabilities on test split
    probabilities = pd.Series(model.predict_proba(X_test)[:, 1])
    
    # Run Backtest
    engine = BacktestEngine(config=engine_config, simulation=sim_config)
    report = engine.run(df_test, probabilities, "5m")
    
    # Plot equity curve
    equity_df = pd.DataFrame(report.get("equity_curve", []))
    ax = axes[idx]
    if not equity_df.empty:
        equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'], format='mixed')
        equity_df = equity_df.sort_values('timestamp')
        
        ax.plot(equity_df['timestamp'], equity_df['capital'], color=colors[idx], linewidth=2.5, label=f"Return: {report['return_pct']:+.2f}%")
        
        # Calculate win rate and trade count
        trades_count = report['winning_trades'] + report['losing_trades']
        win_rate_pct = report['win_rate'] * 100 if trades_count > 0 else 0
        title_str = f"{split['name']} | Trades: {trades_count} | Win Rate: {win_rate_pct:.2f}% | Final: ${report['final_equity']:.2f}"
        
        ax.set_title(title_str, fontsize=12, fontweight='bold', pad=8)
    else:
        ax.set_title(f"{split['name']} | No trades executed", fontsize=12, fontweight='bold', pad=8)
        
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    ax.set_ylabel("Balance ($)")

# Overall formatting
fig.suptitle("Temporal Robustness Check: OOS Backtests on 3 Different Folds ($100 Base)", fontsize=16, fontweight='bold', y=0.98)
plt.xlabel("Time (UTC)", fontsize=12)
plt.tight_layout()

# Save output chart
output_chart.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_chart, dpi=300, bbox_inches='tight')
print(f"\nTemporal comparison chart saved successfully at: {output_chart}")
