import sys
import json
import joblib
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Set paths
workspace_dir = Path("C:/work/project/polymarket-trading")
sys.path.append(str(workspace_dir))

from backtesting.src.engine import BacktestEngine, BacktestConfig
from backtesting.src.simulator import SimulationConfig

# Input directories
dataset_file = workspace_dir / "data/temp_out_of_sample/5m/full/dataset_5m.parquet"
model_file = workspace_dir / "models_oos/btc_5m_v1.joblib"
metadata_file = workspace_dir / "models_oos/btc_5m_v1.json"
output_chart = workspace_dir / "docs/backtest_equity_curves.png"

# Load model and dataset
print("Loading data and model...")
df = pd.read_parquet(dataset_file)
model = joblib.load(model_file)
metadata = json.loads(metadata_path := metadata_file.read_text(encoding="utf-8"))
features = metadata.get("features", [])

# Calculate model probabilities
X = df[features].fillna(0.0)
probabilities = pd.Series(model.predict_proba(X)[:, 1])

# Define the 6 realistic configurations with $100 starting balance
configs = [
    {
        "id": 1,
        "name": "Low Fees (Polymarket Realistic)",
        "engine_config": BacktestConfig(initial_capital=100.0, position_size_fraction=0.005, max_position_per_market=0.01, confidence_threshold=0.6),
        "sim_config": SimulationConfig(spread_cost=0.002, slippage_base=0.0005, slippage_factor=0.05, trading_fee=0.0)
    },
    {
        "id": 2,
        "name": "Medium Fees (Conservative)",
        "engine_config": BacktestConfig(initial_capital=100.0, position_size_fraction=0.005, max_position_per_market=0.01, confidence_threshold=0.6),
        "sim_config": SimulationConfig(spread_cost=0.005, slippage_base=0.001, slippage_factor=0.1, trading_fee=0.005)
    },
    {
        "id": 3,
        "name": "High Fees (Pessimistic)",
        "engine_config": BacktestConfig(initial_capital=100.0, position_size_fraction=0.005, max_position_per_market=0.01, confidence_threshold=0.6),
        "sim_config": SimulationConfig(spread_cost=0.01, slippage_base=0.001, slippage_factor=0.1, trading_fee=0.02)
    },
    {
        "id": 4,
        "name": "Aggressive Position Sizing (2.0% size)",
        "engine_config": BacktestConfig(initial_capital=100.0, position_size_fraction=0.02, max_position_per_market=0.05, confidence_threshold=0.6),
        "sim_config": SimulationConfig(spread_cost=0.002, slippage_base=0.0005, slippage_factor=0.05, trading_fee=0.0)
    },
    {
        "id": 5,
        "name": "Broad Threshold (55% Confidence)",
        "engine_config": BacktestConfig(initial_capital=100.0, position_size_fraction=0.005, max_position_per_market=0.01, confidence_threshold=0.55),
        "sim_config": SimulationConfig(spread_cost=0.002, slippage_base=0.0005, slippage_factor=0.05, trading_fee=0.0)
    },
    {
        "id": 6,
        "name": "Strict Threshold (70% Confidence)",
        "engine_config": BacktestConfig(initial_capital=100.0, position_size_fraction=0.005, max_position_per_market=0.01, confidence_threshold=0.7),
        "sim_config": SimulationConfig(spread_cost=0.002, slippage_base=0.0005, slippage_factor=0.05, trading_fee=0.0)
    }
]

# Set up matplotlib style (sleek dark aesthetic)
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12, 7))

colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']

# Run backtests and plot
for idx, cfg in enumerate(configs):
    print(f"Running backtest for: {cfg['name']}")
    engine = BacktestEngine(config=cfg["engine_config"], simulation=cfg["sim_config"])
    report = engine.run(df, probabilities, "5m")
    
    equity_df = pd.DataFrame(report.get("equity_curve", []))
    if not equity_df.empty:
        equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])
        # Sort by timestamp to ensure correct line plotting
        equity_df = equity_df.sort_values('timestamp')
        
        ax.plot(equity_df['timestamp'], equity_df['capital'], label=cfg['name'], color=colors[idx], linewidth=2)

# Title and labels
ax.set_title("OOS Backtest Equity Curves ($100 Starting Balance)", fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel("Time (UTC)", fontsize=12, labelpad=10)
ax.set_ylabel("Total Balance ($)", fontsize=12, labelpad=10)

# Format axes
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
fig.autofmt_xdate()

# Grid and Legend
ax.grid(True, linestyle='--', alpha=0.3)
ax.legend(loc="upper left", fontsize=10, framealpha=0.8, edgecolor='gray')

# Style adjustments
plt.tight_layout()

# Save the plot
output_chart.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_chart, dpi=300, bbox_inches='tight')
print(f"Chart saved successfully at: {output_chart}")
