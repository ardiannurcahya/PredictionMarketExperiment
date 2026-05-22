#!/usr/bin/env python3
"""Backtesting CLI for Polymarket baseline models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.engine import BacktestConfig, BacktestEngine
from src.simulator import SimulationConfig


def _dataset_file(dataset_dir: Path, timeframe: str) -> Path:
    return dataset_dir / timeframe / "full" / f"dataset_{timeframe}.parquet"


def _model_file(models_dir: Path, timeframe: str) -> Path:
    return models_dir / f"btc_{timeframe}_v1.joblib"


def _metadata_file(models_dir: Path, timeframe: str) -> Path:
    return models_dir / f"btc_{timeframe}_v1.json"


def _load_dataset(dataset_dir: Path, timeframe: str) -> pd.DataFrame:
    path = _dataset_file(dataset_dir, timeframe)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_parquet(path)


def _load_model_and_features(models_dir: Path, timeframe: str):
    model_path = _model_file(models_dir, timeframe)
    metadata_path = _metadata_file(models_dir, timeframe)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features = metadata.get("features", [])
    return model, features, metadata


def cmd_status(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir)
    models_dir = Path(args.models_dir)
    for timeframe in args.timeframes:
        print(f"[{timeframe}]")
        dataset_path = _dataset_file(dataset_dir, timeframe)
        model_path = _model_file(models_dir, timeframe)
        print(f"  dataset: {'present' if dataset_path.exists() else 'missing'}")
        print(f"  model:   {'present' if model_path.exists() else 'missing'}")
        if dataset_path.exists():
            df = pd.read_parquet(dataset_path)
            print(f"  rows:    {len(df)}")
            print(f"  markets: {df['market_id'].nunique()}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    timeframe = args.timeframe
    dataset_dir = Path(args.dataset_dir)
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)

    df = _load_dataset(dataset_dir, timeframe)
    model, features, metadata = _load_model_and_features(models_dir, timeframe)
    X = df[features].fillna(0.0)
    probabilities = pd.Series(model.predict_proba(X)[:, 1])

    engine = BacktestEngine(
        config=BacktestConfig(
            initial_capital=args.initial_capital,
            position_size_fraction=args.position_size,
            max_position_per_market=args.max_position_per_market,
            max_total_exposure=args.max_total_exposure,
            confidence_threshold=args.confidence_threshold,
            min_confidence=args.min_confidence,
        ),
        simulation=SimulationConfig(
            spread_cost=args.spread_cost,
            slippage_base=args.slippage_base,
            slippage_factor=args.slippage_factor,
            trading_fee=args.trading_fee,
        ),
    )
    report = engine.run(df, probabilities, timeframe)
    paths = engine.save_report(report, output_dir, f"backtest_{timeframe}")

    summary = {
        "timeframe": timeframe,
        "rows": len(df),
        "markets": int(df["market_id"].nunique()),
        "metrics": {k: v for k, v in report.items() if k not in {"trades", "equity_curve"}},
        "artifacts": {k: str(v) for k, v in paths.items()},
        "model_metrics": metadata.get("metrics", {}),
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def cmd_backtest_all(args: argparse.Namespace) -> int:
    exit_code = 0
    for timeframe in args.timeframes:
        bt_args = argparse.Namespace(**vars(args))
        bt_args.timeframe = timeframe
        try:
            rc = cmd_backtest(bt_args)
        except Exception as exc:
            print(f"[{timeframe}] failed: {exc}")
            rc = 1
        if rc != 0:
            exit_code = rc
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Polymarket backtesting CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show dataset/model readiness")
    p_status.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_status.add_argument("--models-dir", default="../models")
    p_status.add_argument("--timeframes", nargs="+", default=["5m", "15m"], choices=["5m", "15m"])

    p_backtest = sub.add_parser("backtest", help="Run one timeframe backtest")
    p_backtest.add_argument("--timeframe", required=True, choices=["5m", "15m"])
    p_backtest.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_backtest.add_argument("--models-dir", default="../models")
    p_backtest.add_argument("--output-dir", default="../backtesting-output")
    p_backtest.add_argument("--initial-capital", type=float, default=10000.0)
    p_backtest.add_argument("--position-size", type=float, default=0.02)
    p_backtest.add_argument("--max-position-per-market", type=float, default=0.05)
    p_backtest.add_argument("--max-total-exposure", type=float, default=0.20)
    p_backtest.add_argument("--confidence-threshold", type=float, default=0.6)
    p_backtest.add_argument("--min-confidence", type=float, default=0.1)
    p_backtest.add_argument("--spread-cost", type=float, default=0.01)
    p_backtest.add_argument("--slippage-base", type=float, default=0.001)
    p_backtest.add_argument("--slippage-factor", type=float, default=0.1)
    p_backtest.add_argument("--trading-fee", type=float, default=0.02)

    p_all = sub.add_parser("backtest-all", help="Run all configured timeframe backtests")
    p_all.add_argument("--timeframes", nargs="+", default=["5m", "15m"], choices=["5m", "15m"])
    p_all.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_all.add_argument("--models-dir", default="../models")
    p_all.add_argument("--output-dir", default="../backtesting-output")
    p_all.add_argument("--initial-capital", type=float, default=10000.0)
    p_all.add_argument("--position-size", type=float, default=0.02)
    p_all.add_argument("--max-position-per-market", type=float, default=0.05)
    p_all.add_argument("--max-total-exposure", type=float, default=0.20)
    p_all.add_argument("--confidence-threshold", type=float, default=0.6)
    p_all.add_argument("--min-confidence", type=float, default=0.1)
    p_all.add_argument("--spread-cost", type=float, default=0.01)
    p_all.add_argument("--slippage-base", type=float, default=0.001)
    p_all.add_argument("--slippage-factor", type=float, default=0.1)
    p_all.add_argument("--trading-fee", type=float, default=0.02)
    p_all.add_argument("--timeframe", default=None)

    args = parser.parse_args()
    if args.command == "status":
        return cmd_status(args)
    if args.command == "backtest":
        return cmd_backtest(args)
    if args.command == "backtest-all":
        return cmd_backtest_all(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
