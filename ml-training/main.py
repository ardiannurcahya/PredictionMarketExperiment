#!/usr/bin/env python3
"""ML training CLI for exported Polymarket datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import structlog

from src.trainer import XGBoostTrainer
from src.validator import WalkForwardValidator

logger = structlog.get_logger()

DEFAULT_FEATURES = [
    "odds_level", "odds_momentum_1", "odds_momentum_3", "odds_momentum_5",
    "odds_volatility_10", "odds_volatility_20", "odds_ema", "odds_ema_fast",
    "odds_ema_crossover", "odds_path_smoothness", "resolution_convergence",
    "effective_spread", "quoted_spread", "relative_spread", "order_flow_imbalance",
    "trade_intensity", "avg_trade_size", "trade_size_skew", "orderbook_imbalance",
    "quote_intensity", "price_impact_kyle", "btc_price", "btc_return_1m",
    "btc_return_5m", "btc_volatility_60m", "up_down_spread", "up_down_prob_sum",
]


def _default_input_file(dataset_dir: Path, timeframe: str) -> Path:
    return dataset_dir / timeframe / "training" / f"training_{timeframe}.parquet"


def _load_training_frame(input_file: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not input_file.exists():
        raise FileNotFoundError(f"Training dataset not found: {input_file}")

    df = pd.read_parquet(input_file)
    expected = DEFAULT_FEATURES + ["label"]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Training dataset missing required columns: {missing}")

    X = df[DEFAULT_FEATURES].copy()
    y = df["label"].astype(int).copy()
    return X, y


def _save_metadata(
    output_dir: Path,
    timeframe: str,
    rows: int,
    metrics: dict,
    input_file: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / f"btc_{timeframe}_v1.json"
    payload = {
        "timeframe": timeframe,
        "rows": rows,
        "feature_count": len(DEFAULT_FEATURES),
        "features": DEFAULT_FEATURES,
        "metrics": metrics,
        "input_file": str(input_file),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return metadata_path


def cmd_train(args: argparse.Namespace) -> int:
    timeframe = args.timeframe
    input_file = (
        Path(args.input_file)
        if args.input_file
        else _default_input_file(Path(args.dataset_dir), timeframe)
    )
    output_dir = Path(args.output_dir)

    X, y = _load_training_frame(input_file)
    if len(X) < args.min_rows:
        print(f"[{timeframe}] skipped: only {len(X)} rows available; need at least {args.min_rows}.")
        return 1

    logger.info("training.start", timeframe=timeframe, rows=len(X), input_file=str(input_file))

    metrics: dict[str, float] = {}
    if args.validate:
        validator = WalkForwardValidator(
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            step_size=args.step_size,
        )
        metrics.update(validator.validate(X, y))

    trainer = XGBoostTrainer()
    train_metrics = trainer.train(X, y)
    metrics.update(train_metrics)

    model_path = output_dir / f"btc_{timeframe}_v1.joblib"
    trainer.save_model(str(model_path))
    metadata_path = _save_metadata(output_dir, timeframe, len(X), metrics, input_file)

    print(f"[{timeframe}] trained {len(X)} rows -> {model_path}")
    print(f"[{timeframe}] metadata -> {metadata_path}")
    if metrics:
        print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Polymarket ML training CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="Train one timeframe model")
    p_train.add_argument("--timeframe", choices=["5m", "15m"], required=True)
    p_train.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_train.add_argument("--input-file", default=None)
    p_train.add_argument("--output-dir", default="../models")
    p_train.add_argument("--min-rows", type=int, default=100)
    p_train.add_argument("--validate", action="store_true")
    p_train.add_argument("--train-size", type=int, default=500)
    p_train.add_argument("--val-size", type=int, default=100)
    p_train.add_argument("--test-size", type=int, default=100)
    p_train.add_argument("--step-size", type=int, default=100)

    args = parser.parse_args()
    if args.command == "train":
        return cmd_train(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
