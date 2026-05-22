#!/usr/bin/env python3
"""ML training CLI for exported Polymarket datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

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


def _default_manifest_file(dataset_dir: Path, timeframe: str) -> Path:
    return dataset_dir / timeframe / "full" / "manifest.json"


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


def _load_manifest(manifest_file: Path) -> dict:
    if not manifest_file.exists():
        return {}
    with open(manifest_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _derive_split_sizes(n_rows: int) -> tuple[int, int, int, int]:
    if n_rows < 12:
        raise ValueError("Need at least 12 rows for adaptive validation splits")

    test_size = max(4, n_rows // 5)
    val_size = max(4, n_rows // 5)
    train_size = n_rows - test_size - val_size
    if train_size < 4:
        train_size = max(4, n_rows // 2)
        remaining = n_rows - train_size
        val_size = max(4, remaining // 2)
        test_size = n_rows - train_size - val_size

    step_size = max(1, test_size)
    if train_size + val_size + test_size > n_rows or min(train_size, val_size, test_size) <= 0:
        raise ValueError(f"Could not derive valid split sizes from {n_rows} rows")
    return train_size, val_size, test_size, step_size


def _save_feature_importance(output_dir: Path, timeframe: str, trainer: XGBoostTrainer) -> Optional[Path]:
    try:
        importance = trainer.get_feature_importance()
    except ValueError:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"btc_{timeframe}_v1_feature_importance.csv"
    importance.to_csv(path, index=False)
    return path


def _save_metadata(
    output_dir: Path,
    timeframe: str,
    rows: int,
    metrics: dict,
    input_file: Path,
    manifest: Optional[dict] = None,
    validation: Optional[dict] = None,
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
        "manifest": manifest or {},
        "validation": validation or {},
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return metadata_path


def _build_validation_result(args: argparse.Namespace, X: pd.DataFrame, y: pd.Series) -> tuple[dict[str, float], dict[str, int]]:
    train_size = args.train_size
    val_size = args.val_size
    test_size = args.test_size
    step_size = args.step_size

    if args.auto_validate:
        train_size, val_size, test_size, step_size = _derive_split_sizes(len(X))

    validator = WalkForwardValidator(
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        step_size=step_size,
    )
    metrics = validator.validate(X, y)
    config = {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "step_size": step_size,
        "folds": len(validator.results),
    }
    return metrics, config


def _flag_enabled(args: argparse.Namespace, name: str) -> bool:
    value = getattr(args, name, False)
    return value is True


def cmd_status(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir)
    for timeframe in args.timeframes:
        input_file = _default_input_file(dataset_dir, timeframe)
        manifest = _load_manifest(_default_manifest_file(dataset_dir, timeframe))
        print(f"[{timeframe}]")
        if not input_file.exists():
            print("  dataset: missing")
            continue

        X, y = _load_training_frame(input_file)
        print(f"  rows: {len(X)}")
        print(f"  features: {len(X.columns)}")
        print(f"  label_balance: {int((y == 1).sum())}/{len(y)} positive")
        if manifest:
            print(f"  markets: {manifest.get('markets', 0)}")
            print(f"  date_min: {manifest.get('date_min')}")
            print(f"  date_max: {manifest.get('date_max')}")
        try:
            train_size, val_size, test_size, step_size = _derive_split_sizes(len(X))
            print(
                f"  adaptive_validation: train={train_size}, val={val_size}, "
                f"test={test_size}, step={step_size}"
            )
        except ValueError as exc:
            print(f"  adaptive_validation: unavailable ({exc})")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir)
    timeframe = args.timeframe
    input_file = Path(args.input_file) if args.input_file else _default_input_file(dataset_dir, timeframe)

    X, y = _load_training_frame(input_file)
    metrics, config = _build_validation_result(args, X, y)

    print(json.dumps({"timeframe": timeframe, "rows": len(X), "validation": config, "metrics": metrics}, indent=2, sort_keys=True))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    timeframe = args.timeframe
    input_file = (
        Path(args.input_file)
        if args.input_file
        else _default_input_file(Path(args.dataset_dir), timeframe)
    )
    output_dir = Path(args.output_dir)
    manifest = _load_manifest(_default_manifest_file(Path(args.dataset_dir), timeframe))

    X, y = _load_training_frame(input_file)
    if len(X) < args.min_rows:
        print(f"[{timeframe}] skipped: only {len(X)} rows available; need at least {args.min_rows}.")
        return 1

    logger.info("training.start", timeframe=timeframe, rows=len(X), input_file=str(input_file))

    metrics: dict[str, float] = {}
    validation_config: dict[str, int] = {}
    if _flag_enabled(args, "validate") or _flag_enabled(args, "auto_validate"):
        validation_metrics, validation_config = _build_validation_result(args, X, y)
        metrics.update(validation_metrics)

    trainer = XGBoostTrainer()
    train_metrics = trainer.train(X, y)
    metrics.update(train_metrics)

    model_path = output_dir / f"btc_{timeframe}_v1.joblib"
    trainer.save_model(str(model_path))
    metadata_path = _save_metadata(
        output_dir,
        timeframe,
        len(X),
        metrics,
        input_file,
        manifest,
        validation_config,
    )
    importance_path = _save_feature_importance(output_dir, timeframe, trainer)

    print(f"[{timeframe}] trained {len(X)} rows -> {model_path}")
    print(f"[{timeframe}] metadata -> {metadata_path}")
    if importance_path:
        print(f"[{timeframe}] feature importance -> {importance_path}")
    if metrics:
        print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def cmd_train_all(args: argparse.Namespace) -> int:
    exit_code = 0
    for timeframe in args.timeframes:
        train_args = argparse.Namespace(**vars(args))
        train_args.timeframe = timeframe
        try:
            rc = cmd_train(train_args)
        except Exception as exc:
            print(f"[{timeframe}] failed: {exc}")
            rc = 1
        if rc != 0:
            exit_code = rc
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Polymarket ML training CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_status = subparsers.add_parser("status", help="Show dataset and validation readiness")
    p_status.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_status.add_argument("--timeframes", nargs="+", default=["5m", "15m"], choices=["5m", "15m"])

    p_validate = subparsers.add_parser("validate", help="Run walk-forward validation only")
    p_validate.add_argument("--timeframe", choices=["5m", "15m"], required=True)
    p_validate.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_validate.add_argument("--input-file", default=None)
    p_validate.add_argument("--auto-validate", action="store_true")
    p_validate.add_argument("--train-size", type=int, default=500)
    p_validate.add_argument("--val-size", type=int, default=100)
    p_validate.add_argument("--test-size", type=int, default=100)
    p_validate.add_argument("--step-size", type=int, default=100)

    p_train = subparsers.add_parser("train", help="Train one timeframe model")
    p_train.add_argument("--timeframe", choices=["5m", "15m"], required=True)
    p_train.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_train.add_argument("--input-file", default=None)
    p_train.add_argument("--output-dir", default="../models")
    p_train.add_argument("--min-rows", type=int, default=100)
    p_train.add_argument("--validate", action="store_true")
    p_train.add_argument("--auto-validate", action="store_true")
    p_train.add_argument("--train-size", type=int, default=500)
    p_train.add_argument("--val-size", type=int, default=100)
    p_train.add_argument("--test-size", type=int, default=100)
    p_train.add_argument("--step-size", type=int, default=100)

    p_train_all = subparsers.add_parser("train-all", help="Train all configured timeframes")
    p_train_all.add_argument("--timeframes", nargs="+", default=["5m", "15m"], choices=["5m", "15m"])
    p_train_all.add_argument("--dataset-dir", default="../dataset-builder/data/datasets")
    p_train_all.add_argument("--output-dir", default="../models")
    p_train_all.add_argument("--min-rows", type=int, default=20)
    p_train_all.add_argument("--validate", action="store_true")
    p_train_all.add_argument("--auto-validate", action="store_true")
    p_train_all.add_argument("--train-size", type=int, default=500)
    p_train_all.add_argument("--val-size", type=int, default=100)
    p_train_all.add_argument("--test-size", type=int, default=100)
    p_train_all.add_argument("--step-size", type=int, default=100)
    p_train_all.add_argument("--input-file", default=None)

    args = parser.parse_args()
    if args.command == "status":
        return cmd_status(args)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "train-all":
        return cmd_train_all(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
