#!/usr/bin/env python3
"""Dataset Builder CLI - Phase 7

Subcommands:
    status    Show data availability in ClickHouse (labels + features)
    build     Build ML-ready datasets from ClickHouse data
    validate  Validate exported Parquet files for leakage, balance, schema

Examples:
    python main.py status
    python main.py build --timeframe 5m
    python main.py build --start-date 2024-01-01 --end-date 2024-02-01
    python main.py build --output-dir /mnt/datasets --force
    python main.py validate --input-dir data/datasets --timeframe 5m
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import structlog

logger = structlog.get_logger()


# ── helpers ───────────────────────────────────────────────────────────────────


def _parse_date(value: str) -> datetime:
    """Parse ISO date string (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS) to datetime."""
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"Invalid date format: '{value}'. Expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS"
    )


def _print_ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def _print_warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def _print_err(msg: str) -> None:
    print(f"  [ERR] {msg}")


def _dataset_ready_message(info: dict, min_days: int, min_samples: int) -> str | None:
    if info["labels"] < min_samples:
        return f"only {info['labels']} labels available; need at least {min_samples}"
    if info.get("days_covered", 0) < min_days:
        return f"only {info.get('days_covered', 0)} day(s) covered; need at least {min_days}"
    return None


# ── commands ──────────────────────────────────────────────────────────────────


def cmd_status(args: argparse.Namespace) -> int:
    from src.config import load_config
    from src.fetcher import ClickHouseFetcher

    cfg = load_config(args.config)
    print(
        f"\n=== Dataset Builder - Data Availability ===\n"
        f"  ClickHouse: {cfg.clickhouse.host}:{cfg.clickhouse.port}"
        f"  db={cfg.clickhouse.database}\n"
    )

    try:
        with ClickHouseFetcher(cfg.clickhouse) as fetcher:
            summary = fetcher.get_data_summary()
    except ConnectionError as exc:
        _print_err(f"Cannot connect to ClickHouse: {exc}")
        return 1

    min_days = cfg.dataset.min_days_for_training
    min_samples = cfg.dataset.min_samples_for_training

    for tf, info in summary.items():
        print(f"Timeframe: {tf}")
        labels = info["labels"]
        print(f"  Labels:           {labels}")
        print(f"  Feature markets:  {info['feature_markets']}")
        if info["date_min"]:
            print(f"  Date range:       {info['date_min']} -> {info['date_max']}")
            print(f"  Days covered:     {info.get('days_covered', 0)}")
        else:
            print("  Date range:       No data yet")

        reason = _dataset_ready_message(info, min_days, min_samples)
        if labels == 0:
            _print_err("No labels - data pipeline may not be running")
        elif reason:
            _print_warn(reason)
        else:
            _print_ok(f"Ready ({labels} labels)")
        print()

    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from src.builder import DatasetBuilder
    from src.config import load_config
    from src.exporter import export_dataset
    from src.fetcher import ClickHouseFetcher
    from src.splitter import build_time_based_splits

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir or cfg.dataset.output_dir)
    timeframes = [args.timeframe] if args.timeframe else cfg.dataset.timeframes
    formats = cfg.dataset.formats
    min_days = cfg.dataset.min_days_for_training
    min_samples = cfg.dataset.min_samples_for_training
    start_dt: datetime | None = args.start_date
    end_dt: datetime | None = args.end_date
    force: bool = args.force

    print(f"\n=== Dataset Builder - Build ===")
    if start_dt:
        print(f"  Date range: {start_dt.date()} -> {end_dt.date() if end_dt else 'latest'}")
    print(f"  Output:     {output_dir}")
    print()

    try:
        with ClickHouseFetcher(cfg.clickhouse) as fetcher:
            builder = DatasetBuilder(fetcher, cfg)
            summary = fetcher.get_data_summary()

            for tf in timeframes:
                tf_dir = output_dir / tf
                full_parquet = tf_dir / "full" / f"dataset_{tf}.parquet"
                info = summary.get(tf, {})
                reason = _dataset_ready_message(info, min_days, min_samples)

                if full_parquet.exists() and not force:
                    _print_warn(
                        f"[{tf}] Dataset already exists at {full_parquet}. "
                        "Use --force to overwrite."
                    )
                    continue

                if reason and not args.allow_insufficient_data:
                    _print_warn(
                        f"[{tf}] Skipping build: {reason}. "
                        "Use --allow-insufficient-data to build anyway."
                    )
                    continue

                print(f"[{tf}] Fetching labels and features...")
                try:
                    df = builder.build_dataset(tf, start_dt=start_dt, end_dt=end_dt)
                except ValueError as exc:
                    # build_dataset raises ValueError on leakage; treat as fatal.
                    _print_err(f"[{tf}] Build failed: {exc}")
                    return 1

                if df.empty:
                    _print_warn(f"[{tf}] No data - skipping export")
                    continue

                # Export full dataset (audit columns + features + label)
                for fmt in formats:
                    export_dataset(df, str(tf_dir / "full"), f"dataset_{tf}", format=fmt)
                # Export training-only frame (features + label, no audit cols, no nulls)
                train_frame = builder.to_training_frame(df)
                for fmt in formats:
                    export_dataset(
                        train_frame,
                        str(tf_dir / "training"),
                        f"training_{tf}",
                        format=fmt,
                    )

                # Walk-forward splits
                splits = build_time_based_splits(
                    df,
                    train_days=cfg.dataset.split.train_days,
                    val_days=cfg.dataset.split.val_days,
                    test_days=cfg.dataset.split.test_days,
                    min_samples=cfg.dataset.split.min_samples,
                )

                for i, (train, val, test) in enumerate(splits):
                    fold_dir = tf_dir / f"fold_{i:02d}"
                    for fmt in formats:
                        export_dataset(train, str(fold_dir), "train", format=fmt)
                        export_dataset(val, str(fold_dir), "val", format=fmt)
                        export_dataset(test, str(fold_dir), "test", format=fmt)
                        export_dataset(
                            builder.to_training_frame(train),
                            str(fold_dir / "training"),
                            "train",
                            format=fmt,
                        )
                        export_dataset(
                            builder.to_training_frame(val),
                            str(fold_dir / "training"),
                            "val",
                            format=fmt,
                        )
                        export_dataset(
                            builder.to_training_frame(test),
                            str(fold_dir / "training"),
                            "test",
                            format=fmt,
                        )

                # Write manifest for the full dataset
                manifest_path = builder.write_manifest(
                    df, str(tf_dir / "full"), tf, folds=len(splits)
                )

                _print_ok(
                    f"[{tf}] {len(df):,} samples | "
                    f"{df['market_id'].nunique():,} markets | "
                    f"{len(splits)} folds -> {tf_dir}"
                )
                print(f"       Manifest: {manifest_path}")

    except ConnectionError as exc:
        _print_err(f"Cannot connect to ClickHouse: {exc}")
        return 1
    except Exception as exc:
        _print_err(f"Unexpected error: {exc}")
        logger.error("Build failed", error=str(exc))
        return 1

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate exported datasets for leakage, label balance, and schema."""
    import pandas as pd

    from src.config import FEATURE_NAMES, load_config

    cfg = load_config(args.config)
    input_dir = Path(args.input_dir)
    timeframes = [args.timeframe] if args.timeframe else cfg.dataset.timeframes

    forbidden_training_cols = {
        "timestamp",
        "market_id",
        "outcome",
        "timeframe",
        "market_start",
        "market_end",
        "btc_price_open",
        "btc_price_close",
        "time_to_resolution",
        "hour_of_day",
        "day_of_week",
        "time_normalized",
        "feature_fill_ratio",
    }

    all_ok = True
    for tf in timeframes:
        full_file = input_dir / tf / "full" / f"dataset_{tf}.parquet"
        manifest_file = input_dir / tf / "full" / "manifest.json"
        training_file = input_dir / tf / "training" / f"training_{tf}.parquet"

        print(f"\n=== {tf} ===")

        if not full_file.exists():
            _print_warn(f"No dataset at {full_file} - run 'build' first")
            all_ok = False
            continue

        df = pd.read_parquet(full_file)
        print(f"  Full dataset:  {len(df):,} rows x {len(df.columns)} cols")
        print(f"  Markets:       {df['market_id'].nunique():,}")

        # Label balance
        if "label" in df.columns:
            vc = df["label"].value_counts()
            pos = vc.get(1, 0)
            neg = vc.get(0, 0)
            rate = pos / len(df) if len(df) > 0 else 0.0
            print(f"  Label 1 (win): {pos:,} ({rate:.1%})")
            print(f"  Label 0 (lose):{neg:,} ({1 - rate:.1%})")
            if 0.3 <= rate <= 0.7:
                _print_ok("Label balance OK")
            else:
                _print_warn(f"Label imbalance ({rate:.1%} positive)")

        # Leakage check
        if "timestamp" in df.columns and "market_end" in df.columns:
            n_leak = (pd.to_datetime(df["timestamp"]) >= pd.to_datetime(df["market_end"])).sum()
            if n_leak > 0:
                _print_err(f"Future leakage in {n_leak} rows!")
                all_ok = False
            else:
                _print_ok("No future leakage")

        # time_to_resolution sanity
        if "time_to_resolution" in df.columns:
            neg_ttr = (df["time_to_resolution"] < 0).sum()
            if neg_ttr:
                _print_warn(f"{neg_ttr} rows with negative time_to_resolution")
                all_ok = False

        # Manifest
        if manifest_file.exists():
            with open(manifest_file) as f:
                m = json.load(f)
            _print_ok(f"Manifest OK - built_at={m.get('built_at', '?')[:19]}")
        else:
            _print_warn("No manifest.json - re-run 'build' to generate")

        # Training file contract
        if training_file.exists():
            train_df = pd.read_parquet(training_file)
            expected = FEATURE_NAMES + ["label"]
            if list(train_df.columns) != expected:
                _print_err("Training column order does not match canonical feature order")
                all_ok = False
            leaked = forbidden_training_cols.intersection(train_df.columns)
            if leaked:
                _print_err(f"Training file contains audit columns: {sorted(leaked)}")
                all_ok = False
            if train_df[FEATURE_NAMES].isnull().any().any():
                _print_err("Training file contains null feature values")
                all_ok = False
            if not leaked and list(train_df.columns) == expected:
                _print_ok(
                    f"Training contract OK ({len(train_df):,} rows, {len(FEATURE_NAMES)} features)"
                )
        else:
            _print_warn(f"No training file at {training_file}")

    print()
    return 0 if all_ok else 1


# ── entry point ───────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Polymarket Dataset Builder - Phase 7",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Path to config.yaml (default: auto-detect config.yaml in this directory)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ── status ────────────────────────────────────────────────────────
    sub.add_parser("status", help="Show data availability in ClickHouse")

    # ── build ─────────────────────────────────────────────────────────
    p_build = sub.add_parser("build", help="Build ML datasets from ClickHouse")
    p_build.add_argument(
        "--timeframe",
        choices=["5m", "15m"],
        default=None,
        help="Build only this timeframe (default: all three)",
    )
    p_build.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help="Output directory (overrides config)",
    )
    p_build.add_argument(
        "--start-date",
        type=_parse_date,
        default=None,
        dest="start_date",
        metavar="YYYY-MM-DD",
        help="Only include markets that started on or after this date",
    )
    p_build.add_argument(
        "--end-date",
        type=_parse_date,
        default=None,
        dest="end_date",
        metavar="YYYY-MM-DD",
        help="Only include markets that ended on or before this date",
    )
    p_build.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite existing dataset files",
    )
    p_build.add_argument(
        "--allow-insufficient-data",
        action="store_true",
        default=False,
        help="Build even when min label/day thresholds are not met",
    )

    # ── validate ──────────────────────────────────────────────────────
    p_val = sub.add_parser("validate", help="Validate exported dataset files")
    p_val.add_argument(
        "--input-dir",
        default="data/datasets",
        metavar="DIR",
    )
    p_val.add_argument(
        "--timeframe",
        choices=["5m", "15m"],
        default=None,
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "status":
        return cmd_status(args)
    if args.command == "build":
        return cmd_build(args)
    if args.command == "validate":
        return cmd_validate(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
