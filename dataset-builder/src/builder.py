"""Dataset builder — aligns features with labels, validates leakage, adds time features.

Design:
- One training row per (resolved market, outcome) pair
- Features: last EAV snapshot computed BEFORE market resolution (no future leakage)
- Label: 1 if this specific outcome won, 0 if it lost
- Time features derived from the snapshot timestamp

Performance:
- _align_features_with_labels uses vectorized pandas (merge + groupby + pivot_table)
  instead of iterrows() + boolean mask, giving O(N log N) instead of O(M×N) complexity.
"""

from __future__ import annotations

import json
import importlib
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import structlog

from .config import TIMEFRAME_DURATIONS, Config
from .fetcher import ClickHouseFetcher

_FEATURE_COMPUTER_PATH = Path(__file__).resolve().parents[2] / "feature-computer"


def _load_feature_computer_package() -> None:
    if "fcsrc" in sys.modules:
        return
    package_init = _FEATURE_COMPUTER_PATH / "src" / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "fcsrc",
        package_init,
        submodule_search_locations=[str(_FEATURE_COMPUTER_PATH / "src")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["fcsrc"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)


_load_feature_computer_package()
compute_feature = importlib.import_module("fcsrc.computer.features").compute_feature
MarketFeatureState = importlib.import_module("fcsrc.computer.state").MarketFeatureState
FeatureRegistry = importlib.import_module("fcsrc.registry.registry").FeatureRegistry

logger = structlog.get_logger()

OUTCOMES = ("UP", "DOWN")


class DatasetBuilder:
    """Builds ML-ready datasets from ClickHouse feature and label tables."""

    def __init__(self, fetcher: ClickHouseFetcher, config: Config):
        self.fetcher = fetcher
        self.config = config
        self.registry = FeatureRegistry(str(_FEATURE_COMPUTER_PATH / "feature_registry.yaml"))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_dataset(
        self,
        timeframe: str,
        start_dt: Optional[datetime] = None,
        end_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Build an aligned feature-label DataFrame for one timeframe.

        Returns a DataFrame with columns:
            timestamp, market_id, outcome, timeframe,
            time_to_resolution, feature_fill_ratio,
            hour_of_day, day_of_week, time_normalized,
            <27 feature columns>,
            label, market_start, market_end, btc_price_open, btc_price_close
        """
        logger.info("Building dataset", timeframe=timeframe, start=start_dt, end=end_dt)

        labels_df = self.fetcher.fetch_labels(timeframe, start_dt, end_dt)
        if labels_df.empty:
            logger.warning("No labels found — cannot build dataset", timeframe=timeframe)
            return pd.DataFrame()

        # Scope feature query to labeled markets only (avoids full table scan)
        market_ids = labels_df["market_id"].unique().tolist()
        features_df = self.fetcher.fetch_features_eav(
            timeframe=timeframe,
            start_dt=start_dt,
            end_dt=end_dt,
            market_ids=market_ids,
            gap_seconds=self.config.dataset.gap_seconds,
            pre_window_offset_seconds=self.config.dataset.pre_window_offset_seconds,
            min_elapsed_seconds=self.config.dataset.min_elapsed_seconds,
        )
        if features_df.empty:
            logger.warning("No features found in features_eav, backfilling from raw history", timeframe=timeframe)
            return self._build_dataset_from_raw_history(labels_df, timeframe)

        aligned = self._align_features_with_labels(features_df, labels_df)
        if aligned.empty:
            logger.warning("No aligned samples from features_eav, backfilling from raw history", timeframe=timeframe)
            return self._build_dataset_from_raw_history(labels_df, timeframe)

        aligned = self._add_time_features(aligned)
        stats = self._validate_dataset(aligned)
        logger.info("Dataset built", timeframe=timeframe, **stats)
        return self._order_columns(aligned)

    def _build_dataset_from_raw_history(self, labels_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        market_ids = labels_df["market_id"].unique().tolist()
        candles_df = self.fetcher.fetch_candles(timeframe, market_ids)
        if candles_df.empty:
            logger.warning("No candles found for raw-history backfill", timeframe=timeframe)
            return pd.DataFrame()

        orderbook_df = self.fetcher.fetch_orderbook(market_ids)
        trades_df = self.fetcher.fetch_trades(market_ids)
        btc_start = pd.to_datetime(labels_df["market_start"]).min() - pd.Timedelta(minutes=90)
        btc_end = pd.to_datetime(labels_df["market_end"]).max() + pd.Timedelta(minutes=5)
        btc_df = self.fetcher.fetch_btc_prices(btc_start.to_pydatetime(), btc_end.to_pydatetime())

        rows: list[dict] = []
        for label in labels_df.itertuples(index=False):
            limit_end = pd.to_datetime(label.market_end)
            if self.config.dataset.gap_seconds > 0:
                limit_end = limit_end - pd.Timedelta(seconds=self.config.dataset.gap_seconds)
            elif self.config.dataset.pre_window_offset_seconds > 0:
                limit_end = pd.to_datetime(label.market_start) - pd.Timedelta(seconds=self.config.dataset.pre_window_offset_seconds)

            limit_start = pd.to_datetime(label.market_start)
            if self.config.dataset.min_elapsed_seconds > 0:
                limit_start = limit_start + pd.Timedelta(seconds=self.config.dataset.min_elapsed_seconds)

            market_candles = candles_df[
                (candles_df["market_id"] == label.market_id)
                & (candles_df["timestamp"] >= limit_start)
                & (candles_df["timestamp"] < limit_end)
            ]
            if market_candles.empty:
                continue

            outcome_states: dict[str, tuple[MarketFeatureState, datetime]] = {}
            for outcome in OUTCOMES:
                state_row = self._build_outcome_state(
                    label.market_id,
                    outcome,
                    timeframe,
                    label.market_start,
                    label.market_end,
                    market_candles[market_candles["outcome"] == outcome],
                    orderbook_df[
                        (orderbook_df["market_id"] == label.market_id)
                        & (orderbook_df["outcome"] == outcome)
                        & (orderbook_df["timestamp"] >= limit_start)
                        & (orderbook_df["timestamp"] < limit_end)
                    ],
                    trades_df[
                        (trades_df["market_id"] == label.market_id)
                        & (trades_df["outcome"] == outcome)
                        & (trades_df["timestamp"] >= limit_start)
                        & (trades_df["timestamp"] < limit_end)
                    ],
                )
                if state_row is not None:
                    outcome_states[outcome] = state_row

            if set(outcome_states) != set(OUTCOMES):
                continue

            for outcome in OUTCOMES:
                state, snapshot_ts = outcome_states[outcome]
                counterpart_state, _ = outcome_states["DOWN" if outcome == "UP" else "UP"]
                btc_context = self._build_btc_context(btc_df, snapshot_ts)
                feature_row = {
                    "timestamp": snapshot_ts,
                    "market_id": label.market_id,
                    "outcome": outcome,
                    "timeframe": timeframe,
                    "market_start": label.market_start,
                    "market_end": label.market_end,
                    "btc_price_open": label.btc_price_open,
                    "btc_price_close": label.btc_price_close,
                }
                for feature_name in self.config.dataset.feature_names:
                    feature_row[feature_name] = compute_feature(
                        feature_name,
                        state,
                        self.registry,
                        snapshot_ts.to_pydatetime() if hasattr(snapshot_ts, "to_pydatetime") else snapshot_ts,
                        btc_data=btc_context,
                        counterpart_state=counterpart_state,
                    )
                feature_row["feature_fill_ratio"] = 1.0
                feature_row["time_to_resolution"] = (
                    pd.to_datetime(label.market_end) - pd.to_datetime(snapshot_ts)
                ).total_seconds()
                base_label = int(label.label)
                feature_row["label"] = base_label if outcome == "UP" else 1 - base_label
                rows.append(feature_row)

        if not rows:
            return pd.DataFrame()

        aligned = pd.DataFrame(rows)
        aligned = self._add_time_features(aligned)
        stats = self._validate_dataset(aligned)
        logger.info("Dataset backfilled from raw history", timeframe=timeframe, **stats)
        return self._order_columns(aligned)

    def _build_outcome_state(
        self,
        market_id: str,
        outcome: str,
        timeframe: str,
        market_start: datetime,
        market_end: datetime,
        candles_df: pd.DataFrame,
        orderbook_df: pd.DataFrame,
        trades_df: pd.DataFrame,
    ) -> Optional[tuple[MarketFeatureState, datetime]]:
        if candles_df.empty and orderbook_df.empty and trades_df.empty:
            return None

        state = MarketFeatureState(market_id=market_id, outcome=outcome, timeframe=timeframe)
        state.created_at = pd.to_datetime(market_start).to_pydatetime()
        state.resolution_time = pd.to_datetime(market_end).to_pydatetime()

        last_ts: Optional[pd.Timestamp] = None
        candles_df = candles_df.sort_values("timestamp")
        for row in candles_df.itertuples(index=False):
            ts = pd.to_datetime(row.timestamp).to_pydatetime()
            state.update_midpoint(float(row.midpoint), ts)
            state.trade_count += 1
            state.last_trade_price = float(row.close_odds)
            state.last_trade_size = float(row.volume_shares)
            state.trade_size_history.append(float(row.volume_shares))
            last_ts = pd.to_datetime(row.timestamp)

        orderbook_df = orderbook_df.sort_values("timestamp")
        for row in orderbook_df.itertuples(index=False):
            ts = pd.to_datetime(row.timestamp).to_pydatetime()
            state.update_midpoint(float(row.midpoint), ts)
            state.update_orderbook(
                float(row.best_bid),
                float(row.best_ask),
                float(row.bid_size),
                float(row.ask_size),
                float(row.spread),
                ts,
            )
            last_ts = pd.to_datetime(row.timestamp)

        trades_df = trades_df.sort_values("timestamp")
        for row in trades_df.itertuples(index=False):
            ts = pd.to_datetime(row.timestamp).to_pydatetime()
            state.update_trade(float(row.price), float(row.size), str(row.side), ts)
            last_ts = pd.to_datetime(row.timestamp)

        if last_ts is None:
            return None
        return state, last_ts

    def _build_btc_context(self, btc_df: pd.DataFrame, snapshot_ts: pd.Timestamp) -> dict:
        history = btc_df[btc_df["timestamp"] <= pd.to_datetime(snapshot_ts)].sort_values("timestamp")
        if history.empty:
            return {"close": 0.0, "returns": []}
        closes = history["close"].astype(float).tolist()
        returns: list[float] = []
        for i in range(1, len(closes)):
            prev = closes[i - 1]
            returns.append((closes[i] - prev) / prev if prev else 0.0)
        return {"close": closes[-1], "returns": returns}

    def to_training_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the model-training view: canonical feature columns + label only.

        This is the safe boundary for ML training — strips all audit/metadata
        columns that could cause future leakage if accidentally passed to a model.
        NaN feature values are filled with 0.0 (safe default; tree models are
        robust to zero-imputation when features are missing at inference time too).
        """
        if df.empty:
            return df.copy()

        missing = [c for c in self.config.dataset.feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing required feature columns: {missing}")
        if "label" not in df.columns:
            raise ValueError("Dataset missing required 'label' column")

        train_df = df[self.config.dataset.feature_names + ["label"]].copy()
        train_df[self.config.dataset.feature_names] = train_df[
            self.config.dataset.feature_names
        ].fillna(0.0)
        train_df["label"] = train_df["label"].astype(int)
        return train_df

    def write_manifest(
        self,
        df: pd.DataFrame,
        output_dir: str,
        timeframe: str,
        folds: int = 0,
    ) -> Path:
        """Write a JSON manifest file alongside the dataset.

        The manifest captures build provenance so the ML trainer can validate
        the dataset without re-reading the Parquet file.
        """
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "manifest.json"

        stats = self._validate_dataset(df) if not df.empty else {}

        date_min: Optional[str] = None
        date_max: Optional[str] = None
        if not df.empty and "market_start" in df.columns:
            date_min = str(pd.to_datetime(df["market_start"]).min())
            date_max = str(pd.to_datetime(df["market_end"]).max())

        manifest = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "timeframe": timeframe,
            "total_samples": len(df),
            "markets": int(df["market_id"].nunique()) if not df.empty else 0,
            "date_min": date_min,
            "date_max": date_max,
            "label_0": stats.get("label_0", 0),
            "label_1": stats.get("label_1", 0),
            "positive_rate": stats.get("positive_rate", 0.0),
            "feature_columns": stats.get("feature_columns", 0),
            "avg_null_frac": stats.get("avg_null_frac", 0.0),
            "min_fill_ratio": stats.get("min_fill_ratio", 0.0),
            "leakage_rows": stats.get("leakage_rows", 0),
            "folds": folds,
            "config": {
                "train_days": self.config.dataset.split.train_days,
                "val_days": self.config.dataset.split.val_days,
                "test_days": self.config.dataset.split.test_days,
                "min_feature_fill_ratio": self.config.dataset.min_feature_fill_ratio,
                "min_samples_for_training": self.config.dataset.min_samples_for_training,
            },
        }

        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        logger.info("Wrote dataset manifest", path=str(manifest_path))
        return manifest_path

    def describe(self, df: pd.DataFrame) -> dict:
        """Return a human-readable summary dict of a built dataset."""
        if df.empty:
            return {"status": "empty"}

        summary: dict = {
            "total_samples": len(df),
            "markets": df["market_id"].nunique(),
            "outcomes": sorted(df["outcome"].unique().tolist()),
            "timeframes": sorted(df["timeframe"].unique().tolist()),
        }

        if "label" in df.columns:
            vc = df["label"].value_counts().to_dict()
            summary["label_dist"] = {str(k): v for k, v in sorted(vc.items())}
            summary["positive_rate"] = round(vc.get(1, 0) / len(df), 4)

        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"])
            summary["date_min"] = str(ts.min().date())
            summary["date_max"] = str(ts.max().date())
            summary["days_covered"] = (ts.max() - ts.min()).days + 1

        if "feature_fill_ratio" in df.columns:
            summary["avg_fill_ratio"] = round(float(df["feature_fill_ratio"].mean()), 4)
            summary["min_fill_ratio"] = round(float(df["feature_fill_ratio"].min()), 4)

        feat_cols = [c for c in df.columns if c in self.config.dataset.feature_names]
        summary["feature_columns_present"] = len(feat_cols)
        summary["feature_columns_expected"] = len(self.config.dataset.feature_names)

        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _align_features_with_labels(
        self, features_df: pd.DataFrame, labels_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Vectorized feature-label alignment with no future leakage guarantee.

        Algorithm (all steps are vectorized — O(N log N) total):
          1. Merge features with label boundaries to get market_end per row.
          2. Drop rows where as_of >= market_end (strict no-leakage filter).
          3. Keep only the latest snapshot per (market_id, outcome, timeframe).
          4. Pivot EAV → wide (feature_name becomes columns).
          5. Canonicalize: ensure all 27 feature columns exist; drop unknowns.
          6. Filter samples with feature_fill_ratio below threshold.
          7. Join with full label metadata; compute per-outcome labels.
        """
        # Step 1: join with market bounds for the leakage and pre-window boundaries
        label_bounds = labels_df[["market_id", "timeframe", "market_start", "market_end"]].drop_duplicates(
            subset=["market_id", "timeframe"]
        )
        merged = features_df.merge(label_bounds, on=["market_id", "timeframe"], how="inner")

        # Step 2: strict no-future-leakage filter with optional gap period or pre-window offset
        if self.config.dataset.pre_window_offset_seconds > 0:
            offset_delta = pd.Timedelta(seconds=self.config.dataset.pre_window_offset_seconds)
            # Take snapshots that are at least pre_window_offset_seconds before the market starts
            merged = merged.loc[merged["as_of"] <= merged["market_start"] - offset_delta].copy()
        elif self.config.dataset.gap_seconds > 0:
            gap_delta = pd.Timedelta(seconds=self.config.dataset.gap_seconds)
            merged = merged.loc[merged["as_of"] <= merged["market_end"] - gap_delta].copy()
        else:
            merged = merged.loc[merged["as_of"] < merged["market_end"]].copy()

        if self.config.dataset.min_elapsed_seconds > 0:
            elapsed_delta = pd.Timedelta(seconds=self.config.dataset.min_elapsed_seconds)
            merged = merged.loc[merged["as_of"] >= merged["market_start"] + elapsed_delta].copy()

        if merged.empty:
            logger.warning("No pre-resolution features found after leakage filter")
            return pd.DataFrame()

        # Step 3: keep only the latest snapshot per (market_id, outcome, timeframe)
        group_keys = ["market_id", "outcome", "timeframe"]
        max_as_of = merged.groupby(group_keys)["as_of"].transform("max")
        last = merged.loc[merged["as_of"] == max_as_of].drop(columns=["market_start", "market_end"])

        # Step 4: pivot EAV → wide
        try:
            wide = last.pivot_table(
                index=group_keys + ["as_of"],
                columns="feature_name",
                values="feature_value",
                aggfunc="first",
            ).reset_index()
        except Exception as exc:
            logger.error("Feature pivot failed", error=str(exc))
            return pd.DataFrame()
        wide.columns.name = None
        wide = wide.rename(columns={"as_of": "timestamp"})

        # Step 5: canonicalize columns — all 27 features must be present
        for feat in self.config.dataset.feature_names:
            if feat not in wide.columns:
                wide[feat] = np.nan
        # Drop any unknown feature columns that aren't in the registry
        keep = group_keys + ["timestamp"] + self.config.dataset.feature_names
        wide = wide[[c for c in keep if c in wide.columns]].copy()

        # Step 6: feature fill ratio + filter sparse samples
        wide["feature_fill_ratio"] = wide[self.config.dataset.feature_names].notna().mean(axis=1)
        threshold = self.config.dataset.min_feature_fill_ratio
        n_before = len(wide)
        wide = wide.loc[wide["feature_fill_ratio"] >= threshold].copy()
        if (dropped := n_before - len(wide)) > 0:
            logger.warning(
                "Dropped samples below min_feature_fill_ratio",
                dropped=dropped,
                remaining=len(wide),
                threshold=threshold,
            )
        if wide.empty:
            return pd.DataFrame()

        # Step 7: join full label metadata back in
        label_meta = labels_df.drop_duplicates(subset=["market_id", "timeframe"])
        wide = wide.merge(
            label_meta[
                [
                    "market_id",
                    "timeframe",
                    "market_start",
                    "market_end",
                    "btc_price_open",
                    "btc_price_close",
                    "label",
                ]
            ],
            on=["market_id", "timeframe"],
            how="inner",
        )

        # Compute time_to_resolution and per-outcome labels
        wide["time_to_resolution"] = (
            pd.to_datetime(wide["market_end"]) - pd.to_datetime(wide["timestamp"])
        ).dt.total_seconds()

        # base label: 1 = UP outcome won (from labels table)
        base_label = wide["label"].astype(int)
        wide["label"] = np.where(wide["outcome"] == "UP", base_label, 1 - base_label)

        return wide

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add hour_of_day, day_of_week, time_normalized columns."""
        if df.empty:
            return df
        df = df.copy()
        ts = pd.to_datetime(df["timestamp"])
        df["hour_of_day"] = ts.dt.hour.astype(np.uint8)
        df["day_of_week"] = ts.dt.dayofweek.astype(np.uint8)

        # time_normalized: fraction of market elapsed at snapshot time
        # = 1 - (seconds_until_resolution / total_market_duration)
        durations = df["timeframe"].map(TIMEFRAME_DURATIONS).fillna(300).astype(float)
        df["time_normalized"] = (1.0 - (df["time_to_resolution"] / durations)).clip(0.0, 1.0)
        return df

    def _order_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Produce deterministic column order: audit → features → label → rest."""
        audit = [c for c in self.config.dataset.audit_columns if c in df.columns]
        features = [c for c in self.config.dataset.feature_names if c in df.columns]
        label = ["label"] if "label" in df.columns else []
        rest = [c for c in df.columns if c not in set(audit + features + label)]
        return df[audit + features + label + rest]

    def _validate_dataset(self, df: pd.DataFrame) -> dict:
        """Validate dataset integrity. Returns stats dict. Raises on leakage."""
        stats: dict = {
            "total_samples": len(df),
            "markets": int(df["market_id"].nunique()) if "market_id" in df.columns else 0,
            "outcomes": int(df["outcome"].nunique()) if "outcome" in df.columns else 0,
        }

        # Label balance
        if "label" in df.columns:
            label_counts = df["label"].value_counts().to_dict()
            stats["label_0"] = int(label_counts.get(0, 0))
            stats["label_1"] = int(label_counts.get(1, 0))
            if stats["total_samples"] > 0:
                stats["positive_rate"] = round(stats["label_1"] / stats["total_samples"], 3)
                if not (0.3 <= stats["positive_rate"] <= 0.7):
                    logger.warning(
                        "Label imbalance detected",
                        positive_rate=stats["positive_rate"],
                    )

        # Future leakage check — must be strictly zero
        if "timestamp" in df.columns and "market_end" in df.columns:
            leakage_mask = pd.to_datetime(df["timestamp"]) >= pd.to_datetime(df["market_end"])
            n_leakage = int(leakage_mask.sum())
            if n_leakage > 0:
                logger.error("Future leakage detected!", rows_with_leakage=n_leakage)
                raise ValueError(
                    f"Future leakage detected in {n_leakage} rows — dataset is invalid"
                )
            stats["leakage_rows"] = 0

        # Feature coverage
        feat_cols = [c for c in df.columns if c in self.config.dataset.feature_names]
        if feat_cols:
            null_fracs = df[feat_cols].isnull().mean()
            highly_null = null_fracs[null_fracs > 0.5].index.tolist()
            if highly_null:
                logger.warning("Features with >50% null values", features=highly_null)
            stats["feature_columns"] = len(feat_cols)
            stats["avg_null_frac"] = round(float(null_fracs.mean()), 4)
            stats["min_fill_ratio"] = round(
                float(df["feature_fill_ratio"].min())
                if "feature_fill_ratio" in df.columns
                else 1.0,
                4,
            )

        # Minimum sample warning
        if len(df) < self.config.dataset.min_samples_for_training:
            logger.warning(
                "Dataset below minimum sample threshold",
                actual=len(df),
                minimum=self.config.dataset.min_samples_for_training,
            )

        return stats
