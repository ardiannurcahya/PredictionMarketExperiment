"""Polymarket Dataset Builder — Phase 7.

Public API:
    DatasetBuilder   — builds aligned feature-label DataFrames from ClickHouse
    ClickHouseFetcher — fetches labels and features_eav from ClickHouse
    Config / load_config — configuration model with env var support
    build_time_based_splits — walk-forward calendar splits
    export_dataset / export_to_parquet / export_to_feather — Parquet/Feather export
"""

from .builder import DatasetBuilder
from .config import (
    AUDIT_COLUMNS,
    FEATURE_NAMES,
    TIMEFRAME_DURATIONS,
    ClickHouseConfig,
    Config,
    DatasetConfig,
    SplitConfig,
    load_config,
)
from .exporter import (
    export_dataset,
    export_to_feather,
    export_to_parquet,
    load_from_feather,
    load_from_parquet,
)
from .fetcher import ClickHouseFetcher
from .labeler import (
    align_labels_with_features,
    create_binary_label,
    create_multi_class_label,
    create_return_label,
    label_for_outcome,
    label_from_resolution,
    validate_label_balance,
    validate_no_future_leakage,
)
from .splitter import (
    build_time_based_splits,
    expanding_window_split,
    split_features_labels,
    walk_forward_split,
)

__all__ = [
    # builder
    "DatasetBuilder",
    # config
    "AUDIT_COLUMNS",
    "FEATURE_NAMES",
    "TIMEFRAME_DURATIONS",
    "Config",
    "ClickHouseConfig",
    "DatasetConfig",
    "SplitConfig",
    "load_config",
    # exporter
    "export_dataset",
    "export_to_feather",
    "export_to_parquet",
    "load_from_feather",
    "load_from_parquet",
    # fetcher
    "ClickHouseFetcher",
    # labeler
    "align_labels_with_features",
    "create_binary_label",
    "create_return_label",
    "create_multi_class_label",
    "label_for_outcome",
    "label_from_resolution",
    "validate_label_balance",
    "validate_no_future_leakage",
    # splitter
    "build_time_based_splits",
    "expanding_window_split",
    "split_features_labels",
    "walk_forward_split",
]
