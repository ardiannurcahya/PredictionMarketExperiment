"""Utility functions"""

import yaml
import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_env(key: str, default: Any = None) -> str:
    """Get environment variable"""
    load_dotenv()
    return os.getenv(key, default)


def ensure_dir(path: str) -> Path:
    """Ensure directory exists"""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def format_timestamp(ts: Any) -> str:
    """Format timestamp to ISO format"""
    if hasattr(ts, "isoformat"):
        return ts.isoformat()
    return str(ts)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division with default value"""
    if denominator == 0:
        return default
    return numerator / denominator
