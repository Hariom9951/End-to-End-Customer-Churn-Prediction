"""Centralized configuration and structured logging utilities."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration resolved relative to the project root."""
    env_path = os.getenv("CONFIG_PATH")
    path = Path(config_path or env_path or DEFAULT_CONFIG_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def setup_logger(name: str = "churn_pipeline", level: str | None = None) -> logging.Logger:
    """Return a structured console logger with consistent formatting."""
    log_level_str = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(log_level)
    logger.propagate = False
    return logger


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Infinity floats to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def save_json(data: Any, path: str | Path) -> Path:
    """Persist a Python object to strict RFC-compliant JSON with UTF-8 encoding."""
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_data = _sanitize_json_value(data)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(clean_data, fh, indent=2, default=str, allow_nan=False)
    return target


def load_json(path: str | Path) -> Any:
    """Load a JSON file from disk."""
    target = resolve_path(path)
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)
