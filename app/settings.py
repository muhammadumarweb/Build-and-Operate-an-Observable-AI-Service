"""Central configuration for the service and the MLOps pipeline.

Every path can be overridden with an environment variable so that tests and
CI can run against temporary directories without touching the real registry.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "configs"
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", ROOT / "reports"))

# Request validation limits
MIN_TEXT_CHARS = 3
MAX_TEXT_CHARS = 2000

# Predictions below this confidence are flagged as low confidence
LOW_CONFIDENCE_THRESHOLD = 0.45


def models_dir() -> Path:
    return Path(os.environ.get("MODELS_DIR", ROOT / "models"))


def request_log_path() -> Path:
    return Path(os.environ.get("REQUEST_LOG_PATH", ROOT / "logs" / "requests.jsonl"))


def mlflow_tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
