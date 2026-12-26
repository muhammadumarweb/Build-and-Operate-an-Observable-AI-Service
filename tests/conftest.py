"""Test fixtures: every test session trains both model versions into a temporary
models directory, so tests never touch the real registry, logs or reports."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="intent-tests-"))
os.environ["MODELS_DIR"] = str(_TMP / "models")
os.environ["REQUEST_LOG_PATH"] = str(_TMP / "logs" / "requests.jsonl")
os.environ["REPORTS_DIR"] = str(_TMP / "reports")
os.environ.pop("MODEL_VERSION", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.registry import load_registry, record_event, save_registry  # noqa: E402

BASELINE, CANDIDATE = "1.0.0", "1.1.0"


@pytest.fixture(scope="session", autouse=True)
def trained_models():
    from pipeline.generate_data import generate, write_csv
    from pipeline.train import TRAIN_PATH, train

    if not TRAIN_PATH.exists():
        write_csv(generate(), TRAIN_PATH)
    versions = [v for v in (BASELINE, CANDIDATE) if (ROOT / "configs" / f"model_v{v}.json").exists()]
    return {v: train(v, use_mlflow=False) for v in versions}


@pytest.fixture()
def candidate(trained_models):
    """Candidate version; tests that need it are skipped until its config exists."""
    if CANDIDATE not in trained_models:
        pytest.skip(f"candidate v{CANDIDATE} is not defined yet (configs/model_v{CANDIDATE}.json)")
    return CANDIDATE


@pytest.fixture()
def production_registry():
    """Registry with the baseline as production and known-good (reset for each test)."""
    reg = {"production": BASELINE, "last_known_good": BASELINE, "status": "active", "history": []}
    record_event(reg, "promoted", BASELINE)
    save_registry(reg)
    yield load_registry()


@pytest.fixture()
def client(production_registry, tmp_path):
    from app.main import create_app

    app = create_app(log_path=tmp_path / "requests.jsonl")
    with TestClient(app) as c:
        c.log_path = tmp_path / "requests.jsonl"
        c.app_ref = app
        yield c
