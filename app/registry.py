"""A small, file-based model registry and model loader.

models/
  registry.json          -> which version is in production + release history
  1.0.0/model.joblib     -> trained scikit-learn pipeline
  1.0.0/metadata.json    -> params, data hash, git sha, metrics
  1.0.0/reference_profile.json -> input statistics used for drift detection
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.settings import models_dir

LABELS = ("account", "billing", "cancellation", "shipping", "technical")
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# --------------------------------------------------------------------------- registry
def registry_path() -> Path:
    return models_dir() / "registry.json"


def load_registry() -> dict[str, Any]:
    path = registry_path()
    if not path.exists():
        return {"production": None, "last_known_good": None, "history": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, Any]) -> None:
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def record_event(registry: dict[str, Any], event: str, version: str | None, **details: Any) -> None:
    registry.setdefault("history", []).append(
        {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, "version": version, **details}
    )


def resolve_version(explicit: str | None = None) -> str:
    """Explicit argument > MODEL_VERSION env var > registry production pointer."""
    version = explicit or os.environ.get("MODEL_VERSION") or load_registry().get("production")
    if not version:
        raise RuntimeError("No model version configured: train a model and promote it first.")
    return version


def model_dir(version: str) -> Path:
    return models_dir() / version


def available_versions() -> list[str]:
    root = models_dir()
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "model.joblib").exists())


# --------------------------------------------------------------------------- model
@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    n_tokens: int
    oov_rate: float


@dataclass
class LoadedModel:
    version: str
    pipeline: Any
    metadata: dict[str, Any]
    vocabulary: set[str] = field(default_factory=set)

    def predict(self, text: str) -> Prediction:
        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        best = int(np.argmax(probs))
        tokens = tokenize(text)
        oov = sum(1 for t in tokens if t not in self.vocabulary) / len(tokens) if tokens else 1.0
        return Prediction(
            label=str(classes[best]),
            confidence=round(float(probs[best]), 4),
            probabilities={str(c): round(float(p), 4) for c, p in zip(classes, probs)},
            n_tokens=len(tokens),
            oov_rate=round(oov, 4),
        )


def load_model(version: str) -> LoadedModel:
    path = model_dir(version)
    model_file = path / "model.joblib"
    if not model_file.exists():
        raise FileNotFoundError(f"Model {version} not found at {model_file}. Run: python -m pipeline.train --version {version}")
    pipeline = joblib.load(model_file)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    vectorizer = pipeline.named_steps["tfidf"]
    vocabulary = {term for term in vectorizer.vocabulary_ if " " not in term}
    return LoadedModel(version=version, pipeline=pipeline, metadata=metadata, vocabulary=vocabulary)
