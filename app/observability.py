"""Structured request logging, in-memory rolling metrics and fault injection."""
from __future__ import annotations

import json
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class RequestLogger:
    """Appends one JSON object per request to a .jsonl file (thread-safe)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class RollingMetrics:
    """Keeps the last N requests in memory so /metrics can report live numbers."""

    def __init__(self, size: int = 500):
        self._items: deque[tuple[int, float]] = deque(maxlen=size)
        self._lock = threading.Lock()

    def add(self, status: int, latency_ms: float) -> None:
        with self._lock:
            self._items.append((status, latency_ms))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._items)
        if not items:
            return {"window_requests": 0, "error_rate_5xx": 0.0, "invalid_rate_4xx": 0.0, "p50_latency_ms": None, "p95_latency_ms": None}
        statuses = np.array([s for s, _ in items])
        latencies = np.array([lat for _, lat in items])
        return {
            "window_requests": len(items),
            "error_rate_5xx": round(float(np.mean(statuses >= 500)), 4),
            "invalid_rate_4xx": round(float(np.mean((statuses >= 400) & (statuses < 500))), 4),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        }


@dataclass
class Chaos:
    """Fault injection used to simulate an incident (extra latency and random 500s)."""

    latency_ms: float = 0.0
    error_rate: float = 0.0
    seed: int = 7
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    @property
    def active(self) -> bool:
        return self.latency_ms > 0 or self.error_rate > 0

    def extra_delay_s(self) -> float:
        return 0.0 if self.latency_ms <= 0 else self.latency_ms * self.rng.uniform(0.8, 1.6) / 1000

    def should_fail(self) -> bool:
        return self.error_rate > 0 and self.rng.random() < self.error_rate
