"""Section 04: monitoring metrics, alerts and drift detection."""
from __future__ import annotations

import numpy as np

from app.observability import RollingMetrics
from monitoring import analyze
from monitoring.drift import build_reference_profile, detect_drift, psi
from monitoring.simulate import run


def test_rolling_metrics_error_rate_and_p95():
    m = RollingMetrics()
    for i in range(1, 101):
        m.add(500 if i <= 10 else 200, float(i))
    snap = m.snapshot()
    assert snap["error_rate_5xx"] == 0.10
    assert snap["p95_latency_ms"] == round(float(np.percentile(range(1, 101), 95)), 2)


def test_psi_is_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(10, 2, 1000)
    assert psi(ref, rng.normal(10, 2, 500)) < 0.1
    assert psi(ref, rng.normal(16, 2, 500)) > 0.2


def test_psi_smoothing_handles_empty_bins():
    assert np.isfinite(psi([1, 2, 3, 4, 5] * 20, [100] * 30))


def test_detect_drift_flags_shifted_feature_only():
    rng = np.random.default_rng(1)
    profile = build_reference_profile({"a": rng.normal(0, 1, 500).tolist(), "b": rng.normal(0, 1, 500).tolist()})
    result = detect_drift(profile, {"a": rng.normal(0, 1, 100).tolist(), "b": rng.normal(3, 1, 100).tolist()})
    assert result["drift_detected"] and result["drifted_features"] == ["b"]


def test_detect_drift_needs_minimum_samples():
    profile = build_reference_profile({"a": list(range(100))})
    assert detect_drift(profile, {"a": [1, 2, 3]})["features"]["a"]["status"] == "insufficient_data"


def test_simulation_triggers_expected_alerts(production_registry, tmp_path):
    log = tmp_path / "simulation.jsonl"
    manifest = run(log_path=log)
    assert sum(p["n_requests"] for p in manifest["phases"]) >= 30
    summary = analyze.analyze(log)
    rules = {(a["rule"], tuple(w for w in summary["windows"] if w["window"] == a["window"])[0]["phases"][0]) for a in summary["alerts"]}
    assert ("high_error_rate", "incident") in rules
    assert ("high_p95_latency", "incident") in rules
    assert ("input_drift", "drift") in rules
    # normal traffic must not raise any alert
    assert not [a for a in summary["alerts"] if summary["windows"][a["window"] - 1]["phases"] == ["normal"]]
    assert summary["by_phase"]["normal"]["error_rate_5xx"] == 0
    assert (tmp_path / "alerts.jsonl").read_text().count("\n") == len(summary["alerts"])
