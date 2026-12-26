"""Section 05: promotion, failed gate, automatic rollback and recovery."""
from __future__ import annotations

from app.registry import load_registry
from pipeline import release


def test_failed_gate_rolls_back_to_known_good(production_registry, candidate):
    assert release.promote(candidate) is False
    reg = load_registry()
    assert reg["production"] == "1.0.0"
    assert reg["last_known_good"] == "1.0.0"
    assert reg["status"] == "active"
    events = [e["event"] for e in reg["history"]]
    assert events[-4:] == ["deploy_started", "gate_failed", "rollback", "recovery_check"]
    assert reg["history"][-1]["passed"] is True


def test_promoting_good_model_succeeds(production_registry):
    assert release.promote("1.0.0") is True
    reg = load_registry()
    assert reg["production"] == reg["last_known_good"] == "1.0.0"


def test_manual_rollback_and_recovery_check(production_registry):
    reg = load_registry()
    reg["production"] = "0.9.0-bad"  # simulate a bad version that slipped into production
    from app.registry import save_registry
    save_registry(reg)
    result = release.rollback(reason="test")
    assert result["to_version"] == "1.0.0" and result["recovery"]["passed"]
    assert load_registry()["production"] == "1.0.0"


def test_recovery_check_passes_for_production(production_registry):
    res = release.recovery_check()
    assert res["passed"], res
