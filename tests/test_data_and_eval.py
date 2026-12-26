"""Sections 02/03: reproducible data, golden dataset integrity, evaluation and the release gate."""
from __future__ import annotations

import pandas as pd

from app.registry import LABELS, load_model
from pipeline.evaluate import evaluate_model, load_gate_config, load_golden, run_gate
from pipeline.generate_data import generate
from pipeline.train import TRAIN_PATH


def test_data_generation_is_deterministic():
    assert generate() == generate()
    assert generate(seed=1) != generate()


def test_committed_training_data_matches_generator():
    df = pd.read_csv(TRAIN_PATH)
    assert list(df.itertuples(index=False, name=None)) == generate()


def test_golden_dataset_integrity():
    golden = load_golden()
    assert len(golden) >= 20
    assert len({c["id"] for c in golden}) == len(golden)
    assert {c["expected_label"] for c in golden} == set(LABELS)
    assert all(c["text"].strip() and c["tag"] for c in golden)


def test_golden_set_does_not_leak_into_training_data():
    train_texts = {t.lower().strip() for t in pd.read_csv(TRAIN_PATH)["text"]}
    assert not [c["id"] for c in load_golden() if c["text"].lower().strip() in train_texts]


def test_training_records_versions(trained_models):
    meta = trained_models["1.0.0"]
    for key in ("model_version", "git_sha", "data_sha256", "golden_sha256", "data_version", "config"):
        assert key in meta
    assert meta["config"]["version"] == "1.0.0"


def test_baseline_passes_gate():
    metrics = evaluate_model(load_model("1.0.0"))
    gate = run_gate(metrics, load_gate_config())
    assert gate["passed"], gate
    assert metrics["n_cases"] >= 20


def test_candidate_is_blocked_by_gate(candidate):
    baseline = evaluate_model(load_model("1.0.0"))
    gate = run_gate(evaluate_model(load_model(candidate)), load_gate_config(), production_metrics=baseline)
    assert not gate["passed"]
    assert gate["decision"] == "BLOCK"
    failed = {c["check"] for c in gate["checks"] if not c["passed"]}
    assert "accuracy" in failed and any(f.startswith("accuracy_drop_vs_production") for f in failed)


def test_gate_logic_thresholds():
    cfg = {"min_accuracy": 0.9, "min_macro_f1": 0.9, "min_class_recall": 0.5, "max_p95_latency_ms": 10, "max_accuracy_drop_vs_production": 0.02}
    good = {"model_version": "x", "accuracy": 0.95, "macro_f1": 0.95, "min_class_recall": 0.8, "p95_latency_ms": 1.0}
    assert run_gate(good, cfg)["passed"]
    assert not run_gate({**good, "p95_latency_ms": 11}, cfg)["passed"]
    assert not run_gate({**good, "macro_f1": 0.5}, cfg)["passed"]
    prod = {**good, "model_version": "prod", "accuracy": 0.99}
    assert not run_gate(good, cfg, production_metrics=prod)["passed"]  # 4-point regression
