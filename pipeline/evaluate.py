"""Golden-set evaluation and release gate.

    python -m pipeline.evaluate --version 1.0.0          # evaluate + write report
    python -m pipeline.evaluate --version 1.1.0 --gate   # exit code 1 if the gate fails

Metrics
  correctness : accuracy on the fixed golden dataset (data/golden.jsonl)
  quality     : macro-F1 (balanced across intents) + worst per-class recall
  performance : P95 single-request inference latency
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from app.registry import LABELS, LoadedModel, load_model, load_registry
from app.settings import CONFIG_DIR, DATA_DIR, REPORTS_DIR
from pipeline.common import read_json, sha256_file, write_json

GOLDEN_PATH = DATA_DIR / "golden.jsonl"
LATENCY_REPEATS = 5


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate_model(model: LoadedModel, golden: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    golden = golden or load_golden()
    y_true, y_pred, cases, latencies = [], [], [], []
    for case in golden:
        pred = None
        for _ in range(LATENCY_REPEATS):
            t0 = time.perf_counter()
            pred = model.predict(case["text"])
            latencies.append((time.perf_counter() - t0) * 1000)
        y_true.append(case["expected_label"])
        y_pred.append(pred.label)
        cases.append({**case, "predicted": pred.label, "confidence": pred.confidence, "correct": pred.label == case["expected_label"]})

    recalls = recall_score(y_true, y_pred, labels=list(LABELS), average=None, zero_division=0)
    tags = sorted({c["tag"] for c in cases})
    return {
        "model_version": model.version,
        "golden_sha256": sha256_file(GOLDEN_PATH),
        "n_cases": len(cases),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=list(LABELS), average="macro", zero_division=0)), 4),
        "min_class_recall": round(float(recalls.min()), 4),
        "per_class_recall": {lbl: round(float(r), 4) for lbl, r in zip(LABELS, recalls)},
        "accuracy_by_tag": {t: round(float(np.mean([c["correct"] for c in cases if c["tag"] == t])), 4) for t in tags},
        "mean_confidence": round(float(np.mean([c["confidence"] for c in cases])), 4),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "confusion_matrix": {"labels": list(LABELS), "matrix": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist()},
        "cases": cases,
    }


# --------------------------------------------------------------------------- gate
def run_gate(metrics: dict[str, Any], gate: dict[str, Any], production_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    checks = [
        ("accuracy", metrics["accuracy"], ">=", gate["min_accuracy"]),
        ("macro_f1", metrics["macro_f1"], ">=", gate["min_macro_f1"]),
        ("min_class_recall", metrics["min_class_recall"], ">=", gate["min_class_recall"]),
        ("p95_latency_ms", metrics["p95_latency_ms"], "<=", gate["max_p95_latency_ms"]),
    ]
    if production_metrics and production_metrics["model_version"] != metrics["model_version"]:
        drop = round(production_metrics["accuracy"] - metrics["accuracy"], 4)
        checks.append((f"accuracy_drop_vs_production({production_metrics['model_version']})", drop, "<=", gate["max_accuracy_drop_vs_production"]))

    results = []
    for name, value, op, threshold in checks:
        ok = value >= threshold if op == ">=" else value <= threshold
        results.append({"check": name, "value": value, "op": op, "threshold": threshold, "passed": bool(ok)})
    passed = all(r["passed"] for r in results)
    return {"model_version": metrics["model_version"], "decision": "PASS" if passed else "BLOCK", "passed": passed, "checks": results}


def load_gate_config() -> dict[str, Any]:
    return read_json(CONFIG_DIR / "gate.json")


def evaluate_and_gate(version: str) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = evaluate_model(load_model(version))
    production = load_registry().get("last_known_good") or load_registry().get("production")
    production_metrics = None
    if production and production != version:
        production_metrics = evaluate_model(load_model(production))
    gate = run_gate(metrics, load_gate_config(), production_metrics)
    return metrics, gate


# --------------------------------------------------------------------------- report
def render_markdown(metrics: dict[str, Any], gate: dict[str, Any]) -> str:
    lines = [
        f"# Evaluation report: model v{metrics['model_version']}",
        "",
        f"Golden dataset: `data/golden.jsonl` ({metrics['n_cases']} cases, sha256 `{metrics['golden_sha256'][:12]}`)",
        "",
        f"## Release gate decision: **{gate['decision']}**",
        "",
        "| Check | Value | Rule | Result |",
        "|---|---|---|---|",
    ]
    for c in gate["checks"]:
        lines.append(f"| {c['check']} | {c['value']} | {c['op']} {c['threshold']} | {'PASS' if c['passed'] else '**FAIL**'} |")
    lines += ["", "## Metrics", "", "| Metric | Value |", "|---|---|"]
    for k in ("accuracy", "macro_f1", "min_class_recall", "mean_confidence", "p50_latency_ms", "p95_latency_ms"):
        lines.append(f"| {k} | {metrics[k]} |")
    lines += ["", "## Per-class recall", "", "| Intent | Recall |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in metrics["per_class_recall"].items()]
    lines += ["", "## Accuracy by case type", "", "| Tag | Accuracy |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in metrics["accuracy_by_tag"].items()]
    cm = metrics["confusion_matrix"]
    lines += ["", "## Confusion matrix (rows = expected, columns = predicted)", "", "| | " + " | ".join(cm["labels"]) + " |", "|---" * (len(cm["labels"]) + 1) + "|"]
    lines += [f"| **{lbl}** | " + " | ".join(str(v) for v in row) + " |" for lbl, row in zip(cm["labels"], cm["matrix"])]
    wrong = [c for c in metrics["cases"] if not c["correct"]]
    lines += ["", f"## Misclassified cases ({len(wrong)})", ""]
    if wrong:
        lines += ["| ID | Text | Expected | Predicted | Confidence |", "|---|---|---|---|---|"]
        lines += [f"| {c['id']} | {c['text']} | {c['expected_label']} | {c['predicted']} | {c['confidence']} |" for c in wrong]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_reports(metrics: dict[str, Any], gate: dict[str, Any]) -> Path:
    out = REPORTS_DIR / "evaluation"
    version = metrics["model_version"]
    write_json(out / f"eval_v{version}.json", {"metrics": metrics, "gate": gate})
    path = out / f"eval_v{version}.md"
    path.write_text(render_markdown(metrics, gate), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a model on the golden set and apply the release gate")
    parser.add_argument("--version", required=True)
    parser.add_argument("--gate", action="store_true", help="exit with code 1 if the gate blocks the model")
    args = parser.parse_args()

    metrics, gate = evaluate_and_gate(args.version)
    report = write_reports(metrics, gate)
    print(f"model v{args.version}: accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']} "
          f"min_class_recall={metrics['min_class_recall']} p95_latency_ms={metrics['p95_latency_ms']}")
    for c in gate["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['value']} {c['op']} {c['threshold']}")
    print(f"RELEASE GATE: {gate['decision']}  (report: {report.relative_to(REPORTS_DIR.parent)})")
    return 0 if (gate["passed"] or not args.gate) else 1


if __name__ == "__main__":
    sys.exit(main())
