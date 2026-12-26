"""Release management: promote with a gate, automatic rollback, recovery checks.

    python -m pipeline.release status
    python -m pipeline.release promote 1.0.0     # first release of the baseline
    python -m pipeline.release promote 1.1.0     # candidate: gate fails -> auto rollback
    python -m pipeline.release rollback          # manual rollback to last known-good
    python -m pipeline.release recovery-check    # verify the serving version is healthy

Promotion flow
  1. stage the candidate (registry.production = candidate, status pending_verification)
  2. post-deploy smoke checks against the service running the candidate
  3. release gate on the golden dataset (thresholds in configs/gate.json,
     including "no accuracy regression vs the known-good version")
  4a. PASS -> candidate becomes production and last_known_good
  4b. BLOCK -> automatic rollback to last_known_good + recovery checks; exit code 1
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app
from app.registry import available_versions, load_registry, record_event, save_registry
from app.settings import REPORTS_DIR, ROOT, request_log_path
from pipeline.evaluate import evaluate_and_gate, load_golden, write_reports

RELEASE_REPORTS = REPORTS_DIR / "release"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def service_checks(expected_version: str) -> list[dict[str, Any]]:
    """Start the service exactly as production would (version from the registry) and probe it."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    app = create_app(log_path=request_log_path().with_name("release_checks.jsonl"))
    with TestClient(app) as client:
        r = client.get("/health")
        add("health endpoint returns 200", r.status_code == 200, f"status={r.status_code} body={r.json()}")
        served = r.json().get("model_version")
        add("serving expected model version", served == expected_version, f"expected={expected_version} served={served}")

        r = client.get("/version")
        add("version endpoint reports metadata", r.status_code == 200 and r.json().get("model_type") is not None,
            f"model_type={r.json().get('model_type')} git_sha={str(r.json().get('git_sha'))[:10]}")

        golden = load_golden()
        smoke: dict[str, dict] = {}
        for case in golden:  # first golden case of every intent
            smoke.setdefault(case["expected_label"], case)
        correct = 0
        for case in smoke.values():
            resp = client.post("/predict", json={"text": case["text"]})
            correct += resp.status_code == 200 and resp.json()["label"] == case["expected_label"]
        add("smoke predictions (1 golden case per intent)", correct == len(smoke), f"{correct}/{len(smoke)} correct")

        r = client.post("/predict", json={"text": ""})
        add("invalid request rejected with 422", r.status_code == 422, f"status={r.status_code}")
        r = client.get("/metrics")
        add("no server errors during checks", r.json()["error_rate_5xx"] == 0.0, f"error_rate_5xx={r.json()['error_rate_5xx']}")
    return checks


def recovery_check(expected_version: str | None = None) -> dict[str, Any]:
    reg = load_registry()
    expected = expected_version or reg["production"]
    checks = service_checks(expected)
    metrics, gate = evaluate_and_gate(expected)
    checks.append({"check": f"release gate re-run on v{expected}", "passed": gate["passed"],
                   "detail": f"accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']} decision={gate['decision']}"})
    passed = all(c["passed"] for c in checks)
    return {"version": expected, "passed": passed, "checks": checks}


def rollback(target: str | None = None, reason: str = "manual") -> dict[str, Any]:
    reg = load_registry()
    target = target or reg.get("last_known_good")
    if not target:
        raise SystemExit("No known-good version to roll back to.")
    from_version = reg.get("production")
    reg["production"] = target
    reg["status"] = "rolled_back"
    record_event(reg, "rollback", target, from_version=from_version, reason=reason)
    save_registry(reg)
    print(f"ROLLBACK: production {from_version} -> {target} (reason: {reason})")
    recovery = recovery_check(target)
    reg = load_registry()
    reg["status"] = "active" if recovery["passed"] else "degraded"
    record_event(reg, "recovery_check", target, passed=recovery["passed"])
    save_registry(reg)
    _print_checks("Recovery checks", recovery["checks"])
    print(f"RECOVERY: {'SUCCESS' if recovery['passed'] else 'FAILED'} - serving v{target}")
    return {"from_version": from_version, "to_version": target, "reason": reason, "recovery": recovery}


def promote(version: str) -> bool:
    if os.environ.get("MODEL_VERSION"):
        raise SystemExit("Unset MODEL_VERSION: promotion must serve the version from the registry.")
    if version not in available_versions():
        raise SystemExit(f"Model v{version} is not trained. Run: python -m pipeline.train --version {version}")

    report: dict[str, Any] = {"candidate": version, "started_at": _now()}
    reg = load_registry()
    previous, known_good = reg.get("production"), reg.get("last_known_good")
    report.update(previous_production=previous, last_known_good=known_good)

    # 1. stage the candidate
    reg["production"], reg["status"] = version, "pending_verification"
    record_event(reg, "deploy_started", version, previous=previous)
    save_registry(reg)
    print(f"DEPLOY: staged v{version} (previous production: {previous}, last known-good: {known_good})")

    # 2. post-deploy smoke checks  3. release gate
    smoke = service_checks(version)
    _print_checks("Post-deploy smoke checks", smoke)
    metrics, gate = evaluate_and_gate(version)
    write_reports(metrics, gate)
    _print_checks(f"Release gate for v{version}", [{"check": c["check"], "passed": c["passed"], "detail": f"{c['value']} {c['op']} {c['threshold']}"} for c in gate["checks"]])
    passed = gate["passed"] and all(c["passed"] for c in smoke)
    report.update(smoke_checks=smoke, gate=gate)

    reg = load_registry()
    if passed:
        reg["production"], reg["last_known_good"], reg["status"] = version, version, "active"
        record_event(reg, "promoted", version, accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"])
        save_registry(reg)
        print(f"RELEASE GATE: PASS -> v{version} promoted to production")
        report["outcome"] = "PROMOTED"
    else:
        failed = [c["check"] for c in gate["checks"] if not c["passed"]] + [c["check"] for c in smoke if not c["passed"]]
        record_event(reg, "gate_failed", version, failed_checks=failed)
        save_registry(reg)
        print(f"RELEASE GATE: BLOCK -> v{version} rejected (failed: {', '.join(failed)})")
        report["outcome"] = "BLOCKED_AND_ROLLED_BACK"
        if known_good:
            report["rollback"] = rollback(known_good, reason=f"release gate blocked v{version}")
        else:
            reg = load_registry()
            reg["production"], reg["status"] = None, "no_production_model"
            save_registry(reg)
    report["finished_at"] = _now()
    path = _write_release_report(report)
    print(f"report: {path}")
    return passed


def _print_checks(title: str, checks: list[dict[str, Any]]) -> None:
    print(f"  {title}:")
    for c in checks:
        print(f"    [{'PASS' if c['passed'] else 'FAIL'}] {c['check']} - {c['detail']}")


def _write_release_report(report: dict[str, Any]) -> Path:
    v = report["candidate"]
    lines = [
        f"# Release attempt: v{v}",
        "",
        f"- Started: {report['started_at']}  |  Finished: {report['finished_at']}",
        f"- Previous production: `{report['previous_production']}`  |  Last known-good: `{report['last_known_good']}`",
        f"- **Outcome: {report['outcome']}**",
        "",
        "## 1. Post-deploy smoke checks (candidate staged)",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    lines += [f"| {c['check']} | {'PASS' if c['passed'] else '**FAIL**'} | {c['detail']} |" for c in report["smoke_checks"]]
    lines += ["", f"## 2. Release gate: **{report['gate']['decision']}**", "", "| Check | Value | Rule | Result |", "|---|---|---|---|"]
    lines += [f"| {c['check']} | {c['value']} | {c['op']} {c['threshold']} | {'PASS' if c['passed'] else '**FAIL**'} |" for c in report["gate"]["checks"]]
    lines += ["", f"Full evaluation: [`reports/evaluation/eval_v{v}.md`](../evaluation/eval_v{v}.md)"]
    if "rollback" in report:
        rb = report["rollback"]
        lines += ["", "## 3. Automatic rollback", "", f"Production pointer moved `{rb['from_version']}` -> `{rb['to_version']}` (reason: {rb['reason']}).",
                  "", f"## 4. Recovery checks on v{rb['to_version']}: **{'SUCCESS' if rb['recovery']['passed'] else 'FAILED'}**", "",
                  "| Check | Result | Detail |", "|---|---|---|"]
        lines += [f"| {c['check']} | {'PASS' if c['passed'] else '**FAIL**'} | {c['detail']} |" for c in rb["recovery"]["checks"]]
    RELEASE_REPORTS.mkdir(parents=True, exist_ok=True)
    path = RELEASE_REPORTS / f"release_v{v}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Model release management")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("promote"); p.add_argument("version")
    r = sub.add_parser("rollback"); r.add_argument("--to", default=None)
    c = sub.add_parser("recovery-check"); c.add_argument("--version", default=None)
    args = parser.parse_args()

    if args.cmd == "status":
        reg = load_registry()
        print(f"production={reg.get('production')} last_known_good={reg.get('last_known_good')} status={reg.get('status')}")
        print(f"trained versions: {available_versions()}")
        for e in reg.get("history", [])[-10:]:
            print(f"  {e['ts']} {e['event']:<15} v{e['version']}  {({k: v for k, v in e.items() if k not in ('ts', 'event', 'version')})}")
        return 0
    if args.cmd == "promote":
        return 0 if promote(args.version) else 1
    if args.cmd == "rollback":
        return 0 if rollback(args.to)["recovery"]["passed"] else 1
    if args.cmd == "recovery-check":
        res = recovery_check(args.version)
        _print_checks(f"Recovery checks on v{res['version']}", res["checks"])
        print(f"RECOVERY: {'SUCCESS' if res['passed'] else 'FAILED'}")
        return 0 if res["passed"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
