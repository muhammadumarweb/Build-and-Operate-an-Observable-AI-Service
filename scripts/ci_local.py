"""Run the CI pipeline locally (same steps as .github/workflows/ci.yml).

    python scripts/ci_local.py

Every step's output is written to reports/ci/ci_local_run.log and a summary to
reports/ci/ci_local_summary.md. Steps marked "expect failure" demonstrate the
release gate blocking the candidate: the step passes when the command FAILS.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "ci"
PY = sys.executable

STEPS: list[tuple[str, list[str], bool]] = [
    # (name, command, expect_failure)
    ("Regenerate training data (deterministic)", [PY, "-m", "pipeline.generate_data"], False),
    ("Verify training data unchanged (data version)", ["git", "diff", "--exit-code", "--stat", "data/train.csv"], False),
    ("Unit + integration tests (pytest)", [PY, "-m", "pytest", "-v", "--junitxml=reports/ci/junit.xml"], False),
    ("Train baseline v1.0.0 (MLflow run)", [PY, "-m", "pipeline.train", "--version", "1.0.0"], False),
    ("Train candidate v1.1.0 (MLflow run)", [PY, "-m", "pipeline.train", "--version", "1.1.0"], False),
    ("Compare MLflow runs", [PY, "-m", "pipeline.compare_runs"], False),
    ("Release gate: production v1.0.0 (must PASS)", [PY, "-m", "pipeline.evaluate", "--version", "1.0.0", "--gate"], False),
    ("Release gate: candidate v1.1.0 (expected BLOCK)", [PY, "-m", "pipeline.evaluate", "--version", "1.1.0", "--gate"], True),
    ("Promote candidate v1.1.0 -> gate fails -> auto rollback", [PY, "-m", "pipeline.release", "promote", "1.1.0"], True),
    ("Recovery checks on production", [PY, "-m", "pipeline.release", "recovery-check"], False),
    ("Registry status", [PY, "-m", "pipeline.release", "status"], False),
    ("Simulate 150 requests (normal / incident / drift)", [PY, "-m", "monitoring.simulate"], False),
    ("Analyze logs: error rate, P95, alerts, drift", [PY, "-m", "monitoring.analyze"], False),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    env.pop("MODEL_VERSION", None)
    results = []
    with (OUT / "ci_local_run.log").open("w", encoding="utf-8") as log:
        log.write(f"Local CI run {datetime.now(timezone.utc).isoformat(timespec='seconds')}  python={sys.version.split()[0]}\n")
        for name, cmd, expect_fail in STEPS:
            print(f"==> {name}", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            dt = time.perf_counter() - t0
            ok = (proc.returncode != 0) if expect_fail else (proc.returncode == 0)
            status = ("PASS (failed as expected)" if expect_fail else "PASS") if ok else "FAIL"
            results.append((name, " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)), proc.returncode, status, dt))
            log.write(f"\n{'=' * 100}\n$ {' '.join(cmd[1:] if cmd[0] == PY else cmd)}\n# step: {name} | exit={proc.returncode} | {status} | {dt:.1f}s\n{'=' * 100}\n")
            log.write(proc.stdout)
            if proc.stderr.strip():
                log.write("\n[stderr]\n" + "\n".join(l for l in proc.stderr.splitlines() if "httpx" not in l) + "\n")
            print(f"    {status}  (exit {proc.returncode}, {dt:.1f}s)", flush=True)
            if not ok:
                print(proc.stdout[-3000:], proc.stderr[-3000:])
                break

    passed = all(r[3].startswith("PASS") for r in results) and len(results) == len(STEPS)
    md = ["# Local CI run", "", f"Run at {datetime.now(timezone.utc).isoformat(timespec='seconds')} - overall: **{'SUCCESS' if passed else 'FAILED'}**", "",
          "| # | Step | Command | Exit code | Result | Time (s) |", "|---|---|---|---|---|---|"]
    md += [f"| {i} | {n} | `{c}` | {code} | {s} | {dt:.1f} |" for i, (n, c, code, s, dt) in enumerate(results, 1)]
    md += ["", "Full output: [`ci_local_run.log`](ci_local_run.log)"]
    (OUT / "ci_local_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nLOCAL CI: {'SUCCESS' if passed else 'FAILED'} -> reports/ci/ci_local_summary.md")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
