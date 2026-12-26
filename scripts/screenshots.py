"""Capture evidence screenshots with Playwright driving the installed Chrome/Edge.

    pip install playwright      # no browser download needed: uses installed Chrome or Edge
    python scripts/screenshots.py

1. starts the real service (uvicorn) and captures Swagger UI and JSON endpoints
2. starts the MLflow UI and captures the experiment runs and the run comparison
3. renders key CLI outputs from reports/ci/ci_local_run.log as terminal-style pages
Images are written to docs/screenshots/.
"""
from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PY = sys.executable
API_PORT, MLFLOW_PORT = 8765, 5055

class Shooter:
    def __init__(self, pw):
        for channel in ("chrome", "msedge", None):
            try:
                self.browser = pw.chromium.launch(channel=channel) if channel else pw.chromium.launch()
                break
            except Exception:
                continue
        else:
            raise SystemExit("No Chrome/Edge available for Playwright")

    def __call__(self, url: str, name: str, width: int = 1400, height: int = 900, wait_ms: int = 1000,
                 wait_text: str | None = None, full_page: bool = False, scroll_to: str | None = None) -> None:
        page = self.browser.new_page(viewport={"width": width, "height": height})
        page.goto(url)
        if wait_text:
            page.get_by_text(wait_text).first.wait_for(timeout=60000)
        page.wait_for_timeout(wait_ms)
        if scroll_to:
            target = page.get_by_text(scroll_to, exact=True).last
            target.scroll_into_view_if_needed()
            target.evaluate("el => el.scrollIntoView({block: 'start'})")
            page.wait_for_timeout(800)
        out = OUT / name
        page.screenshot(path=str(out), full_page=full_page)
        page.close()
        print("saved " + str(out.relative_to(ROOT)))


def stop(proc: subprocess.Popen) -> None:
    """Stop a server and its worker processes."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=30)


def wait_for(url: str, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"timed out waiting for {url}")


def call(url: str, payload: dict | None = None) -> None:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except urllib.error.HTTPError:
        pass


TERMINAL_CSS = """body{background:#0d1117;color:#c9d1d9;font:14px/1.45 Consolas,'Courier New',monospace;margin:0;padding:18px 24px}
.title{color:#8b949e;border-bottom:1px solid #30363d;padding-bottom:8px;margin-bottom:10px}.prompt{color:#58a6ff}
.pass{color:#3fb950;font-weight:bold}.fail{color:#f85149;font-weight:bold}.warn{color:#d29922;font-weight:bold}pre{margin:0;white-space:pre-wrap}"""


def terminal_page(title: str, command: str, output: str, name: str) -> Path:
    body = html.escape(output)
    body = re.sub(r"(\[PASS\]|PASSED|PASS\b|SUCCESS|promoted to production)", r'<span class="pass">\1</span>', body)
    body = re.sub(r"(\[FAIL\]|FAILED|BLOCK\b|ROLLBACK:|rejected)", r'<span class="fail">\1</span>', body)
    body = re.sub(r"(ALERT \[[A-Z]+\])", r'<span class="warn">\1</span>', body)
    page = f"<html><head><style>{TERMINAL_CSS}</style></head><body><div class='title'>{html.escape(title)}</div><pre><span class='prompt'>$ {html.escape(command)}</span>\n{body}</pre></body></html>"
    path = Path(tempfile.mkdtemp()) / f"{name}.html"
    path.write_text(page, encoding="utf-8")
    return path


def log_sections() -> dict[str, tuple[str, str]]:
    text = (ROOT / "reports" / "ci" / "ci_local_run.log").read_text(encoding="utf-8")
    sections = {}
    for block in re.split(r"\n={100}\n\$ ", text)[1:]:
        header, _, rest = block.partition("\n")
        _, _, output = rest.partition("=" * 100 + "\n")
        output = output.split("\n[stderr]")[0]
        sections[header.strip()] = (header.strip(), output.rstrip())
    return sections


def main() -> None:
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        capture(Shooter(pw))


def capture(shot: Shooter) -> None:
    env = {**os.environ, "REQUEST_LOG_PATH": str(ROOT / "logs" / "requests.jsonl"), "MLFLOW_DISABLE_AGENT_HINT": "1"}
    env.pop("MODEL_VERSION", None)

    # 1. live service
    api = subprocess.Popen([PY, "-m", "uvicorn", "app.main:app", "--port", str(API_PORT)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{API_PORT}"
        wait_for(base + "/health")
        for text in ["I was charged twice this month", "where is my parcel", "the app crashes on start", "cancel my plan"]:
            call(base + "/predict", {"text": text})
        call(base + "/predict", {"text": ""})
        shot(base + "/docs", "01_swagger_ui.png", height=1000, wait_ms=1500, wait_text="/predict")
        shot(base + "/health", "02_health.png", height=260)
        shot(base + "/version", "03_version.png", height=320)
        shot(base + "/metrics", "04_metrics.png", height=320)
    finally:
        stop(api)

    # 2. MLflow UI
    ml = subprocess.Popen([PY, "-m", "mlflow", "server", "--backend-store-uri", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
                           "--port", str(MLFLOW_PORT), "--workers", "1"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{MLFLOW_PORT}"
        wait_for(base + "/health", timeout=120)
        import mlflow
        mlflow.set_tracking_uri(base)
        exp = mlflow.get_experiment_by_name("support-intent-classifier")
        runs = mlflow.search_runs([exp.experiment_id], order_by=["start_time DESC"]).drop_duplicates("tags.model_version")
        ids = json.dumps(runs["run_id"].tolist()).replace(" ", "")
        shot(f"{base}/#/experiments/{exp.experiment_id}/runs", "05_mlflow_runs.png", width=1600, height=800, wait_ms=3000, wait_text="v1.1.0-candidate")
        shot(f"{base}/#/compare-runs?runs={ids}&experiments=[\"{exp.experiment_id}\"]", "06_mlflow_compare.png",
             width=1600, height=1000, wait_ms=4000, wait_text="v1.0.0-baseline")
        for section, suffix in (("Parameters", "b_params"), ("Metrics", "c_metrics"), ("Tags", "d_tags")):
            shot(f"{base}/#/compare-runs?runs={ids}&experiments=[\"{exp.experiment_id}\"]", f"06{suffix}_mlflow_compare.png",
                 width=1600, height=1000, wait_ms=4000, wait_text="v1.0.0-baseline", scroll_to=section)
        baseline = runs[runs["tags.model_version"] == "1.0.0"]["run_id"].iloc[0]
        shot(f"{base}/#/experiments/{exp.experiment_id}/runs/{baseline}", "07_mlflow_run_detail.png", width=1600, height=1000,
             wait_ms=4000, wait_text="v1.0.0-baseline", full_page=True)
        shot(f"{base}/#/experiments/{exp.experiment_id}/runs/{baseline}/artifacts", "07b_mlflow_artifacts.png", width=1600, height=900,
             wait_ms=4000, wait_text="evaluation")
    finally:
        stop(ml)

    # 3. CLI evidence rendered as terminal pages
    sections = log_sections()
    wanted = [
        ("-m pytest", "08_pytest.png", "pytest suite", 1500),
        ("-m pipeline.evaluate --version 1.1.0 --gate", "09_gate_blocks_candidate.png", "Release gate blocks candidate v1.1.0", 380),
        ("-m pipeline.release promote 1.1.0", "10_promote_rollback_recovery.png", "Promotion attempt -> gate BLOCK -> automatic rollback -> recovery checks", 820),
        ("-m monitoring.analyze", "11_monitoring_alerts.png", "Monitoring analysis: error rate, P95, alerts, drift", 380),
    ]
    for key, name, title, height in wanted:
        match = next((v for k, v in sections.items() if k.startswith(key)), None)
        if match:
            page = terminal_page(title, "python " + match[0], match[1], name)
            shot(page.as_uri(), name, width=1400, height=height, wait_ms=200, full_page=True)
    md = ROOT / "reports" / "ci" / "ci_local_summary.md"
    rows = [l for l in md.read_text(encoding="utf-8").splitlines() if l.startswith("| ")]
    page = terminal_page("Local CI run (scripts/ci_local.py)", "python scripts/ci_local.py", "\n".join(rows), "ci")
    shot(page.as_uri(), "12_local_ci_summary.png", width=1500, height=300, wait_ms=200, full_page=True)


if __name__ == "__main__":
    main()
