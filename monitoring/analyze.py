"""Analyze request logs: error rate, P95 latency, alerts and input drift.

    python -m monitoring.analyze                              # logs/simulation.jsonl
    python -m monitoring.analyze --log logs/requests.jsonl    # live service log

Outputs
  reports/monitoring/monitoring_report.md   human-readable report
  reports/monitoring/summary.json           all numbers
  reports/monitoring/figures/*.png          latency, window and drift charts
  logs/alerts.jsonl                         fired alerts (one JSON per line)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.registry import model_dir
from app.settings import CONFIG_DIR, REPORTS_DIR, ROOT
from monitoring.drift import detect_drift
from pipeline.common import read_json, write_json

OUT_DIR = REPORTS_DIR / "monitoring"


def load_logs(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def phase_of(record: dict[str, Any]) -> str:
    rid = record.get("request_id", "")
    return rid.split("-")[1] if rid.startswith("sim-") else "live"


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"requests": 0}
    status = np.array([r["status"] for r in records])
    lat = np.array([r["latency_ms"] for r in records])
    preds = [r for r in records if r["status"] == 200 and "confidence" in r]
    return {
        "requests": len(records),
        "status_counts": {str(k): v for k, v in sorted(Counter(status.tolist()).items())},
        "success_rate": round(float(np.mean(status < 400)), 4),
        "error_rate_5xx": round(float(np.mean(status >= 500)), 4),
        "invalid_rate_4xx": round(float(np.mean((status >= 400) & (status < 500))), 4),
        "p50_latency_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_latency_ms": round(float(np.percentile(lat, 99)), 2),
        "low_confidence_rate": round(float(np.mean([r["low_confidence"] for r in preds])), 4) if preds else 0.0,
        "mean_confidence": round(float(np.mean([r["confidence"] for r in preds])), 4) if preds else None,
        "model_versions": dict(Counter(r.get("model_version") for r in records)),
        "label_distribution": dict(Counter(r["label"] for r in preds)),
    }


def evaluate_windows(records: list[dict[str, Any]], rules: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    size, windows, alerts = rules["window_size"], [], []
    drift_cfg = rules["drift"]
    profiles: dict[str, dict] = {}
    for start in range(0, len(records), size):
        win = records[start : start + size]
        if len(win) < rules["min_window_requests"]:
            continue
        s = summarize(win)
        version = Counter(r.get("model_version") for r in win).most_common(1)[0][0]
        if version not in profiles:
            profiles[version] = read_json(model_dir(version) / "reference_profile.json")
        drift_win = records[max(0, start + len(win) - drift_cfg["window_size"]) : start + len(win)]
        preds = [r for r in drift_win if r["status"] == 200 and "confidence" in r]
        current = {f: [r[f] for r in preds] for f in drift_cfg["features"]}
        drift = detect_drift({f: profiles[version][f] for f in drift_cfg["features"]}, current, drift_cfg["psi_threshold"],
                             drift_cfg["ks_pvalue_threshold"], drift_cfg["min_samples"], drift_cfg["n_bins"])
        w = {"window": len(windows) + 1, "requests": f"{start + 1}-{start + len(win)}", "drift_requests": f"{start + len(win) - len(drift_win) + 1}-{start + len(win)}", "phases": sorted({phase_of(r) for r in win}),
             "from_ts": win[0]["ts"], "to_ts": win[-1]["ts"], **{k: s[k] for k in ("error_rate_5xx", "invalid_rate_4xx", "p95_latency_ms", "low_confidence_rate")},
             "drift_detected": drift["drift_detected"], "drifted_features": drift["drifted_features"], "drift": drift["features"]}
        windows.append(w)

        def fire(rule: str, value: Any, threshold: Any, severity: str, message: str) -> None:
            alerts.append({"ts": win[-1]["ts"], "window": w["window"], "requests": w["requests"], "rule": rule, "value": value,
                           "threshold": threshold, "severity": severity, "model_version": version, "message": message})

        if s["error_rate_5xx"] > rules["max_error_rate_5xx"]:
            fire("high_error_rate", s["error_rate_5xx"], rules["max_error_rate_5xx"], "critical",
                 f"5xx error rate {s['error_rate_5xx']:.1%} > {rules['max_error_rate_5xx']:.0%}")
        if s["p95_latency_ms"] > rules["max_p95_latency_ms"]:
            fire("high_p95_latency", s["p95_latency_ms"], rules["max_p95_latency_ms"], "warning",
                 f"P95 latency {s['p95_latency_ms']} ms > {rules['max_p95_latency_ms']} ms")
        if s["low_confidence_rate"] > rules["max_low_confidence_rate"]:
            fire("low_confidence_spike", s["low_confidence_rate"], rules["max_low_confidence_rate"], "warning",
                 f"{s['low_confidence_rate']:.0%} of predictions below confidence threshold")
        if drift["drift_detected"]:
            detail = ", ".join(f"{f} PSI={drift['features'][f]['psi']}" for f in drift["drifted_features"])
            fire("input_drift", drift["drifted_features"], drift_cfg["psi_threshold"], "warning", f"Input drift detected: {detail}")
    return windows, alerts


def make_figures(records: list[dict[str, Any]], windows: list[dict], rules: dict[str, Any], version: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    colors = {"normal": "#e8f1fb", "incident": "#fde8e8", "drift": "#fff4dc", "live": "#f3f3f3"}

    # 1. latency timeline
    fig, ax = plt.subplots(figsize=(11, 4.2))
    idx = np.arange(1, len(records) + 1)
    phases = [phase_of(r) for r in records]
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            ax.axvspan(start + 0.5, i + 0.5, color=colors.get(phases[start], "#eee"), zorder=0)
            ax.text((start + i) / 2 + 0.5, 1.0, phases[start], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
            start = i
    st = np.array([r["status"] for r in records])
    lat = np.array([r["latency_ms"] for r in records])
    for mask, c, lbl in [(st < 400, "#2b7bba", "2xx"), ((st >= 400) & (st < 500), "#999999", "4xx invalid"), (st >= 500, "#d62728", "5xx error")]:
        ax.scatter(idx[mask], lat[mask], s=14, c=c, label=lbl, zorder=3)
    ax.axhline(rules["max_p95_latency_ms"], ls="--", c="#d62728", lw=1, label=f"P95 alert threshold ({rules['max_p95_latency_ms']:.0f} ms)")
    ax.set_xlabel("request #")
    ax.set_ylabel("latency (ms)")
    ax.set_title(f"Request latency and status - model v{version}", pad=18)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    paths.append(fig_dir / "latency_timeline.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 2. per-window error rate and p95
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = [f"W{w['window']}\n{'/'.join(w['phases'])}" for w in windows]
    a1.bar(labels, [w["error_rate_5xx"] * 100 for w in windows], color=["#d62728" if w["error_rate_5xx"] > rules["max_error_rate_5xx"] else "#2b7bba" for w in windows])
    a1.axhline(rules["max_error_rate_5xx"] * 100, ls="--", c="k", lw=1)
    a1.set_title("5xx error rate per window (%)")
    a2.bar(labels, [w["p95_latency_ms"] for w in windows], color=["#d62728" if w["p95_latency_ms"] > rules["max_p95_latency_ms"] else "#2b7bba" for w in windows])
    a2.axhline(rules["max_p95_latency_ms"], ls="--", c="k", lw=1)
    a2.set_title("P95 latency per window (ms)")
    fig.tight_layout()
    paths.append(fig_dir / "window_metrics.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 3. drift: reference vs normal vs drift-phase distributions
    profile = read_json(model_dir(version) / "reference_profile.json")
    preds = [r for r in records if r["status"] == 200 and "confidence" in r]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, feat in zip(axes, ["n_tokens", "oov_rate", "confidence"]):
        ref = profile[feat]["values"]
        bins = np.histogram_bin_edges(ref + [r[feat] for r in preds], bins=20)
        ax.hist(ref, bins=bins, density=True, alpha=0.55, label="reference (training)", color="#2b7bba")
        for ph, c in (("normal", "#2ca02c"), ("drift", "#ff7f0e")):
            vals = [r[feat] for r in preds if phase_of(r) == ph]
            if vals:
                ax.hist(vals, bins=bins, density=True, histtype="step", lw=2, label=f"live: {ph}", color=c)
        ax.set_title(feat)
    axes[0].legend(fontsize=8)
    fig.suptitle("Input drift: live traffic vs training reference")
    fig.tight_layout()
    paths.append(fig_dir / "drift_distributions.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)
    return paths


def render_report(log_path: Path, overall: dict, by_phase: dict, windows: list, alerts: list, rules: dict, figures: list[Path]) -> str:
    L = ["# Monitoring report", "", f"Source log: `{log_path.relative_to(ROOT) if log_path.is_relative_to(ROOT) else log_path}`  ",
         f"Every log line holds: `request_id`, `ts`, `path`, `status`, `latency_ms`, `app_version`, `model_version` "
         f"(+ `label`, `confidence`, `n_tokens`, `oov_rate` for predictions; raw text is never logged).", "",
         "## Overall", "", "| Metric | Value |", "|---|---|"]
    for k in ("requests", "status_counts", "success_rate", "error_rate_5xx", "invalid_rate_4xx", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms", "low_confidence_rate", "model_versions"):
        L.append(f"| {k} | {overall[k]} |")
    L += ["", "## By traffic phase", "", "| Phase | Requests | 5xx error rate | 4xx invalid rate | P95 latency (ms) | Low-confidence rate |", "|---|---|---|---|---|---|"]
    for ph, s in by_phase.items():
        L.append(f"| {ph} | {s['requests']} | {s['error_rate_5xx']:.1%} | {s['invalid_rate_4xx']:.1%} | {s['p95_latency_ms']} | {s['low_confidence_rate']:.1%} |")
    L += ["", f"## Rolling windows ({rules['window_size']} requests each)", "",
          f"Thresholds: 5xx > {rules['max_error_rate_5xx']:.0%}, P95 > {rules['max_p95_latency_ms']} ms, low-confidence > {rules['max_low_confidence_rate']:.0%}, "
          f"drift = PSI > {rules['drift']['psi_threshold']} **and** KS p < {rules['drift']['ks_pvalue_threshold']} on the last {rules['drift']['window_size']} requests "
          f"(reference = validation-set profile stored with the model)", "",
          "| Window | Requests | Phase | 5xx rate | P95 ms | Low-conf | Drift sample | Drift | PSI n_tokens | PSI oov_rate | PSI confidence |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in windows:
        psis = [str(w["drift"].get(f, {}).get("psi", "n/a")) for f in ("n_tokens", "oov_rate", "confidence")]
        L.append(f"| W{w['window']} | {w['requests']} | {'/'.join(w['phases'])} | {w['error_rate_5xx']:.1%} | {w['p95_latency_ms']} | {w['low_confidence_rate']:.0%} | {w['drift_requests']} | "
                 f"{'**YES** (' + ', '.join(w['drifted_features']) + ')' if w['drift_detected'] else 'no'} | " + " | ".join(psis) + " |")
    L += ["", f"## Alerts fired ({len(alerts)})", ""]
    if alerts:
        L += ["| Window | Requests | Severity | Rule | Message |", "|---|---|---|---|---|"]
        L += [f"| W{a['window']} | {a['requests']} | {a['severity'].upper()} | `{a['rule']}` | {a['message']} |" for a in alerts]
    else:
        L.append("No alerts.")
    drift_windows = [w for w in windows if w["drift_detected"]]
    if drift_windows:
        w = drift_windows[-1]
        L += ["", f"## Drift detail (window W{w['window']})", "", "| Feature | Reference mean | Live mean | PSI | KS statistic | KS p-value | Drift |", "|---|---|---|---|---|---|---|"]
        for f, d in w["drift"].items():
            if "psi" in d:
                L.append(f"| {f} | {d['reference_mean']} | {d['current_mean']} | {d['psi']} | {d['ks_statistic']} | {d['ks_pvalue']} | {'**YES**' if d['drift'] else 'no'} |")
    L += ["", "## Charts", ""] + [f"![{p.stem}](figures/{p.name})" for p in figures]
    return "\n".join(L) + "\n"


def analyze(log_path: Path) -> dict[str, Any]:
    rules = read_json(CONFIG_DIR / "alerts.json")
    records = [r for r in load_logs(log_path) if r.get("path") == "/predict"]
    if not records:
        raise SystemExit(f"No /predict requests in {log_path}")
    overall = summarize(records)
    by_phase = {ph: summarize([r for r in records if phase_of(r) == ph]) for ph in dict.fromkeys(phase_of(r) for r in records)}
    windows, alerts = evaluate_windows(records, rules)
    version = Counter(r.get("model_version") for r in records).most_common(1)[0][0]
    figures = make_figures(records, windows, rules, version)

    alert_log = log_path.with_name("alerts.jsonl")
    with alert_log.open("w", encoding="utf-8") as fh:
        for a in alerts:
            fh.write(json.dumps(a) + "\n")
    summary = {"log": str(log_path), "overall": overall, "by_phase": by_phase, "windows": windows, "alerts": alerts}
    write_json(OUT_DIR / "summary.json", summary)
    (OUT_DIR / "monitoring_report.md").write_text(render_report(log_path, overall, by_phase, windows, alerts, rules, figures), encoding="utf-8")

    print(f"requests={overall['requests']} error_rate_5xx={overall['error_rate_5xx']:.1%} invalid_rate_4xx={overall['invalid_rate_4xx']:.1%} "
          f"p95_latency_ms={overall['p95_latency_ms']}")
    for ph, s in by_phase.items():
        print(f"  phase {ph:<9} n={s['requests']:>3} 5xx={s['error_rate_5xx']:.1%} p95={s['p95_latency_ms']}ms low_conf={s['low_confidence_rate']:.0%}")
    for a in alerts:
        print(f"ALERT [{a['severity'].upper()}] window W{a['window']} (req {a['requests']}): {a['rule']} - {a['message']}")
    print(f"report: {OUT_DIR / 'monitoring_report.md'}  alerts: {len(alerts)} -> {alert_log.name}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze request logs")
    parser.add_argument("--log", type=Path, default=ROOT / "logs" / "simulation.jsonl")
    args = parser.parse_args()
    analyze(args.log.resolve())


if __name__ == "__main__":
    main()
