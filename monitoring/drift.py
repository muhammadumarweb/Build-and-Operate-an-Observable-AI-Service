"""Input drift detection: Population Stability Index (PSI) + Kolmogorov-Smirnov test.

At training time we store a *reference profile* (per-request input statistics
on the validation set). In production the same statistics are logged for every
/predict call, and we compare the live window against the reference.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.stats import ks_2samp

SMOOTHING = 0.5  # Laplace smoothing: avoids log(0) and over-reaction to empty bins in small windows


def bin_edges(reference: Iterable[float], n_bins: int = 5) -> list[float]:
    ref = np.asarray(list(reference), dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:  # constant feature
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges.tolist()


def psi(reference: Iterable[float], current: Iterable[float], n_bins: int = 5) -> float:
    """PSI over quantile bins of the reference distribution."""
    ref = np.asarray(list(reference), dtype=float)
    cur = np.asarray(list(current), dtype=float)
    edges = bin_edges(ref, n_bins)
    ref_cnt = np.histogram(ref, bins=edges)[0]
    cur_cnt = np.histogram(cur, bins=edges)[0]
    k = len(ref_cnt)
    ref_pct = (ref_cnt + SMOOTHING) / (ref_cnt.sum() + SMOOTHING * k)
    cur_pct = (cur_cnt + SMOOTHING) / (cur_cnt.sum() + SMOOTHING * k)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def build_reference_profile(samples: dict[str, list[float]]) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for name, values in samples.items():
        arr = np.asarray(values, dtype=float)
        profile[name] = {
            "values": [round(float(v), 4) for v in arr],
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
        }
    return profile


def detect_drift(profile: dict[str, Any], current: dict[str, list[float]], psi_threshold: float = 0.25,
                 ks_pvalue_threshold: float = 0.01, min_samples: int = 20, n_bins: int = 5) -> dict[str, Any]:
    """Per-feature PSI / KS results and an overall drift flag.

    A feature drifts only when BOTH tests agree (PSI above threshold AND KS p-value
    below threshold): PSI measures how big the shift is, KS whether it is statistically
    real, which keeps false alarms low on small windows."""
    features = {}
    for name, ref in profile.items():
        values = [v for v in current.get(name, []) if v is not None]
        if len(values) < min_samples:
            features[name] = {"status": "insufficient_data", "n": len(values)}
            continue
        score = psi(ref["values"], values, n_bins)
        ks = ks_2samp(ref["values"], values)
        drifted = score > psi_threshold and ks.pvalue < ks_pvalue_threshold
        features[name] = {
            "n": len(values),
            "reference_mean": ref["mean"],
            "current_mean": round(float(np.mean(values)), 4),
            "psi": round(score, 4),
            "ks_statistic": round(float(ks.statistic), 4),
            "ks_pvalue": float(f"{ks.pvalue:.3g}"),
            "drift": bool(drifted),
        }
    drifted = [n for n, f in features.items() if f.get("drift")]
    return {"drift_detected": bool(drifted), "drifted_features": drifted, "features": features}
