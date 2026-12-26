# Release notes

Versioning follows [Semantic Versioning](https://semver.org): `MAJOR.MINOR.PATCH`, with pre-release
suffixes such as `-rc.1` for release candidates. The service version is in [`VERSION`](VERSION).
Model versions are in `configs/model_v*.json`, and [`models/registry.json`](models/registry.json) records
which version is in production plus every deploy, gate, rollback and recovery event.

---

## v1.0.1 (patch, current)

**Production model: v1.0.0 (unchanged)**

### Fixed
- **Drift monitoring false positives.** On normal traffic, the PSI over 30-request windows reached 2.0,
  because empty histogram bins dominate small samples. Drift now:
  - uses a 60-request sliding window, 5 quantile bins and Laplace smoothing
  - flags a feature only when PSI > 0.25 **and** the KS test gives p < 0.01

  Normal traffic no longer looks drifted; the real drift phase is still detected
  (OOV-rate PSI 4.3, KS p ≈ 3e-51).
- The `git_dirty` flag in MLflow now covers only paths that affect the model (code, configs, data,
  dependencies), not generated reports.

### Added
- `scripts/screenshots.py` for evidence capture (live service, MLflow UI, CLI output).
- Full README, release notes, evaluation, release, monitoring and CI reports, and screenshots.

### Verification
- Local CI: 13/13 steps passed ([`reports/ci/ci_local_summary.md`](reports/ci/ci_local_summary.md)).

---

## v1.1.0-rc.1 (release candidate, BLOCKED, not released)

**Candidate model: v1.1.0 "lite"**
- Unigram TF-IDF capped at 80 features + Multinomial Naive Bayes.
- Trained on 30% of the training split.
- Goal: about 10× smaller model (10.8 KB vs 103.9 KB) and faster training.

### Release gate result: **BLOCK**

| Check | v1.1.0 | Threshold | Result |
|---|---|---|---|
| Golden accuracy | 0.833 | ≥ 0.85 | FAIL |
| Golden macro-F1 | 0.832 | ≥ 0.85 | FAIL |
| Min class recall | 0.667 | ≥ 0.60 | pass |
| P95 latency | ~1.5 ms | ≤ 50 ms | pass |
| Accuracy drop vs production (v1.0.0) | 0.133 | ≤ 0.02 | FAIL |
| Smoke predictions after staging | 4/5 | 5/5 | FAIL |

### Rollback
- Production was rolled back automatically from v1.1.0 to v1.0.0 (the last known-good version).
- Every recovery check passed:
  - health 200
  - correct served version
  - 5/5 smoke predictions
  - invalid request → 422
  - no 5xx errors
  - the gate re-run on v1.0.0 passed

Details: [`reports/release/release_v1.1.0.md`](reports/release/release_v1.1.0.md).

**Decision:** do not ship. A future v1.1.0 needs at least 100 features and the full training data to stay
within 2 points of the baseline's golden accuracy.

---

## v1.0.0 (initial release)

**Production model: v1.0.0 baseline**
- Word 1–2-gram TF-IDF + Logistic Regression.
- Trained on 560 synthetic support messages (data version `synthetic-v1.0`).

### Features
- FastAPI service:
  - `/health`, `/version`, `/predict`, `/metrics`
  - request IDs and validation errors as structured 422s
  - JSON request logs with version, status and latency
- MLflow tracking of parameters, metrics, artifacts, and code/data/model versions.
- 30-case golden dataset and a release gate:
  - accuracy, macro-F1, per-class recall
  - P95 latency
  - regression against production
- File-based model registry with promote, automatic rollback and recovery checks.
- Monitoring:
  - traffic simulator
  - error rate and P95 latency
  - alert rules
  - PSI/KS input-drift detection
- pytest suite, GitHub Actions workflow and a local CI runner.

### Release gate result: **PASS**
- Golden accuracy 0.967, macro-F1 0.966, min class recall 0.833, P95 latency ~1.5 ms.
- Details: [`reports/evaluation/eval_v1.0.0.md`](reports/evaluation/eval_v1.0.0.md).
