# Observable AI Service: Support Ticket Intent Classifier

**PSEB AI Engineering Bootcamp, Module 9: MLOps & LLMOps practical assignment**

A FastAPI service that reads a customer-support message and returns its **intent**
(`account`, `billing`, `cancellation`, `shipping`, `technical`). Around the model there is a
small but complete MLOps loop:

* MLflow experiment tracking
* a golden-set **release gate**
* structured request logging with **alerts** and **input-drift detection**
* semantic versioning with a model registry, **automatic rollback** and recovery checks
* pytest and a CI pipeline that runs on GitHub Actions or locally

All data is **synthetic** (generated with a fixed seed). The models are local scikit-learn
models, so no API keys or secrets are needed.

---

## Where each assignment item is

| # | Requirement | Implementation | Evidence |
|---|---|---|---|
| 01 | FastAPI service, health check, AI endpoint, valid/invalid handling, baseline + candidate | [`app/main.py`](app/main.py), [`app/schemas.py`](app/schemas.py), [`configs/model_v1.0.0.json`](configs/model_v1.0.0.json) (baseline), [`configs/model_v1.1.0.json`](configs/model_v1.1.0.json) (candidate) | [`tests/test_api.py`](tests/test_api.py), screenshots 01–04 |
| 02 | MLflow: ≥2 runs, params/metrics/artifacts, code/data/model versions, run comparison | [`pipeline/train.py`](pipeline/train.py), [`pipeline/compare_runs.py`](pipeline/compare_runs.py) | [`reports/mlflow/run_comparison.md`](reports/mlflow/run_comparison.md), screenshots 05–07 |
| 03 | Golden dataset ≥20 cases, correctness + quality metric, thresholds, gate blocks a failing candidate | [`data/golden.jsonl`](data/golden.jsonl) (30 cases), [`configs/gate.json`](configs/gate.json), [`pipeline/evaluate.py`](pipeline/evaluate.py) | [`reports/evaluation/`](reports/evaluation/), screenshot 09 |
| 04 | Logs with request ID, version, status, latency; ≥30 requests; error rate and P95; alert; input drift | [`app/observability.py`](app/observability.py), [`monitoring/`](monitoring/), [`configs/alerts.json`](configs/alerts.json) | [`reports/monitoring/monitoring_report.md`](reports/monitoring/monitoring_report.md), [`logs/`](logs/), screenshot 11 |
| 05 | Git and semver, pytest, CI workflow, failed gate, rollback, recovery checks | [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`scripts/ci_local.py`](scripts/ci_local.py), [`pipeline/release.py`](pipeline/release.py), git tags | [`reports/ci/`](reports/ci/), [`reports/release/`](reports/release/), screenshots 08, 10, 12 |
| 06 | Code, requirements, dataset, tests, reports, screenshots, release notes, README | this repository | [`RELEASE_NOTES.md`](RELEASE_NOTES.md), [`docs/screenshots/`](docs/screenshots/) |

---

## Quick start (reproduce everything)

Requires **Python 3.11** and Git. Tested on Windows 11 and Ubuntu (GitHub Actions).

```bash
git clone <this-repo-url> && cd <repo-folder>
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

# Run the whole pipeline: tests -> train both versions (MLflow) -> compare -> gates ->
# failed promotion + rollback -> recovery checks -> traffic simulation -> alerts and drift
python scripts/ci_local.py
```

This regenerates every report under `reports/` and `logs/` and prints a pass/fail table.
Expect "PASS (failed as expected)" on the two candidate steps: there, the gate is *supposed*
to block the candidate.

### Run the service

```bash
python -m pipeline.train --version 1.0.0      # only needed once (model binaries are not committed)
uvicorn app.main:app --port 8000              # serves the registry's production version
# Interactive API docs: http://127.0.0.1:8000/docs
```

```bash
curl -s localhost:8000/health
curl -s localhost:8000/version
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "I was charged twice for my subscription"}'
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": ""}'   # 422
curl -s localhost:8000/metrics
```

To serve the candidate instead: `MODEL_VERSION=1.1.0 uvicorn app.main:app --port 8001`
(PowerShell: `$env:MODEL_VERSION="1.1.0"; uvicorn app.main:app --port 8001`). Train it first with `python -m pipeline.train --version 1.1.0`.

### Individual commands

| Task | Command |
|---|---|
| Regenerate the synthetic training data | `python -m pipeline.generate_data` |
| Train a version and log it to MLflow | `python -m pipeline.train --version 1.0.0` |
| Compare MLflow runs | `python -m pipeline.compare_runs` |
| MLflow UI | `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000` |
| Evaluate and gate a version | `python -m pipeline.evaluate --version 1.1.0 --gate` |
| Promote (gate, then auto-rollback if blocked) | `python -m pipeline.release promote 1.1.0` |
| Manual rollback to last known-good | `python -m pipeline.release rollback` |
| Recovery / health checks | `python -m pipeline.release recovery-check` |
| Registry status and history | `python -m pipeline.release status` |
| Simulate 150 requests | `python -m monitoring.simulate` (add `--base-url http://127.0.0.1:8000` for a live server) |
| Analyze logs: metrics, alerts, drift | `python -m monitoring.analyze` (add `--log logs/requests.jsonl` for live logs) |
| Tests | `python -m pytest -v` |
| Regenerate screenshots | `pip install -r requirements-dev.txt && python scripts/screenshots.py` (uses the installed Chrome or Edge) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline
      G[generate_data.py<br/>seed=42] --> D[(data/train.csv)]
      D --> T[train.py]
      C[configs/model_vX.json] --> T
      T -->|params, metrics, artifacts,<br/>git sha, data sha| M[(MLflow)]
      T --> A[models/X/<br/>model + metadata +<br/>reference profile]
      GD[(data/golden.jsonl<br/>30 cases)] --> E[evaluate.py<br/>release gate]
      A --> E
    end
    subgraph Release
      E --> R{release.py promote}
      R -->|PASS| P[registry: production = X]
      R -->|BLOCK| RB[rollback to last_known_good<br/>+ recovery checks]
    end
    subgraph Online
      P --> S[FastAPI service]
      S -->|JSON line per request| L[(logs/*.jsonl)]
      L --> MA[analyze.py<br/>error rate, P95,<br/>alerts, PSI/KS drift]
    end
```

### API

| Endpoint | Description |
|---|---|
| `GET /health` | `200 {"status": "ok", "model_loaded": true, "model_version": ...}`, or `503` if no model is loaded |
| `GET /version` | App version, model version, model type, training time, git SHA and data SHA-256 of the served model |
| `POST /predict` | `{"text": "..."}` → `{request_id, label, confidence, low_confidence, probabilities, model_version, latency_ms}` |
| `GET /metrics` | Live rolling window: 5xx error rate, 4xx invalid rate, P50/P95 latency |

Request validation (all return **422** with `{"error": "validation_error", "details": [...], "request_id": ...}`):
missing `text`, wrong type, unknown fields, malformed JSON, blank text, text shorter than 3 characters,
text with no letters, and text longer than 2000 characters. Unexpected errors return **500**
`internal_error` without a stack trace. Every response carries `X-Request-ID` (taken from the client if it
sends one) and `X-Model-Version` headers.

### Model versions

| | **v1.0.0: baseline** (production) | **v1.1.0: candidate** ("lite") |
|---|---|---|
| Model | word 1–2-gram TF-IDF + Logistic Regression (C=10) | unigram TF-IDF capped at 80 features + Multinomial Naive Bayes |
| Training data | 100% of the training split (560 rows) | 30% of the training split (168 rows) |
| Motivation | strong, simple baseline | ~10× smaller model, ~5× faster training |
| Golden accuracy / macro-F1 | **0.967 / 0.966** | **0.833 / 0.832** |
| Gate | **PASS** | **BLOCK** |

The candidate looks acceptable on its own validation split (0.86), but the fixed golden set and the
"no regression vs production" rule catch the quality drop. That is the reason for having a release gate.

---

## 02 MLflow tracking and reproducibility

Each `pipeline.train` call creates one MLflow run (experiment `support-intent-classifier`, local SQLite store `mlflow.db`):

* **Parameters:** the full model config (model type, n-gram range, max features, C/alpha, seed, training fraction) plus `n_train`/`n_val`.
* **Metrics:** validation accuracy and macro-F1; golden accuracy, macro-F1, min class recall, mean confidence and P95 latency; model size; training time; `gate_passed`.
* **Artifacts:** the model binary, `metadata.json`, the drift `reference_profile.json`, the golden evaluation report, a confusion-matrix PNG, a classification report, and the exact training and golden data files.
* **Version tags:**
  * code: `git_sha`, `git_branch`, `git_dirty`
  * data: `data_version`, `data_sha256` of `train.csv`, `golden_sha256`
  * model: `model_version`, `role`, `app_version`

The comparison is in [`reports/mlflow/run_comparison.md`](reports/mlflow/run_comparison.md) (all runs: [`runs.csv`](reports/mlflow/runs.csv)).

Reproducibility:
* the data generator is seeded, and CI regenerates `train.csv` and fails if it differs from the committed file (`git diff --exit-code`)
* model training uses fixed seeds
* dependencies are pinned in `requirements.txt`
* `mlflow.db`, `mlruns/` and `*.joblib` are git-ignored because `ci_local.py` rebuilds them in about a minute

## 03 Evaluation and release gate

The golden dataset is [`data/golden.jsonl`](data/golden.jsonl): **30 hand-written cases**, 6 per intent. Each case is
tagged `clean`, `paraphrase`, `short`, `typo` or `ambiguous`. A test checks that no golden case appears in
the training data (no leakage).

| Gate check ([`configs/gate.json`](configs/gate.json)) | Threshold | Why |
|---|---|---|
| **Correctness:** accuracy | ≥ 0.85 | overall correctness |
| **Quality:** macro-F1 | ≥ 0.85 | balanced quality across intents (a model that ignores one intent fails) |
| min per-class recall | ≥ 0.60 | no intent may be badly served |
| P95 inference latency | ≤ 50 ms | performance budget |
| accuracy drop vs production | ≤ 0.02 | no regression against the known-good model |

Reports: [`eval_v1.0.0.md`](reports/evaluation/eval_v1.0.0.md) (PASS) and [`eval_v1.1.0.md`](reports/evaluation/eval_v1.1.0.md)
(**BLOCK**: accuracy 0.833, macro-F1 0.832, accuracy drop 0.133). `python -m pipeline.evaluate --gate` exits with
code 1 when the gate blocks, which fails CI.

## 04 Monitoring, alerts and drift

The service writes one JSON line per request: `ts`, `request_id`, `method`, `path`, `status`, `latency_ms`,
`app_version`, `model_version`. Predictions also log `label`, `confidence`, `low_confidence`, `n_tokens`, `n_chars`
and `oov_rate`. **Raw customer text is never logged**; only statistics about the text are kept.

[`monitoring/simulate.py`](monitoring/simulate.py) sends **150 requests** in three phases.
Alert rules are in [`configs/alerts.json`](configs/alerts.json) and are evaluated every 30 requests.

| Phase | Requests | What happens | 5xx rate | P95 latency | Alerts |
|---|---|---|---|---|---|
| normal | 60 | realistic traffic, ~10% invalid requests (422) | 0% | ~4 ms | none |
| incident | 30 | fault injection: +250 ms latency, 20% injected 500s | 23% | ~390 ms | **`high_error_rate` (critical), `high_p95_latency`** |
| drift | 60 | Roman-Urdu, new-product and long multi-issue messages | 0% | ~4 ms | **`input_drift`** (×2 windows) |

**Drift detection.** At training time each model stores a reference profile: token count,
out-of-vocabulary rate and prediction confidence on its validation set. Live traffic (the last 60 requests)
is compared to that profile with:

* the **Population Stability Index** (5 quantile bins, Laplace-smoothed)
* a **two-sample Kolmogorov–Smirnov test**

A feature counts as drifted only when **both agree** (PSI > 0.25 **and** KS p < 0.01). This avoids false alarms
on small windows. For example, normal traffic shows a moderate PSI on token length because golden messages
are shorter than the training messages, but the KS test correctly finds that shift insignificant.

In the drift phase, the OOV rate rises from 0.08 to 0.68 and mean confidence falls from 0.94 to 0.66,
so the drift alert fires.

Full numbers and charts: [`reports/monitoring/monitoring_report.md`](reports/monitoring/monitoring_report.md).
Fired alerts: [`logs/alerts.jsonl`](logs/alerts.jsonl). Raw request log: [`logs/simulation.jsonl`](logs/simulation.jsonl).

![latency](reports/monitoring/figures/latency_timeline.png)
![drift](reports/monitoring/figures/drift_distributions.png)

## 05 CI/CD, versioning and rollback

**Semantic versioning.** Git tags mark releases (`git tag -n`):

| Tag | Meaning |
|---|---|
| `v1.0.0` | baseline model released to production |
| `v1.1.0-rc.1` | release candidate with the lite model; **blocked** by the gate and never released as v1.1.0 |
| `v1.0.1` | patch release: drift-detection fix, evidence, documentation (production model stays 1.0.0) |

The service version is in [`VERSION`](VERSION). Model versions are the `configs/model_v*.json` files and the
[`models/registry.json`](models/registry.json) production pointer. That file also keeps the full deploy,
gate, rollback and recovery history.

**CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push, PR and tag:

1. install pinned dependencies
2. check the data is reproducible
3. run pytest
4. train both versions and compare them in MLflow
5. gate the production model (must pass)
6. promote the candidate, which must be **blocked and rolled back**
7. run recovery checks
8. run the monitoring simulation and analysis
9. upload reports as build artifacts

[`scripts/ci_local.py`](scripts/ci_local.py) runs the same steps locally. Latest run:
[`reports/ci/ci_local_summary.md`](reports/ci/ci_local_summary.md) (13/13 steps passed); full log: [`ci_local_run.log`](reports/ci/ci_local_run.log).

**Promotion, failed gate, rollback, recovery** ([`pipeline/release.py`](pipeline/release.py)):

1. `promote 1.1.0` stages the candidate (`registry.production = 1.1.0`).
2. Post-deploy smoke checks run against the service serving the candidate.
3. The release gate runs; here it **BLOCKS** the candidate.
4. Automatic **rollback**: `production` returns to `last_known_good = 1.0.0`.
5. **Recovery checks** pass on v1.0.0:
   * `/health` returns 200
   * the served version is the expected one
   * `/version` metadata is present
   * 5/5 smoke predictions are correct
   * an invalid request returns 422
   * there are no 5xx errors
   * the gate re-run passes

Report: [`reports/release/release_v1.1.0.md`](reports/release/release_v1.1.0.md).
A manual rollback is also available (`python -m pipeline.release rollback`). To roll back **code**,
check out or revert to a known-good tag (`git checkout v1.0.0`).

**Tests** (41 tests, [`tests/`](tests/)) cover:

* API: valid and invalid requests, request-ID propagation, log fields, fault handling, 503 when no model is loaded
* data: determinism and golden-set integrity, including the no-leakage check
* the gate: the baseline passes, the candidate is blocked, the threshold logic
* monitoring: P95 and error rate, PSI and KS, an end-to-end simulation that fires the expected alerts
* release: failed gate → rollback, manual rollback, recovery checks

The tests run against a temporary model directory, so they never modify committed evidence.

## 06 Evidence index

| Screenshot | Shows |
|---|---|
| [01_swagger_ui](docs/screenshots/01_swagger_ui.png) | Live service, OpenAPI docs |
| [02_health](docs/screenshots/02_health.png) / [03_version](docs/screenshots/03_version.png) / [04_metrics](docs/screenshots/04_metrics.png) | Health check, version lineage, live metrics |
| [05_mlflow_runs](docs/screenshots/05_mlflow_runs.png) | MLflow experiment with baseline and candidate runs |
| [06_mlflow_compare](docs/screenshots/06_mlflow_compare.png), [06b params](docs/screenshots/06b_params_mlflow_compare.png), [06c metrics](docs/screenshots/06c_metrics_mlflow_compare.png), [06d tags](docs/screenshots/06d_tags_mlflow_compare.png) | MLflow run comparison: parameters, metrics, version tags |
| [07_mlflow_run_detail](docs/screenshots/07_mlflow_run_detail.png) / [07b artifacts](docs/screenshots/07b_mlflow_artifacts.png) | One run's details and logged artifacts |
| [08_pytest](docs/screenshots/08_pytest.png) | Test suite passing |
| [09_gate_blocks_candidate](docs/screenshots/09_gate_blocks_candidate.png) | Release gate BLOCK for v1.1.0 |
| [10_promote_rollback_recovery](docs/screenshots/10_promote_rollback_recovery.png) | Failed promotion → rollback → recovery SUCCESS |
| [11_monitoring_alerts](docs/screenshots/11_monitoring_alerts.png) | Error rate, P95, alerts and drift output |
| [12_local_ci_summary](docs/screenshots/12_local_ci_summary.png) | Local CI run, all steps passing |

## Repository layout

```
app/            FastAPI service: main.py, schemas.py, registry.py (model registry and loader),
                observability.py (JSON logger, rolling metrics, fault injection), settings.py
pipeline/       generate_data.py, train.py (MLflow), evaluate.py (golden set + gate),
                compare_runs.py, release.py (promote / rollback / recovery), common.py
monitoring/     simulate.py (traffic), analyze.py (metrics, alerts, charts), drift.py (PSI + KS)
configs/        model_v1.0.0.json, model_v1.1.0.json, gate.json, alerts.json
data/           train.csv (synthetic, 700 rows), golden.jsonl (30 cases)
models/         registry.json, plus per-version metadata.json and reference_profile.json
tests/          pytest suite
scripts/        ci_local.py, screenshots.py
reports/        evaluation/, release/, mlflow/, monitoring/, ci/  (generated evidence)
logs/           simulation.jsonl, simulation_manifest.json, alerts.jsonl
docs/           screenshots/
```

## Limitations and next steps

* The models are small classical NLP models on synthetic data. The MLOps loop (tracking, gate, monitoring,
  rollback) would stay the same for an LLM: a prompt version would replace the model config, and an
  LLM-judge or exact-match score would replace accuracy.
* The registry is a JSON file. In a team setting the MLflow Model Registry or a deployment platform would
  hold the production pointer.
* Alerts are written to `logs/alerts.jsonl` and the console. A real deployment would send them to Slack,
  PagerDuty or a Prometheus Alertmanager.
* Docker and cloud deployment were optional for this assignment and are not included.
