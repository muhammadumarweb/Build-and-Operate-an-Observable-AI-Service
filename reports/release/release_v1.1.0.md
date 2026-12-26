# Release attempt: v1.1.0

- Started: 2026-12-24T19:37:45+00:00  |  Finished: 2026-12-24T19:37:46+00:00
- Previous production: `1.0.0`  |  Last known-good: `1.0.0`
- **Outcome: BLOCKED_AND_ROLLED_BACK**

## 1. Post-deploy smoke checks (candidate staged)

| Check | Result | Detail |
|---|---|---|
| health endpoint returns 200 | PASS | status=200 body={'status': 'ok', 'model_loaded': True, 'model_version': '1.1.0', 'app_version': '1.0.1'} |
| serving expected model version | PASS | expected=1.1.0 served=1.1.0 |
| version endpoint reports metadata | PASS | model_type=tfidf_nb git_sha=4fb6acff6b |
| smoke predictions (1 golden case per intent) | **FAIL** | 4/5 correct |
| invalid request rejected with 422 | PASS | status=422 |
| no server errors during checks | PASS | error_rate_5xx=0.0 |

## 2. Release gate: **BLOCK**

| Check | Value | Rule | Result |
|---|---|---|---|
| accuracy | 0.8333 | >= 0.85 | **FAIL** |
| macro_f1 | 0.8319 | >= 0.85 | **FAIL** |
| min_class_recall | 0.6667 | >= 0.6 | PASS |
| p95_latency_ms | 1.308 | <= 50.0 | PASS |
| accuracy_drop_vs_production(1.0.0) | 0.1334 | <= 0.02 | **FAIL** |

Full evaluation: [`reports/evaluation/eval_v1.1.0.md`](../evaluation/eval_v1.1.0.md)

## 3. Automatic rollback

Production pointer moved `1.1.0` -> `1.0.0` (reason: release gate blocked v1.1.0).

## 4. Recovery checks on v1.0.0: **SUCCESS**

| Check | Result | Detail |
|---|---|---|
| health endpoint returns 200 | PASS | status=200 body={'status': 'ok', 'model_loaded': True, 'model_version': '1.0.0', 'app_version': '1.0.1'} |
| serving expected model version | PASS | expected=1.0.0 served=1.0.0 |
| version endpoint reports metadata | PASS | model_type=tfidf_logreg git_sha=4fb6acff6b |
| smoke predictions (1 golden case per intent) | PASS | 5/5 correct |
| invalid request rejected with 422 | PASS | status=422 |
| no server errors during checks | PASS | error_rate_5xx=0.0 |
| release gate re-run on v1.0.0 | PASS | accuracy=0.9667 macro_f1=0.9664 decision=PASS |
