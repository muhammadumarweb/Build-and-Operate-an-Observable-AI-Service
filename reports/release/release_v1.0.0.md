# Release attempt: v1.0.0

- Started: 2026-12-24T19:22:35+00:00  |  Finished: 2026-12-24T19:22:36+00:00
- Previous production: `None`  |  Last known-good: `None`
- **Outcome: PROMOTED**

## 1. Post-deploy smoke checks (candidate staged)

| Check | Result | Detail |
|---|---|---|
| health endpoint returns 200 | PASS | status=200 body={'status': 'ok', 'model_loaded': True, 'model_version': '1.0.0', 'app_version': '1.0.0'} |
| serving expected model version | PASS | expected=1.0.0 served=1.0.0 |
| version endpoint reports metadata | PASS | model_type=tfidf_logreg git_sha=a875b34d09 |
| smoke predictions (1 golden case per intent) | PASS | 5/5 correct |
| invalid request rejected with 422 | PASS | status=422 |
| no server errors during checks | PASS | error_rate_5xx=0.0 |

## 2. Release gate: **PASS**

| Check | Value | Rule | Result |
|---|---|---|---|
| accuracy | 0.9667 | >= 0.85 | PASS |
| macro_f1 | 0.9664 | >= 0.85 | PASS |
| min_class_recall | 0.8333 | >= 0.6 | PASS |
| p95_latency_ms | 1.678 | <= 50.0 | PASS |

Full evaluation: [`reports/evaluation/eval_v1.0.0.md`](../evaluation/eval_v1.0.0.md)
