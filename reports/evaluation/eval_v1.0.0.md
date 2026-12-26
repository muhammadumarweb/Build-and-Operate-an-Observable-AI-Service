# Evaluation report: model v1.0.0

Golden dataset: `data/golden.jsonl` (30 cases, sha256 `d0d44db4492c`)

## Release gate decision: **PASS**

| Check | Value | Rule | Result |
|---|---|---|---|
| accuracy | 0.9667 | >= 0.85 | PASS |
| macro_f1 | 0.9664 | >= 0.85 | PASS |
| min_class_recall | 0.8333 | >= 0.6 | PASS |
| p95_latency_ms | 0.998 | <= 50.0 | PASS |

## Metrics

| Metric | Value |
|---|---|
| accuracy | 0.9667 |
| macro_f1 | 0.9664 |
| min_class_recall | 0.8333 |
| mean_confidence | 0.8693 |
| p50_latency_ms | 0.612 |
| p95_latency_ms | 0.998 |

## Per-class recall

| Intent | Recall |
|---|---|
| account | 0.8333 |
| billing | 1.0 |
| cancellation | 1.0 |
| shipping | 1.0 |
| technical | 1.0 |

## Accuracy by case type

| Tag | Accuracy |
|---|---|
| ambiguous | 0.0 |
| clean | 1.0 |
| paraphrase | 1.0 |
| short | 1.0 |
| typo | 1.0 |

## Confusion matrix (rows = expected, columns = predicted)

| | account | billing | cancellation | shipping | technical |
|---|---|---|---|---|---|
| **account** | 5 | 0 | 0 | 0 | 1 |
| **billing** | 0 | 6 | 0 | 0 | 0 |
| **cancellation** | 0 | 0 | 6 | 0 | 0 |
| **shipping** | 0 | 0 | 0 | 6 | 0 |
| **technical** | 0 | 0 | 0 | 0 | 6 |

## Misclassified cases (1)

| ID | Text | Expected | Predicted | Confidence |
|---|---|---|---|---|
| G03 | The 2FA code never arrives on my phone | account | technical | 0.4816 |
