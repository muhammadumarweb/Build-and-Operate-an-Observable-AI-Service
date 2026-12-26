# Evaluation report: model v1.1.0

Golden dataset: `data/golden.jsonl` (30 cases, sha256 `d0d44db4492c`)

## Release gate decision: **BLOCK**

| Check | Value | Rule | Result |
|---|---|---|---|
| accuracy | 0.8333 | >= 0.85 | **FAIL** |
| macro_f1 | 0.8319 | >= 0.85 | **FAIL** |
| min_class_recall | 0.6667 | >= 0.6 | PASS |
| p95_latency_ms | 1.308 | <= 50.0 | PASS |
| accuracy_drop_vs_production(1.0.0) | 0.1334 | <= 0.02 | **FAIL** |

## Metrics

| Metric | Value |
|---|---|
| accuracy | 0.8333 |
| macro_f1 | 0.8319 |
| min_class_recall | 0.6667 |
| mean_confidence | 0.4883 |
| p50_latency_ms | 0.78 |
| p95_latency_ms | 1.308 |

## Per-class recall

| Intent | Recall |
|---|---|
| account | 0.6667 |
| billing | 0.6667 |
| cancellation | 1.0 |
| shipping | 0.8333 |
| technical | 1.0 |

## Accuracy by case type

| Tag | Accuracy |
|---|---|
| ambiguous | 0.0 |
| clean | 0.875 |
| paraphrase | 0.8571 |
| short | 0.75 |
| typo | 1.0 |

## Confusion matrix (rows = expected, columns = predicted)

| | account | billing | cancellation | shipping | technical |
|---|---|---|---|---|---|
| **account** | 4 | 1 | 0 | 0 | 1 |
| **billing** | 0 | 4 | 2 | 0 | 0 |
| **cancellation** | 0 | 0 | 6 | 0 | 0 |
| **shipping** | 0 | 0 | 1 | 5 | 0 |
| **technical** | 0 | 0 | 0 | 0 | 6 |

## Misclassified cases (5)

| ID | Text | Expected | Predicted | Confidence |
|---|---|---|---|---|
| G02 | Locked out of my account after entering the wrong password several times | account | billing | 0.3598 |
| G03 | The 2FA code never arrives on my phone | account | technical | 0.4586 |
| G07 | You charged my card two times this month for the same plan | billing | cancellation | 0.4329 |
| G09 | Please email me the invoice for my annual plan | billing | cancellation | 0.3763 |
| G23 | Do you ship to Islamabad? | shipping | cancellation | 0.355 |
