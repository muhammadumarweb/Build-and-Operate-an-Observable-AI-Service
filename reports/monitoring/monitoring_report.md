# Monitoring report

Source log: `logs\simulation.jsonl`  
Every log line holds: `request_id`, `ts`, `path`, `status`, `latency_ms`, `app_version`, `model_version` (+ `label`, `confidence`, `n_tokens`, `oov_rate` for predictions; raw text is never logged).

## Overall

| Metric | Value |
|---|---|
| requests | 150 |
| status_counts | {'200': 135, '422': 8, '500': 7} |
| success_rate | 0.9 |
| error_rate_5xx | 0.0467 |
| invalid_rate_4xx | 0.0533 |
| p50_latency_ms | 2.49 |
| p95_latency_ms | 331.41 |
| p99_latency_ms | 385.91 |
| low_confidence_rate | 0.0741 |
| model_versions | {'1.0.0': 150} |

## By traffic phase

| Phase | Requests | 5xx error rate | 4xx invalid rate | P95 latency (ms) | Low-confidence rate |
|---|---|---|---|---|---|
| normal | 60 | 0.0% | 10.0% | 3.15 | 0.0% |
| incident | 30 | 23.3% | 0.0% | 386.78 | 0.0% |
| drift | 60 | 0.0% | 3.3% | 5.66 | 17.2% |

## Rolling windows (30 requests each)

Thresholds: 5xx > 5%, P95 > 200.0 ms, low-confidence > 30%, drift = PSI > 0.25 **and** KS p < 0.01 on the last 60 requests (reference = validation-set profile stored with the model)

| Window | Requests | Phase | 5xx rate | P95 ms | Low-conf | Drift sample | Drift | PSI n_tokens | PSI oov_rate | PSI confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| W1 | 1-30 | normal | 0.0% | 3.16 | 0% | 1-30 | no | 0.7255 | 0.0454 | 0.2154 |
| W2 | 31-60 | normal | 0.0% | 2.81 | 0% | 1-60 | no | 0.499 | 0.0558 | 0.1786 |
| W3 | 61-90 | incident | 23.3% | 386.78 | 0% | 31-90 | no | 0.1692 | 0.0391 | 0.2171 |
| W4 | 91-120 | drift | 0.0% | 2.59 | 17% | 61-120 | **YES** (oov_rate, confidence) | 0.3513 | 0.8288 | 1.0284 |
| W5 | 121-150 | drift | 0.0% | 12.16 | 17% | 91-150 | **YES** (n_tokens, oov_rate, confidence) | 0.7603 | 4.3408 | 3.6526 |

## Alerts fired (4)

| Window | Requests | Severity | Rule | Message |
|---|---|---|---|---|
| W3 | 61-90 | CRITICAL | `high_error_rate` | 5xx error rate 23.3% > 5% |
| W3 | 61-90 | WARNING | `high_p95_latency` | P95 latency 386.78 ms > 200.0 ms |
| W4 | 91-120 | WARNING | `input_drift` | Input drift detected: oov_rate PSI=0.8288, confidence PSI=1.0284 |
| W5 | 121-150 | WARNING | `input_drift` | Input drift detected: n_tokens PSI=0.7603, oov_rate PSI=4.3408, confidence PSI=3.6526 |

## Drift detail (window W5)

| Feature | Reference mean | Live mean | PSI | KS statistic | KS p-value | Drift |
|---|---|---|---|---|---|---|
| n_tokens | 10.4571 | 14.4655 | 0.7603 | 0.3138 | 0.000434 | **YES** |
| oov_rate | 0.0791 | 0.6832 | 4.3408 | 1.0 | 3.19e-51 | **YES** |
| confidence | 0.9427 | 0.657 | 3.6526 | 0.9143 | 6.5e-38 | **YES** |

## Charts

![latency_timeline](figures/latency_timeline.png)
![window_metrics](figures/window_metrics.png)
![drift_distributions](figures/drift_distributions.png)
