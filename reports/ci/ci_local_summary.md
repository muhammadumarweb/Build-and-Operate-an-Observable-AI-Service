# Local CI run

Run at 2026-12-24T19:38:10+00:00 - overall: **SUCCESS**

| # | Step | Command | Exit code | Result | Time (s) |
|---|---|---|---|---|---|
| 1 | Regenerate training data (deterministic) | `python.exe -m pipeline.generate_data` | 0 | PASS | 0.1 |
| 2 | Verify training data unchanged (data version) | `git diff --exit-code --stat data/train.csv` | 0 | PASS | 0.0 |
| 3 | Unit + integration tests (pytest) | `python.exe -m pytest -v --junitxml=reports/ci/junit.xml` | 0 | PASS | 17.8 |
| 4 | Train baseline v1.0.0 (MLflow run) | `python.exe -m pipeline.train --version 1.0.0` | 0 | PASS | 11.3 |
| 5 | Train candidate v1.1.0 (MLflow run) | `python.exe -m pipeline.train --version 1.1.0` | 0 | PASS | 7.9 |
| 6 | Compare MLflow runs | `python.exe -m pipeline.compare_runs` | 0 | PASS | 5.6 |
| 7 | Release gate: production v1.0.0 (must PASS) | `python.exe -m pipeline.evaluate --version 1.0.0 --gate` | 0 | PASS | 2.2 |
| 8 | Release gate: candidate v1.1.0 (expected BLOCK) | `python.exe -m pipeline.evaluate --version 1.1.0 --gate` | 1 | PASS (failed as expected) | 2.5 |
| 9 | Promote candidate v1.1.0 -> gate fails -> auto rollback | `python.exe -m pipeline.release promote 1.1.0` | 1 | PASS (failed as expected) | 3.2 |
| 10 | Recovery checks on production | `python.exe -m pipeline.release recovery-check` | 0 | PASS | 4.1 |
| 11 | Registry status | `python.exe -m pipeline.release status` | 0 | PASS | 3.2 |
| 12 | Simulate 150 requests (normal / incident / drift) | `python.exe -m monitoring.simulate` | 0 | PASS | 13.2 |
| 13 | Analyze logs: error rate, P95, alerts, drift | `python.exe -m monitoring.analyze` | 0 | PASS | 3.3 |

Full output: [`ci_local_run.log`](ci_local_run.log)
