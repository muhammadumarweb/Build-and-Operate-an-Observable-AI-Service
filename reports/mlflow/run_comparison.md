# MLflow run comparison

Experiment: `support-intent-classifier`  |  tracking URI: `sqlite:///<repo>/mlflow.db`

Latest run of each model version. Code version = `git_sha`, data version = `data_version` + `data_sha256`, model/prompt version = `model_version` + full config logged as params.

| Field | v1.0.0 (baseline) | v1.1.0 (candidate) |
|---|---|---|
| run_id | 176ca071e9cb | 4e0132171901 |
| run_name | v1.0.0-baseline | v1.1.0-candidate |
| tag: model_version | 1.0.0 | 1.1.0 |
| tag: role | baseline | candidate |
| tag: offline_gate | PASS | BLOCK |
| tag: git_sha | 4fb6acff6b4e | 4fb6acff6b4e |
| tag: data_version | synthetic-v1.0 | synthetic-v1.0 |
| tag: data_sha256 | 34f71ed7c309 | 34f71ed7c309 |
| tag: golden_sha256 | d0d44db4492c | d0d44db4492c |
| param: model_type | tfidf_logreg | tfidf_nb |
| param: training_fraction | 1.0 | 0.3 |
| param: n_train | 560 | 168 |
| param: vectorizer.ngram_range | [1, 2] | [1, 1] |
| param: vectorizer.max_features | 5000 | 80 |
| param: vectorizer.min_df | 1 | 2 |
| param: classifier.C | 10.0 | - |
| param: classifier.alpha | - | 1.0 |
| param: seed | 42 | 42 |
| metric: val_accuracy | 1.0 | 0.8643 |
| metric: val_macro_f1 | 1.0 | 0.8624 |
| metric: golden_accuracy | 0.9667 | 0.8333 |
| metric: golden_macro_f1 | 0.9664 | 0.8319 |
| metric: golden_min_class_recall | 0.8333 | 0.6667 |
| metric: golden_mean_confidence | 0.8693 | 0.4883 |
| metric: golden_p95_latency_ms | 1.502 | 1.54 |
| metric: model_size_kb | 103.9 | 10.8 |
| metric: train_time_s | 0.0357 | 0.0067 |
| metric: gate_passed | 1.0 | 0.0 |

## Delta (v1.1.0 (candidate) minus v1.0.0 (baseline))

| Metric | v1.0.0 (baseline) | v1.1.0 (candidate) | Delta |
|---|---|---|---|
| val_accuracy | 1.0 | 0.8643 | -0.1357 |
| val_macro_f1 | 1.0 | 0.8624 | -0.1376 |
| golden_accuracy | 0.9667 | 0.8333 | -0.1334 |
| golden_macro_f1 | 0.9664 | 0.8319 | -0.1345 |
| golden_min_class_recall | 0.8333 | 0.6667 | -0.1666 |
| golden_mean_confidence | 0.8693 | 0.4883 | -0.3810 |
| golden_p95_latency_ms | 1.502 | 1.54 | +0.0380 |
| model_size_kb | 103.9 | 10.8 | -93.1000 |
| train_time_s | 0.0357 | 0.0067 | -0.0290 |
| gate_passed | 1.0 | 0.0 | -1.0000 |

Open the MLflow UI to explore runs, artifacts and charts:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
