"""Compare the latest MLflow run of each model version side by side.

    python -m pipeline.compare_runs
    -> reports/mlflow/run_comparison.md and runs.csv
"""
from __future__ import annotations

from typing import Any

import mlflow
import pandas as pd

from app.settings import REPORTS_DIR, mlflow_tracking_uri
from pipeline.train import EXPERIMENT

PARAMS = ["model_type", "training_fraction", "n_train", "vectorizer.ngram_range", "vectorizer.max_features", "vectorizer.min_df", "classifier.C", "classifier.alpha", "seed"]
METRICS = ["val_accuracy", "val_macro_f1", "golden_accuracy", "golden_macro_f1", "golden_min_class_recall", "golden_mean_confidence", "golden_p95_latency_ms", "model_size_kb", "train_time_s", "gate_passed"]
TAGS = ["model_version", "role", "offline_gate", "git_sha", "data_version", "data_sha256", "golden_sha256"]


def latest_runs() -> pd.DataFrame:
    mlflow.set_tracking_uri(mlflow_tracking_uri())
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time DESC"])
    if runs.empty:
        raise SystemExit("No MLflow runs found. Train first: python -m pipeline.train --version 1.0.0")
    return runs.drop_duplicates(subset=["tags.model_version"], keep="first").sort_values("tags.model_version")


def build_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows: dict[str, dict[str, Any]] = {}
    for _, r in runs.iterrows():
        col = f"v{r['tags.model_version']} ({r['tags.role']})"
        row: dict[str, Any] = {"run_id": r["run_id"][:12], "run_name": r["tags.mlflow.runName"]}
        for t in TAGS:
            v = r.get(f"tags.{t}")
            row[f"tag: {t}"] = (v[:12] if isinstance(v, str) and t.endswith(("sha", "sha256")) else v)
        for p in PARAMS:
            row[f"param: {p}"] = r.get(f"params.{p}")
        for m in METRICS:
            v = r.get(f"metrics.{m}")
            row[f"metric: {m}"] = None if pd.isna(v) else round(float(v), 4)
        rows[col] = row
    return pd.DataFrame(rows)


def main() -> None:
    runs = latest_runs()
    table = build_table(runs).fillna("-")
    out = REPORTS_DIR / "mlflow"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    cols = list(table.columns)
    deltas = []
    if len(cols) == 2:
        for m in METRICS:
            a, b = table.loc[f"metric: {m}", cols[0]], table.loc[f"metric: {m}", cols[1]]
            if isinstance(a, float) and isinstance(b, float):
                deltas.append(f"| {m} | {a} | {b} | {b - a:+.4f} |")
    md = ["# MLflow run comparison", "", f"Experiment: `{EXPERIMENT}`  |  tracking URI: `{mlflow_tracking_uri().split('///')[0]}///<repo>/mlflow.db`", "",
          "Latest run of each model version. Code version = `git_sha`, data version = `data_version` + `data_sha256`, "
          "model/prompt version = `model_version` + full config logged as params.", "",
          "| Field | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    md += [f"| {idx} | " + " | ".join(str(v) for v in row) + " |" for idx, row in table.iterrows()]
    if deltas:
        md += ["", f"## Delta ({cols[1]} minus {cols[0]})", "", "| Metric | " + cols[0] + " | " + cols[1] + " | Delta |", "|---|---|---|---|"] + deltas
    md += ["", "Open the MLflow UI to explore runs, artifacts and charts:", "", "```bash", "mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000", "```"]
    (out / "run_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(table.to_string())
    print(f"\nreport: {out / 'run_comparison.md'}")


if __name__ == "__main__":
    main()
