"""Train a model version from its config and track the run in MLflow.

    python -m pipeline.train --version 1.0.0
    python -m pipeline.train --version 1.1.0
    python -m pipeline.train --version 1.0.0 --no-mlflow   # used by tests

Each run logs: parameters (full config), metrics (validation + golden set),
artifacts (model, metadata, reference profile, evaluation report, confusion
matrix plot) and tags recording the code version (git SHA), data version
(SHA-256 of train.csv and golden.jsonl) and model version.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from app.registry import load_model, model_dir
from app.settings import APP_VERSION, DATA_DIR, mlflow_tracking_uri
from monitoring.drift import build_reference_profile
from pipeline.common import git_info, load_model_config, sha256_file, write_json
from pipeline.evaluate import GOLDEN_PATH, evaluate_model, load_gate_config, render_markdown, run_gate
from pipeline.generate_data import DATA_VERSION

EXPERIMENT = "support-intent-classifier"
TRAIN_PATH = DATA_DIR / "train.csv"


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    vec = cfg["vectorizer"]
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(vec["ngram_range"]), min_df=vec["min_df"], max_features=vec["max_features"],
        sublinear_tf=vec.get("sublinear_tf", True), lowercase=True,
    )
    if cfg["model_type"] == "tfidf_logreg":
        clf = LogisticRegression(C=cfg["classifier"]["C"], max_iter=cfg["classifier"]["max_iter"], random_state=cfg["seed"])
    elif cfg["model_type"] == "tfidf_nb":
        clf = MultinomialNB(alpha=cfg["classifier"]["alpha"])
    else:
        raise ValueError(f"unknown model_type {cfg['model_type']}")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif k not in ("description",):
            out[key] = v
    return out


def train(version: str, use_mlflow: bool = True) -> dict[str, Any]:
    cfg = load_model_config(version)
    df = pd.read_csv(TRAIN_PATH)
    train_df, val_df = train_test_split(df, test_size=cfg["validation_fraction"], stratify=df["label"], random_state=cfg["seed"])
    if cfg["training_fraction"] < 1.0:
        train_df, _ = train_test_split(train_df, train_size=cfg["training_fraction"], stratify=train_df["label"], random_state=cfg["seed"])

    pipe = build_pipeline(cfg)
    t0 = time.perf_counter()
    pipe.fit(train_df["text"], train_df["label"])
    train_time = time.perf_counter() - t0

    val_pred = pipe.predict(val_df["text"])
    git = git_info()
    out_dir = model_dir(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / "model.joblib")

    metadata = {
        "model_version": version,
        "role": cfg["role"],
        "description": cfg["description"],
        "model_type": cfg["model_type"],
        "config": cfg,
        "app_version": APP_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git,
        "data_version": DATA_VERSION,
        "data_sha256": sha256_file(TRAIN_PATH),
        "golden_sha256": sha256_file(GOLDEN_PATH),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "val_accuracy": round(float(accuracy_score(val_df["label"], val_pred)), 4),
        "val_macro_f1": round(float(f1_score(val_df["label"], val_pred, average="macro")), 4),
        "model_size_kb": round((out_dir / "model.joblib").stat().st_size / 1024, 1),
        "train_time_s": round(train_time, 4),
    }
    write_json(out_dir / "metadata.json", metadata)

    # Reference profile for drift monitoring: input stats on the validation set
    model = load_model(version)
    preds = [model.predict(t) for t in val_df["text"]]
    profile = build_reference_profile({
        "n_tokens": [p.n_tokens for p in preds],
        "oov_rate": [p.oov_rate for p in preds],
        "confidence": [p.confidence for p in preds],
    })
    write_json(out_dir / "reference_profile.json", profile)

    golden = evaluate_model(model)
    gate = run_gate(golden, load_gate_config())
    metadata["golden"] = {k: golden[k] for k in ("accuracy", "macro_f1", "min_class_recall", "p95_latency_ms", "mean_confidence")}
    metadata["offline_gate"] = gate["decision"]
    write_json(out_dir / "metadata.json", metadata)

    if use_mlflow:
        metadata["mlflow_run_id"] = log_to_mlflow(cfg, metadata, golden, gate, val_df["label"], val_pred, out_dir)
        write_json(out_dir / "metadata.json", metadata)
    return metadata


def log_to_mlflow(cfg, metadata, golden, gate, y_val, val_pred, out_dir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    from sklearn.metrics import ConfusionMatrixDisplay

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"v{cfg['version']}-{cfg['role']}") as run:
        mlflow.log_params({**flatten(cfg), "n_train": metadata["n_train"], "n_val": metadata["n_val"]})
        mlflow.set_tags({
            "model_version": cfg["version"],
            "role": cfg["role"],
            "app_version": metadata["app_version"],
            "git_sha": metadata["git_sha"],
            "git_branch": metadata["git_branch"],
            "git_dirty": str(metadata["git_dirty"]),
            "data_version": metadata["data_version"],
            "data_sha256": metadata["data_sha256"],
            "golden_sha256": metadata["golden_sha256"],
            "offline_gate": gate["decision"],
            "mlflow.note.content": cfg["description"],
        })
        mlflow.log_metrics({
            "val_accuracy": metadata["val_accuracy"],
            "val_macro_f1": metadata["val_macro_f1"],
            "golden_accuracy": golden["accuracy"],
            "golden_macro_f1": golden["macro_f1"],
            "golden_min_class_recall": golden["min_class_recall"],
            "golden_mean_confidence": golden["mean_confidence"],
            "golden_p95_latency_ms": golden["p95_latency_ms"],
            "train_time_s": metadata["train_time_s"],
            "model_size_kb": metadata["model_size_kb"],
            "gate_passed": 1.0 if gate["passed"] else 0.0,
        })
        mlflow.log_artifacts(str(out_dir), artifact_path="model")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "golden_eval.md").write_text(render_markdown(golden, gate), encoding="utf-8")
            (tmp / "classification_report.txt").write_text(classification_report(y_val, val_pred), encoding="utf-8")
            cm = golden["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay(confusion_matrix=__import__("numpy").array(cm["matrix"]), display_labels=cm["labels"]).plot(ax=ax, colorbar=False, xticks_rotation=30)
            ax.set_title(f"Golden set confusion matrix - v{cfg['version']}")
            fig.tight_layout()
            fig.savefig(tmp / "confusion_matrix.png", dpi=120)
            plt.close(fig)
            mlflow.log_artifacts(str(tmp), artifact_path="evaluation")
        mlflow.log_artifact(str(TRAIN_PATH), artifact_path="data")
        mlflow.log_artifact(str(GOLDEN_PATH), artifact_path="data")
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a model version")
    parser.add_argument("--version", required=True)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    meta = train(args.version, use_mlflow=not args.no_mlflow)
    print(f"trained v{args.version} ({meta['model_type']}): val_accuracy={meta['val_accuracy']} "
          f"golden_accuracy={meta['golden']['accuracy']} golden_macro_f1={meta['golden']['macro_f1']} "
          f"offline_gate={meta['offline_gate']} size={meta['model_size_kb']}KB run_id={meta.get('mlflow_run_id', '-')}")


if __name__ == "__main__":
    main()
