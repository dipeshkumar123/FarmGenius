"""Train / evaluate the crop recommendation model (offline script).

This is the ONLY supported way to produce ``models/crop_recommendation_model.pkl``.
It trains on the RAW soil-feature table (``dataset/processed/processed_crop_data.csv``)
and stores the fitted ``StandardScaler`` next to the RandomForest, so inference
applies exactly one scaling step (the historical bug was training on
already-standardised data and then scaling twice at inference time).

Usage
-----
    .venv\\Scripts\\python.exe scripts/train_crop_model.py            # train + evaluate + save
    .venv\\Scripts\\python.exe scripts/train_crop_model.py --eval     # evaluate saved artifact only
    .venv\\Scripts\\python.exe scripts/train_crop_model.py --no-save  # train + evaluate, do not write

The script never runs from the API process and never mutates ``dataset/``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = PROJECT_ROOT / "dataset" / "processed" / "processed_crop_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "crop_recommendation_model.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

FEATURES = ["N", "P", "K", "ph", "EC", "S", "Cu", "Fe", "Mn", "Zn", "B"]
TARGET = "label"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_VERSION = "2.0.0"

PARAM_GRID = {
    "n_estimators": [300, 500],
    "max_depth": [None, 20, 30],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", None],
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_raw_dataset() -> pd.DataFrame:
    if not RAW_DATA.exists():
        raise SystemExit(f"raw crop dataset not found: {RAW_DATA}")
    data = pd.read_csv(RAW_DATA)
    missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
    if missing:
        raise SystemExit(f"{RAW_DATA} is missing columns: {missing}")
    if data[FEATURES + [TARGET]].isna().any().any():
        raise SystemExit("raw crop dataset contains NaN values")
    return data


def split_dataset(data: pd.DataFrame):
    """Stratified 80/20 split on the RAW (unscaled) frame."""
    train_idx, test_idx = train_test_split(
        np.arange(len(data)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET].to_numpy(),
    )
    return data.iloc[train_idx].reset_index(drop=True), data.iloc[test_idx].reset_index(drop=True)


def evaluate(model, scaler, test: pd.DataFrame) -> dict:
    x_raw = test[FEATURES].to_numpy(dtype=float)
    y_true = test[TARGET].to_numpy()
    x_scaled = scaler.transform(x_raw)  # exactly ONE scaling step
    predictions = model.predict(x_scaled)
    probabilities = model.predict_proba(x_scaled)
    classes = list(model.classes_)
    labels = np.arange(len(classes))
    y_idx = np.array([classes.index(v) for v in y_true])

    per_class = {}
    for i, name in enumerate(classes):
        mask = y_true == name
        if mask.any():
            per_class[name] = round(float(accuracy_score(y_true[mask], predictions[mask])), 4)

    matrix = confusion_matrix(y_true, predictions, labels=classes)
    top_confusions = []
    for i, true_name in enumerate(classes):
        for j, pred_name in enumerate(classes):
            if i != j and matrix[i, j] > 0:
                top_confusions.append([true_name, pred_name, int(matrix[i, j])])
    top_confusions.sort(key=lambda row: row[2], reverse=True)

    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "top3_accuracy": round(float(top_k_accuracy_score(y_idx, probabilities, k=3, labels=labels)), 4),
        "macro_f1": round(float(f1_score(y_true, predictions, average="macro")), 4),
        "per_class_accuracy": per_class,
        "n_eval": int(len(test)),
        "top_confusions": top_confusions[:10],
    }


def train() -> dict:
    data = load_raw_dataset()
    train_df, test_df = split_dataset(data)
    x_train_raw = train_df[FEATURES].to_numpy(dtype=float)

    scaler = StandardScaler().fit(x_train_raw)  # fit on RAW training rows only
    x_train = scaler.transform(x_train_raw)

    started = time.time()
    search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        PARAM_GRID,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(x_train, train_df[TARGET].to_numpy())
    model = search.best_estimator_
    elapsed = round(time.time() - started, 1)

    metrics = evaluate(model, scaler, test_df)
    metrics.update(
        {
            "cv_best_accuracy": round(float(search.best_score_), 4),
            "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
            "n_train": int(len(train_df)),
            "n_raw_rows": int(len(data)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_seconds": elapsed,
        }
    )

    return {"model": model, "scaler": scaler, "metrics": metrics, "data": data, "test": test_df}


def build_artifact(model, scaler, metrics: dict, data: pd.DataFrame) -> dict:
    classes = [str(c) for c in model.classes_]
    medians = {f: round(float(data[f].median()), 4) for f in FEATURES}
    return {
        "model": model,
        "scaler": scaler,
        "feature_names": list(FEATURES),
        "classes": classes,
        "metrics": metrics,
        "version": MODEL_VERSION,
        "trained_at": _utc_now(),
        # Optional soil features omitted by the caller are imputed with training medians
        # (never an invented 0, which would be out of distribution for EC/Fe/...).
        "feature_defaults": medians,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }


def write_metadata(metrics: dict) -> None:
    metadata = {}
    if METADATA_PATH.exists():
        try:
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}
    metadata["crop"] = {
        "name": "RandomForest crop recommender (StandardScaler + GridSearchCV)",
        "version": MODEL_VERSION,
        "algorithm": "RandomForestClassifier",
        "feature_names": list(FEATURES),
        "n_classes": 15,
        "accuracy": metrics["accuracy"],
        "top3_accuracy": metrics["top3_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "cv_best_accuracy": metrics["cv_best_accuracy"],
        "best_params": metrics["best_params"],
        "evaluated_on": (
            f"stratified {int(round((1 - TEST_SIZE) * 100))}/{int(round(TEST_SIZE * 100))} holdout "
            f"of dataset/processed/processed_crop_data.csv (raw, {metrics['n_raw_rows']} rows)"
        ),
        "n_train": metrics["n_train"],
        "n_eval": metrics["n_eval"],
        "date": _utc_now(),
        "notes": (
            "Trained on raw soil features with a single StandardScaler fit on the training split; "
            "inference scales raw inputs exactly once. Accuracy ceiling is limited by heavy overlap "
            "between the synthetic per-crop soil ranges."
        ),
    }
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def print_report(metrics: dict, source: str) -> None:
    print(f"[{source}] raw rows={metrics.get('n_raw_rows', '?')} train={metrics.get('n_train', '?')} "
          f"eval={metrics['n_eval']}")
    print(f"  holdout top-1 accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"  holdout top-3 accuracy : {metrics['top3_accuracy'] * 100:.2f}%")
    print(f"  macro F1               : {metrics['macro_f1'] * 100:.2f}%")
    if "cv_best_accuracy" in metrics:
        print(f"  5-fold CV best accuracy: {metrics['cv_best_accuracy'] * 100:.2f}%")
        print(f"  best params            : {metrics['best_params']}")
        print(f"  grid search seconds    : {metrics['train_seconds']}s")
    print("  per-class accuracy:")
    for name, acc in metrics["per_class_accuracy"].items():
        print(f"    {name:12s} {acc * 100:6.2f}%")
    if metrics.get("top_confusions"):
        print("  top confusions:")
        for true_name, pred_name, count in metrics["top_confusions"][:8]:
            print(f"    {true_name} -> {pred_name}: {count}")
    target = 0.85
    verdict = "MEETS" if metrics["accuracy"] >= target else "BELOW"
    print(f"  target >= {target * 100:.0f}% top-1: {verdict}")


def run_eval() -> int:
    if not MODEL_PATH.exists():
        print(f"artifact not found: {MODEL_PATH}", file=sys.stderr)
        return 2
    import pickle

    with open(MODEL_PATH, "rb") as handle:
        artifact = pickle.load(handle)
    data = load_raw_dataset()
    _, test_df = split_dataset(data)
    metrics = evaluate(artifact["model"], artifact["scaler"], test_df)
    metrics["n_train"] = len(data) - len(test_df)
    metrics["n_raw_rows"] = len(data)
    print_report(metrics, "eval")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", action="store_true", help="evaluate the saved artifact only")
    parser.add_argument("--no-save", action="store_true", help="train + evaluate without writing artifacts")
    args = parser.parse_args()

    if args.eval:
        return run_eval()

    result = train()
    print_report(result["metrics"], "train")
    if not args.no_save:
        artifact = build_artifact(result["model"], result["scaler"], result["metrics"], result["data"])
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        import pickle

        with open(MODEL_PATH, "wb") as handle:
            pickle.dump(artifact, handle)
        write_metadata(result["metrics"])
        print(f"  saved artifact: {MODEL_PATH}")
        print(f"  saved metadata: {METADATA_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
