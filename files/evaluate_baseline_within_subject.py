"""Grouped-trial within-subject evaluation of the existing RF and SVM baseline.

Run from files/ after reproducing the baseline:
    python evaluate_baseline_within_subject.py

Each fold holds complete trial groups out. Transforms are fitted inside each
training fold. This evaluates the existing ControlSignal-labelled event set;
it does not evaluate the independent v2/v3 detectors.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS
from src.ml_model import build_random_forest, build_svm


BASELINE_DIR = os.path.join("results", "baseline")
OUTPUT_DIR = os.path.join("results", "classifier_comparison", "within_subject_grouped")
CLASSES = ["DOWN", "LEFT", "RIGHT", "UP"]
MODELS = {"RandomForest": build_random_forest, "SVM": build_svm}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    features = pd.read_csv(os.path.join(BASELINE_DIR, "feature_dataset.csv"))
    labels = pd.read_csv(os.path.join(BASELINE_DIR, "forward_event_target_matching.csv"))
    features = features[features["event_type"] == "FORWARD"].copy()
    labels = labels[["subject", "trial_id", "direction_label"]]
    data = features.merge(labels, on=["subject", "trial_id"], validate="one_to_one")
    data = data[data["direction_label"].isin(CLASSES)].copy()
    # Control events occur as forward, return, blink for each trial.
    data["trial_group"] = (data["trial_id"] // 3).astype(int)
    rows, confusion_rows = [], []
    for subject, subset in data.groupby("subject", sort=True):
        if subset["trial_group"].nunique() < 5:
            raise ValueError(f"{subject}: fewer than five independent trial groups")
        x = subset[FEATURE_COLUMNS].to_numpy(dtype=float)
        y = subset["direction_label"].to_numpy()
        groups = subset["trial_group"].to_numpy()
        for model_name, builder in MODELS.items():
            pred = np.empty_like(y, dtype=object)
            splitter = GroupKFold(n_splits=5)
            for train_idx, test_idx in splitter.split(x, y, groups):
                model = make_pipeline(StandardScaler(), builder())
                model.fit(x[train_idx], y[train_idx])
                pred[test_idx] = model.predict(x[test_idx])
            rows.append({
                "subject": subject, "model": model_name,
                "n_trials": len(y), "n_groups": len(np.unique(groups)), "n_folds": 5,
                "accuracy": accuracy_score(y, pred),
                "precision_macro": precision_score(y, pred, labels=CLASSES,
                                                    average="macro", zero_division=0),
                "recall_macro": recall_score(y, pred, labels=CLASSES,
                                              average="macro", zero_division=0),
                "f1_macro": f1_score(y, pred, labels=CLASSES,
                                     average="macro", zero_division=0),
            })
            cm = confusion_matrix(y, pred, labels=CLASSES)
            for i, true_class in enumerate(CLASSES):
                for j, predicted_class in enumerate(CLASSES):
                    confusion_rows.append({
                        "subject": subject, "model": model_name,
                        "true": true_class, "predicted": predicted_class,
                        "count": int(cm[i, j]),
                    })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(OUTPUT_DIR, "subject_metrics.csv"), index=False)
    pd.DataFrame(confusion_rows).to_csv(os.path.join(OUTPUT_DIR, "confusion_matrices.csv"), index=False)
    summary = (metrics.groupby("model", as_index=False)
               .agg(mean_subject_accuracy=("accuracy", "mean"),
                    mean_subject_macro_f1=("f1_macro", "mean"),
                    mean_subject_macro_precision=("precision_macro", "mean"),
                    mean_subject_macro_recall=("recall_macro", "mean"),
                    total_trials=("n_trials", "sum")))
    summary.to_csv(os.path.join(OUTPUT_DIR, "model_summary.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "config.json"), "w", encoding="utf-8") as stream:
        json.dump({
            "models": {"RandomForest": {"n_estimators": 200, "random_state": 42},
                       "SVM": {"kernel": "rbf", "C": 1.0, "gamma": "scale"}},
            "features": FEATURE_COLUMNS,
            "split": "5-fold GroupKFold within each subject; trial_id // 3 keeps each trial together",
            "scaler": "StandardScaler fitted on training fold only",
            "labels": "TargetGA labels from the verified original ControlSignal-based event mapping",
            "warning": "Not an independent-detector evaluation.",
        }, stream, indent=2)
    print(summary.to_string(index=False))
    print("[SAVED]", OUTPUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
