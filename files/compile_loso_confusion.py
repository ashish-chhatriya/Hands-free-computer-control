"""Compile pooled out-of-fold direction metrics from evaluate_detected_classifier.py."""
import argparse
import json
import os
import tempfile

import matplotlib
if os.name == "nt":
    try:
        matplotlib.use("TkAgg")
    except ImportError:
        pass
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

CLASSES = ["DOWN", "LEFT", "RIGHT", "UP"]


def compile_results(input_dir, output_dir, model, subjects):
    predictions_path = os.path.join(input_dir, "loso_predictions.csv")
    metrics_path = os.path.join(input_dir, "loso_subject_metrics.csv")
    predictions = pd.read_csv(predictions_path)
    fold_metrics = pd.read_csv(metrics_path)

    expected_subjects = sorted(set(subjects))
    model_predictions = predictions[
        (predictions["evaluation"] == "LOSO") & (predictions["model"] == model)
    ].copy()
    if model_predictions.empty:
        raise ValueError(f"No LOSO predictions found for model {model!r} in {predictions_path}")
    model_folds = fold_metrics[
        (fold_metrics["evaluation"] == "LOSO") & (fold_metrics["model"] == model)
    ]
    actual_folds = set(model_folds["heldout_subject"].astype(str))
    if actual_folds != set(expected_subjects):
        raise ValueError(f"Expected held-out folds {expected_subjects}, found {sorted(actual_folds)}")

    # Only matched, directional forward detections have reference class labels.
    # Unmatched detections remain part of end-to-end evaluation, not this
    # conditional direction-classification confusion matrix.
    scored = model_predictions[
        model_predictions["true_label"].isin(CLASSES)
        & model_predictions["predicted_label"].isin(CLASSES)
    ].copy()
    if scored.empty:
        raise ValueError("No matched directional LOSO predictions are available to compile")
    if set(scored["subject"].astype(str)) != set(expected_subjects):
        raise ValueError("At least one expected subject has no scored held-out predictions")

    y_true = scored["true_label"].astype(str)
    y_pred = scored["predicted_label"].astype(str)
    counts = confusion_matrix(y_true, y_pred, labels=CLASSES)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals != 0)
    accuracy = float(accuracy_score(y_true, y_pred))
    report_dict = classification_report(y_true, y_pred, labels=CLASSES,
                                        target_names=CLASSES, output_dict=True,
                                        zero_division=0)
    report_rows = []
    for label in CLASSES:
        report_rows.append({"class": label, "precision": report_dict[label]["precision"],
                            "recall": report_dict[label]["recall"], "f1_score": report_dict[label]["f1-score"],
                            "support": int(report_dict[label]["support"])})
    for label in ("macro avg", "weighted avg"):
        report_rows.append({"class": label, "precision": report_dict[label]["precision"],
                            "recall": report_dict[label]["recall"], "f1_score": report_dict[label]["f1-score"],
                            "support": int(report_dict[label]["support"])})
    report_rows.append({"class": "accuracy", "precision": np.nan, "recall": np.nan,
                        "f1_score": accuracy, "support": len(scored)})
    report = pd.DataFrame(report_rows)

    subject_rows = []
    for subject in expected_subjects:
        subset = scored[scored["subject"].astype(str) == subject]
        subject_rows.append({"subject": subject, "n_evaluated_samples": int(len(subset)),
                             "accuracy": float(accuracy_score(subset["true_label"], subset["predicted_label"]))
                             if len(subset) else np.nan})
    subject_metrics = pd.DataFrame(subject_rows)
    if int(counts.sum()) != len(scored):
        raise AssertionError("Confusion-matrix total does not equal pooled sample count")
    if int(subject_metrics["n_evaluated_samples"].sum()) != len(scored):
        raise AssertionError("Per-subject sample counts do not equal pooled sample count")
    if not np.isclose(accuracy, np.trace(counts) / counts.sum()):
        raise AssertionError("Reported accuracy does not match the confusion-matrix diagonal")

    os.makedirs(output_dir, exist_ok=True)
    report.to_csv(os.path.join(output_dir, "classification_report.csv"), index=False)
    subject_metrics.to_csv(os.path.join(output_dir, "per_subject_metrics.csv"), index=False)
    figure_path = os.path.join(output_dir, "confusion_matrix.png")
    figure, figure_path = _plot_matrix(counts, normalized * 100, CLASSES, figure_path)

    summary = {
        "evaluation": "pooled leave-one-subject-out (LOSO), Extra Trees direction classification",
        "model": model,
        "class_order": CLASSES,
        "subjects": expected_subjects,
        "heldout_folds": sorted(actual_folds),
        "n_evaluated_samples": int(len(scored)),
        "overall_accuracy": accuracy,
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "confusion_matrix_counts": counts.tolist(),
        "confusion_matrix_normalized_percent_by_actual_class": (normalized * 100).tolist(),
        "per_subject_metrics": subject_rows,
        "methodology": {
            "prediction_unit": "detected and paired forward EOG events matched one-to-one to a directional ControlSignal reference phase",
            "labels": "TargetGA direction labels attached offline to reference forward phases; ground truth is used to align and score, not to produce the EOG event features or classifier predictions",
            "event_detection": "continuous EOG-only detector with fixed 5.0 signal-units/sample high trigger and 2.0 signal-units/sample resting threshold for all subjects; first-ten-marker threshold calibration bypassed",
            "validation": "one subject held out per fold; scaler and classifier fitted only on examples from the other subjects",
            "preprocessing": "deterministic EOG-only filtering and derivatives; no subject-fitted preprocessing parameters",
            "scope": "conditional direction-classification metrics on matched detected forward events; not end-to-end detection, pairing, and classification accuracy",
            "excluded_from_confusion_matrix": "unmatched or non-directional detections, which do not have one of the four reference direction labels",
        },
        "source_files": {"predictions": os.path.abspath(predictions_path),
                         "fold_metrics": os.path.abspath(metrics_path)},
    }
    with open(os.path.join(output_dir, "compiled_loso_results.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return summary, counts, scored, figure, figure_path


def _plot_matrix(counts, percentages, labels, output_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(counts, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Number of events")
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels,
           xlabel="Predicted direction", ylabel="Actual direction",
           title="Pooled LOSO Confusion Matrix\nCounts and row-normalized percentages")
    threshold = np.max(counts) / 2 if np.size(counts) else 0
    for row in range(counts.shape[0]):
        for col in range(counts.shape[1]):
            ax.text(col, row, f"{counts[row, col]}\n({percentages[row, col]:.1f}%)",
                    ha="center", va="center",
                    color="white" if counts[row, col] > threshold else "black")
    fig.tight_layout()
    descriptor, temporary_path = tempfile.mkstemp(
        prefix="confusion_matrix_", suffix=".png", dir=os.path.dirname(output_path)
    )
    os.close(descriptor)
    fig.savefig(temporary_path, dpi=160)
    try:
        os.replace(temporary_path, output_path)
    except OSError:
        # Windows may refuse to replace an image currently open in a viewer.
        output_path = os.path.join(
            os.path.dirname(output_path), f"confusion_matrix_{os.getpid()}.png"
        )
        os.replace(temporary_path, output_path)
        print(f"[WARN] Existing image was in use; saved updated figure as {output_path}")
    return fig, output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True,
                        help="directory containing LOSO CSV outputs from evaluate_detected_classifier.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="ExtraTrees")
    parser.add_argument("--data-path", required=True,
                        help="dataset root; each subject folder containing EOG.mat is included")
    parser.add_argument("--no-open", action="store_true",
                        help="save the figure without opening it in the default image viewer")
    args = parser.parse_args(argv)
    subjects = sorted(folder for folder in os.listdir(args.data_path)
                      if os.path.isfile(os.path.join(args.data_path, folder, "EOG.mat")))
    if not subjects:
        raise ValueError(f"No subject folders containing EOG.mat found in {args.data_path}")
    summary, counts, scored, figure, figure_path = compile_results(
        args.input_dir, args.output_dir, args.model, subjects
    )
    print(f"Model: {summary['model']}; subjects: {', '.join(summary['subjects'])}")
    print(f"Samples: {len(scored)}; accuracy: {summary['overall_accuracy']:.4f}; "
          f"macro-F1: {summary['macro_f1']:.4f}; weighted-F1: {summary['weighted_f1']:.4f}")
    print(f"Confusion matrix class order: {', '.join(CLASSES)}")
    print(counts)
    print(f"[SAVED] {args.output_dir}")
    if not args.no_open:
        print(f"[DISPLAYING] {figure_path} — close the plot window to finish")
        try:
            window = getattr(figure.canvas.manager, "window", None)
            if window is not None:
                window.deiconify()
                window.lift()
                window.attributes("-topmost", True)
                window.focus_force()
                window.after(1200, lambda: window.attributes("-topmost", False))
            plt.show(block=True)
        except (ImportError, RuntimeError) as exc:
            print(f"[WARN] Matplotlib window unavailable ({exc}); opening saved image instead.")
            if os.name == "nt":
                os.startfile(os.path.abspath(figure_path))
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
