"""Evaluate an Extra Trees command-confidence gate with nested development.

Thresholds are chosen from grouped-trial predictions of the five development
subjects in each LOSO fold, then measured only on that held-out subject.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


THRESHOLDS = np.round(np.arange(0.25, 1.00, 0.05), 2)
TARGET_VALIDATION_PRECISION = 0.95


def counts_at_threshold(frame, threshold):
    accepted = frame[frame["predicted_class_probability"] >= threshold]
    n_predictions = len(frame)
    n_reference = int(frame["n_reference_directional_forward"].iloc[0]) if n_predictions else 0
    tp = int(accepted["correct_command"].sum())
    fp = len(accepted) - tp
    fn = n_reference - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accepted": len(accepted), "predictions": n_predictions, "references": n_reference,
            "correct": tp, "precision": precision, "recall": recall, "f1": f1,
            "coverage": len(accepted) / n_predictions if n_predictions else 0.0}


def aggregate_gates(frame):
    rows = []
    for threshold in THRESHOLDS:
        totals = {key: 0 for key in ("accepted", "predictions", "references", "correct")}
        fold_scores = []
        for _, fold in frame.groupby(["subject", "fold"], sort=False):
            score = counts_at_threshold(fold, threshold)
            for key in totals:
                totals[key] += score[key]
            fold_scores.append(score)
        tp = totals["correct"]
        fp = totals["accepted"] - tp
        fn = totals["references"] - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": threshold, "accepted_commands": totals["accepted"],
                     "predicted_candidates": totals["predictions"], "reference_targets": totals["references"],
                     "correct_commands": tp, "precision": precision, "recall": recall, "f1": f1,
                     "coverage": totals["accepted"] / totals["predictions"] if totals["predictions"] else 0.0,
                     "mean_fold_precision": np.mean([x["precision"] for x in fold_scores]),
                     "mean_fold_recall": np.mean([x["recall"] for x in fold_scores]),
                     "mean_fold_f1": np.mean([x["f1"] for x in fold_scores])})
    return pd.DataFrame(rows)


def calibration_diagnostics(frame):
    valid = frame[np.isfinite(frame["predicted_class_probability"])].copy()
    if valid.empty:
        return {"n_predictions": 0, "brier_score": None, "ece_10_bins": None}
    p = np.clip(valid["predicted_class_probability"].to_numpy(dtype=float), 0, 1)
    y = valid["correct_command"].to_numpy(dtype=float)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for bin_id in range(10):
        mask = bins == bin_id
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return {"n_predictions": int(len(valid)), "brier_score": float(np.mean((p - y) ** 2)),
            "ece_10_bins": float(ece), "mean_probability": float(p.mean()),
            "observed_command_accuracy": float(y.mean())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", default=os.path.join("results", "final_evaluation", "detected_classifier_rest2_peak"))
    parser.add_argument("--output-dir", default=os.path.join("results", "final_evaluation", "confidence_gate"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    within = pd.read_csv(os.path.join(args.evaluation_dir, "within_subject_predictions.csv"))
    loso = pd.read_csv(os.path.join(args.evaluation_dir, "loso_predictions.csv"))
    model_name = "ExtraTrees"
    within = within[within["model"] == model_name]
    loso = loso[loso["model"] == model_name]
    if within.empty or loso.empty:
        raise ValueError("No ExtraTrees out-of-fold confidence predictions found")

    grouped_table = aggregate_gates(within)
    grouped_table.to_csv(os.path.join(args.output_dir, "grouped_risk_coverage.csv"), index=False)
    diagnostics = calibration_diagnostics(within)

    nested_rows = []
    for heldout in sorted(loso["subject"].unique()):
        development = within[within["subject"] != heldout]
        dev_scores = aggregate_gates(development)
        eligible = dev_scores[dev_scores["precision"] >= TARGET_VALIDATION_PRECISION]
        if len(eligible):
            selected_row = eligible.sort_values(
                ["coverage", "recall", "threshold"], ascending=[False, False, True]
            ).iloc[0]
        else:
            selected_row = dev_scores.sort_values(
                ["precision", "f1", "threshold"], ascending=[False, False, False]
            ).iloc[0]
        threshold = float(selected_row["threshold"])
        test = loso[loso["subject"] == heldout]
        test_score = counts_at_threshold(test, threshold)
        nested_rows.append({"heldout_subject": heldout,
                            "threshold_selected_on_other_subjects": threshold,
                            "development_f1_at_selected_threshold": float(selected_row["f1"]),
                            "accepted_commands": test_score["accepted"],
                            "predicted_candidates": test_score["predictions"],
                            "reference_targets": test_score["references"],
                            "correct_commands": test_score["correct"],
                            "precision": test_score["precision"],
                            "recall": test_score["recall"], "f1": test_score["f1"],
                            "coverage": test_score["coverage"]})
    nested = pd.DataFrame(nested_rows)
    nested.to_csv(os.path.join(args.output_dir, "nested_loso_gated_metrics.csv"), index=False)
    summary = {"model": model_name,
               "thresholds_explored": THRESHOLDS.tolist(),
               "target_validation_precision": TARGET_VALIDATION_PRECISION,
               "threshold_selection": "For each LOSO subject, choose the threshold with highest coverage on the other five subjects' grouped-trial predictions that reaches target precision; use best development precision if none qualifies.",
               "nested_loso_mean_precision": float(nested["precision"].mean()),
               "nested_loso_mean_recall": float(nested["recall"].mean()),
               "nested_loso_mean_f1": float(nested["f1"].mean()),
               "nested_loso_mean_coverage": float(nested["coverage"].mean()),
               "grouped_trial_probability_diagnostics": diagnostics,
               "warning": "ExtraTrees probabilities are not calibrated by this analysis; thresholds are a validation gate only and commands remain disabled."}
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(nested.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
