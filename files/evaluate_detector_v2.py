"""Evaluate the continuous v2 detector against ControlSignal offline.

Calibration uses the first ten reference saccade runs. Evaluation excludes all
samples through the end of that calibration interval. Event matches require
at least one shared sample; Hungarian assignment maximizes match count first,
then temporal IoU, so each prediction/reference can be used only once.

Run from files/:
    python evaluate_detector_v2.py --data-path ../DATASET
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.data_loader import SUBJECTS, load_subject
from src.preprocessing_v2 import preprocess_subject
from src.segmentation_v2 import detect_velocity_events, find_control_runs
from calibrate_velocity_thresholds import calibrate_subject_threshold

FS = 256
CALIBRATION_MOVEMENTS = 10
MIN_EVENT_IOU = 0.10
MATCH_RULE = ("one-to-one Hungarian assignment; interval IoU >= 0.10; "
              "maximize match count, then IoU")


def match_intervals(predicted, reference, min_iou=MIN_EVENT_IOU):
    """Return {predicted_index: reference_index} using one-to-one overlap matching."""
    if not predicted or not reference:
        return {}
    score = np.zeros((len(predicted), len(reference)), dtype=float)
    for i, pred in enumerate(predicted):
        for j, ref in enumerate(reference):
            overlap = max(0, min(pred["end_sample"], ref["end_sample"])
                          - max(pred["start_sample"], ref["start_sample"]))
            if overlap:
                union = max(pred["end_sample"], ref["end_sample"]) - min(
                    pred["start_sample"], ref["start_sample"]
                )
                iou = overlap / union if union else 0.0
                if iou >= min_iou:
                    score[i, j] = 1.0 + iou
    rows, cols = linear_sum_assignment(score, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if score[i, j] > 0}


def metric_counts(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def annotate_reference_pairs(runs):
    """Attach trial-pair ids to forward/return runs using their sequence only."""
    out = []
    pair_index = -1
    open_pair = None
    for start, end, code in runs:
        pair_id = None
        if code == 1:
            pair_index += 1
            pair_id = pair_index
            open_pair = pair_id
        elif code == 2 and open_pair is not None:
            pair_id = open_pair
            open_pair = None
        out.append({"start_sample": start, "end_sample": end, "event_code": code,
                    "pair_id": pair_id})
    return out


def make_diagnostic_plot(subject, signal_data, references, predictions, path,
                         start_sample, duration_seconds=12):
    end_sample = min(len(signal_data["horizontal_eog_proc"]),
                     start_sample + int(FS * duration_seconds))
    start_sample = max(0, start_sample)
    t = np.arange(start_sample, end_sample) / FS
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    channels = [signal_data["horizontal_eog_proc"], signal_data["vertical_eog_proc"],
                signal_data["velocity_magnitude"]]
    labels = ["Horizontal EOG (baseline corrected)",
              "Vertical EOG (baseline corrected)", "Velocity magnitude (units/sample)"]
    for ax, values, label in zip(axes, channels, labels):
        ax.plot(t, values[start_sample:end_sample], linewidth=0.8, color="#243b53")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        for ref in references:
            if max(ref["start_sample"], start_sample) >= min(ref["end_sample"], end_sample):
                continue
            color = {1: "#e45756", 2: "#4c78a8", 3: "#b8b8b8"}.get(ref["event_code"], "#b8b8b8")
            ax.axvspan(max(ref["start_sample"], start_sample) / FS,
                       min(ref["end_sample"], end_sample) / FS,
                       color=color, alpha=0.16, linewidth=0)
        for pred in predictions:
            if start_sample <= pred["start_sample"] < end_sample:
                ax.axvline(pred["start_sample"] / FS, color="#f28e2b", linestyle="--", alpha=0.8)
            if start_sample < pred["end_sample"] <= end_sample:
                ax.axvline(pred["end_sample"] / FS, color="#f28e2b", linestyle=":", alpha=0.8)
    axes[-1].set_xlabel("Time (seconds)")
    axes[0].set_title(f"{subject}: reference intervals shaded; orange lines are predicted boundaries")
    axes[0].legend(handles=[
        Patch(facecolor="#e45756", alpha=0.3, label="Reference forward"),
        Patch(facecolor="#4c78a8", alpha=0.3, label="Reference return"),
        Patch(facecolor="#b8b8b8", alpha=0.3, label="Reference blink"),
        Line2D([0], [0], color="#f28e2b", linestyle="--", label="Predicted start"),
        Line2D([0], [0], color="#f28e2b", linestyle=":", label="Predicted end"),
    ], loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_subject(subject, data_path, percentile=95.0, detector_options=None):
    loaded = load_subject(subject, data_path)
    # Calibrate on marker windows, but give the detector only EOG and its
    # allowed subject threshold. Ground-truth arrays stay in the evaluator.
    calibration_data = {
        "subject": subject,
        "horizontal_eog": loaded["horizontal_eog"],
        "vertical_eog": loaded["vertical_eog"],
        "ControlSignal": loaded["ControlSignal"],
    }
    preprocess_subject(calibration_data, fs=FS)
    calibration = calibrate_subject_threshold(
        calibration_data, fs=FS, first_movements=CALIBRATION_MOVEMENTS, percentile=percentile
    )
    # The calibrator uses the first N movement runs, so use their actual final
    # sample as the development-only exclusion boundary.
    movement_runs = [(s, e, c) for s, e, c in find_control_runs(loaded["ControlSignal"])
                     if c in (1, 2)][:CALIBRATION_MOVEMENTS]
    calibration_end = movement_runs[-1][1]

    detector_data = {
        "subject": subject,
        "horizontal_eog": loaded["horizontal_eog"],
        "vertical_eog": loaded["vertical_eog"],
        "velocity_trigger_threshold": calibration["threshold"],
    }
    preprocess_subject(detector_data, fs=FS)
    predictions_all = detect_velocity_events(
        detector_data, fs=FS, **(detector_options or {})
    )
    predictions = [e for e in predictions_all if e["start_sample"] >= calibration_end]

    references_all = annotate_reference_pairs(find_control_runs(loaded["ControlSignal"]))
    references = [r for r in references_all
                  if r["event_code"] in (1, 2) and r["start_sample"] >= calibration_end]
    mapping = match_intervals(predictions, references)
    tp, fp, fn = len(mapping), len(predictions) - len(mapping), len(references) - len(mapping)
    precision, recall, f1 = metric_counts(tp, fp, fn)

    onset_errors, offset_errors = [], []
    for pred_i, ref_i in mapping.items():
        onset_errors.append(abs(predictions[pred_i]["start_sample"] - references[ref_i]["start_sample"]))
        offset_errors.append(abs(predictions[pred_i]["end_sample"] - references[ref_i]["end_sample"]))

    matched_reference_by_prediction = mapping
    pair_events = {}
    for pred_i, pred in enumerate(predictions):
        if pred["event_type"] in ("FORWARD", "RETURN"):
            pair_events.setdefault(pred["pair_id"], {})[pred["event_type"]] = pred_i
    gt_pairs = {}
    for ref_i, ref in enumerate(references):
        if ref["pair_id"] is not None:
            gt_pairs.setdefault(ref["pair_id"], {})[ref["event_code"]] = ref_i
    expected_pairs = [p for p in gt_pairs.values() if 1 in p and 2 in p]
    predicted_pairs = [p for p in pair_events.values() if "FORWARD" in p and "RETURN" in p]
    correct_pairs = 0
    for pair in predicted_pairs:
        forward_ref = matched_reference_by_prediction.get(pair["FORWARD"])
        return_ref = matched_reference_by_prediction.get(pair["RETURN"])
        if forward_ref is None or return_ref is None:
            continue
        fref, rref = references[forward_ref], references[return_ref]
        if fref["event_code"] == 1 and rref["event_code"] == 2 and fref["pair_id"] == rref["pair_id"]:
            correct_pairs += 1
    pair_precision, pair_recall, pair_f1 = metric_counts(
        correct_pairs, len(predicted_pairs) - correct_pairs, len(expected_pairs) - correct_pairs
    )

    rejected_blinks = [e for e in detector_data["rejected_blink_events"]
                       if e["start_sample"] >= calibration_end]
    reference_blinks = [r for r in references_all
                        if r["event_code"] == 3 and r["start_sample"] >= calibration_end]
    blink_map = match_intervals(rejected_blinks, reference_blinks)
    blink_tp, blink_fp, blink_fn = (len(blink_map), len(rejected_blinks) - len(blink_map),
                                    len(reference_blinks) - len(blink_map))

    report = detector_data["velocity_detection_report"]
    row = {
        "subject": subject,
        "calibration_end_sample": calibration_end,
        "calibration_threshold_units_per_sample": calibration["threshold"],
        "calibration_percentile": float(percentile),
        "reference_saccades": len(references),
        "detected_candidates": len(predictions),
        "candidate_tp": tp, "candidate_fp": fp, "candidate_fn": fn,
        "candidate_precision": precision, "candidate_recall": recall, "candidate_f1": f1,
        "mean_abs_onset_error_samples": float(np.mean(onset_errors)) if onset_errors else np.nan,
        "mean_abs_offset_error_samples": float(np.mean(offset_errors)) if offset_errors else np.nan,
        "predicted_complete_pairs": len(predicted_pairs),
        "reference_complete_pairs": len(expected_pairs),
        "correct_pairs": correct_pairs,
        "pair_precision": pair_precision, "pair_recall": pair_recall, "pair_f1": pair_f1,
        "rejected_short": report["n_rejected_short"],
        "merged_trigger_windows": report["n_events_merged"],
        "blink_windows_rejected": len(rejected_blinks),
        "blink_tp": blink_tp, "blink_fp": blink_fp, "blink_fn": blink_fn,
        "n_reference_blinks": len(reference_blinks),
        "n_unpaired_candidates": sum(e["event_type"] == "UNPAIRED" for e in predictions),
    }
    return row, detector_data, references_all, predictions_all, predictions, mapping, calibration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "detector_comparison", "v2_current"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    rows, evaluated = [], {}
    for subject in SUBJECTS:
        try:
            result = evaluate_subject(subject, args.data_path)
            row, detector_data, refs, preds, eval_preds, mapping, calibration = result
            rows.append(row)
            evaluated[subject] = result
            print(f"{subject}: det={row['detected_candidates']} / ref={row['reference_saccades']} "
                  f"P={row['candidate_precision']:.3f} R={row['candidate_recall']:.3f} "
                  f"F1={row['candidate_f1']:.3f}; pairs={row['correct_pairs']}/"
                  f"{row['reference_complete_pairs']}; FP={row['candidate_fp']} FN={row['candidate_fn']}")
        except Exception as exc:
            print(f"[ERROR] {subject}: {exc}")
    if not rows:
        return 1

    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(args.output_dir, "subject_metrics.csv"), index=False)
    config = {
        "detector": "segmentation_v2.detect_velocity_events",
        "calibration": "95th percentile of smoothed velocity within first 10 ControlSignal saccade runs",
        "evaluation_start": "strictly after the calibration movement runs",
        "high_threshold_units": "signal units/sample",
        "match_rule": MATCH_RULE,
        "configuration": {
            "resting_threshold": 1.0, "blink_amplitude_threshold": 400.0,
            "smoothing_samples": 5, "min_trigger_samples": 5,
            "merge_gap_seconds": 0.05, "min_duration_seconds": 0.02,
        },
        "pairing": "complete consecutive candidate pairs, first FORWARD then RETURN",
        "random_seed": None,
        "warnings": ["This is offline evaluation; ControlSignal is not passed to the detector.",
                     "Current sequence pairing is not trained or calibrated using held-out labels."],
    }
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)

    # Save candidate intervals for auditable matching.
    all_events = []
    for subject, result in evaluated.items():
        _, _, _, _, eval_preds, mapping, _ = result
        for i, event in enumerate(eval_preds):
            all_events.append({
                "subject": subject, "event_type": event["event_type"],
                "start_sample": event["start_sample"], "end_sample": event["end_sample"],
                "pair_id": event.get("pair_id"), "matched_reference_index": mapping.get(i),
            })
    pd.DataFrame(all_events).to_csv(os.path.join(args.output_dir, "predicted_events.csv"), index=False)

    best = max(rows, key=lambda item: item["candidate_f1"])["subject"]
    for subject in dict.fromkeys([best, "S2", "S5"]):
        if subject not in evaluated:
            continue
        row, detector_data, refs, preds, _, _, _ = evaluated[subject]
        make_diagnostic_plot(subject, detector_data, refs, preds,
                             os.path.join(plots_dir, f"{subject}_detection_diagnostic.png"),
                             row["calibration_end_sample"])
    print(f"[SAVED] {os.path.join(args.output_dir, 'subject_metrics.csv')}")
    print(f"[PLOTS] {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
