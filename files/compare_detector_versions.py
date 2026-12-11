"""Small offline comparison of current v2 and robust v3 detector variants.

Run from files/:
    python compare_detector_versions.py --data-path ../DATASET

ControlSignal is used only to set an offline evaluation cut and score output.
The v3 detector receives only the two EOG arrays and sampling rate.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.data_loader import SUBJECTS, load_subject
from src.preprocessing_v2 import preprocess_subject
from src.segmentation_v2 import detect_velocity_events, find_control_runs
from src.segmentation_v3 import detect_eog_events, pair_events
from calibrate_velocity_thresholds import calibrate_subject_threshold
from evaluate_detector_v2 import (
    MATCH_RULE,
    annotate_reference_pairs,
    match_intervals,
    metric_counts,
)

FS = 256
CALIBRATION_MOVEMENTS = 10
VARIANTS = [
    {"name": "v2_calibrated", "kind": "v2"},
    {"name": "v2_time_pair_175", "kind": "v2", "pairing": "time", "require_opposite": False},
    {"name": "v2_time_pair_175_opposite", "kind": "v2", "pairing": "time", "require_opposite": True},
    *[{"name": f"v3_combined_k{k:g}", "kind": "v3", "strategy": "robust_combined", "onset_sigma": k}
      for k in (4.0, 6.0, 8.0)],
    *[{"name": f"v3_separate_k{k:g}", "kind": "v3", "strategy": "separate", "onset_sigma": k}
      for k in (4.0, 6.0, 8.0)],
    {"name": "v3_combined_k6_no_extra_highpass", "kind": "v3",
     "strategy": "robust_combined", "onset_sigma": 6.0, "highpass_hz": None},
]


def pair_metrics(pairs, events, mapping, refs):
    gt_pairs = {}
    for ref_i, ref in enumerate(refs):
        if ref["pair_id"] is not None:
            gt_pairs.setdefault(ref["pair_id"], {})[ref["event_code"]] = ref_i
    expected = [p for p in gt_pairs.values() if 1 in p and 2 in p]
    correct = 0
    event_index = {id(event): i for i, event in enumerate(events)}
    for pair in pairs:
        f_event, r_event = pair["forward"], pair["return"]
        f_i, r_i = event_index.get(id(f_event)), event_index.get(id(r_event))
        if f_i is None or r_i is None:
            continue
        f_ref_i, r_ref_i = mapping.get(f_i), mapping.get(r_i)
        if f_ref_i is None or r_ref_i is None:
            continue
        f_ref, r_ref = refs[f_ref_i], refs[r_ref_i]
        if f_ref["event_code"] == 1 and r_ref["event_code"] == 2 and f_ref["pair_id"] == r_ref["pair_id"]:
            correct += 1
    p, r, f = metric_counts(correct, len(pairs) - correct, len(expected) - correct)
    return len(pairs), len(expected), correct, p, r, f


def evaluate_one(subject, data_path, variant):
    loaded = load_subject(subject, data_path)
    movement_runs = [(s, e, c) for s, e, c in find_control_runs(loaded["ControlSignal"])
                     if c in (1, 2)]
    calibration_end = movement_runs[CALIBRATION_MOVEMENTS - 1][1]
    refs = [r for r in annotate_reference_pairs(find_control_runs(loaded["ControlSignal"]))
            if r["event_code"] in (1, 2) and r["start_sample"] >= calibration_end]

    if variant["kind"] == "v2":
        cal_data = {"subject": subject, "horizontal_eog": loaded["horizontal_eog"],
                    "vertical_eog": loaded["vertical_eog"], "ControlSignal": loaded["ControlSignal"]}
        preprocess_subject(cal_data, fs=FS)
        cal = calibrate_subject_threshold(cal_data, fs=FS, first_movements=10, percentile=95)
        data = {"subject": subject, "horizontal_eog": loaded["horizontal_eog"],
                "vertical_eog": loaded["vertical_eog"], "velocity_trigger_threshold": cal["threshold"]}
        preprocess_subject(data, fs=FS)
        all_events = detect_velocity_events(data, fs=FS)
        diagnostics = data["velocity_detection_report"]
        if variant.get("pairing") == "time":
            pairing_result = pair_events(
                all_events, fs=FS, min_gap_seconds=0.15, max_gap_seconds=1.75,
                require_opposite=variant.get("require_opposite", False),
            )
            pairs = pairing_result["pairs"]
            unmatched_pair_events = pairing_result["unmatched"]
            diagnostics["n_unmatched_after_pairing"] = len(unmatched_pair_events)
        else:
            pairs = [
                {"pair_id": p, "forward": [e for e in all_events if e.get("pair_id") == p and e["event_type"] == "FORWARD"][0],
                 "return": [e for e in all_events if e.get("pair_id") == p and e["event_type"] == "RETURN"][0]}
                for p in sorted({e.get("pair_id") for e in all_events if e.get("pair_id") is not None})
                if any(e.get("pair_id") == p and e["event_type"] == "FORWARD" for e in all_events)
                and any(e.get("pair_id") == p and e["event_type"] == "RETURN" for e in all_events)
            ]
            unmatched_pair_events = [e for e in all_events if e["event_type"] == "UNPAIRED"]
        threshold_summary = {"threshold": cal["threshold"], "percentile": 95}
    else:
        result = detect_eog_events(
            loaded["horizontal_eog"], loaded["vertical_eog"], fs=FS,
            strategy=variant["strategy"], onset_sigma=variant["onset_sigma"],
            offset_sigma=2.0, noise_quantile=0.70, smoothing_samples=5,
            min_trigger_samples=5, merge_gap_seconds=0.05,
            blink_amplitude_threshold=400.0,
            highpass_hz=variant.get("highpass_hz", 0.1),
        )
        all_events, diagnostics = result["events"], result["diagnostics"]
        pairing_result = pair_events(all_events, fs=FS, min_gap_seconds=0.15,
                                     max_gap_seconds=1.75, require_opposite=False)
        pairs = pairing_result["pairs"]
        unmatched_pair_events = pairing_result["unmatched"]
        diagnostics["n_unmatched_after_pairing"] = len(pairing_result["unmatched"])
        threshold_summary = diagnostics["thresholds"]

    eval_events = [e for e in all_events if e["start_sample"] >= calibration_end]
    mapping = match_intervals(eval_events, refs)
    tp, fp, fn = len(mapping), len(eval_events) - len(mapping), len(refs) - len(mapping)
    precision, recall, f1 = metric_counts(tp, fp, fn)
    eval_pairs = [pair for pair in pairs
                  if pair["forward"]["start_sample"] >= calibration_end
                  and pair["return"]["start_sample"] >= calibration_end]
    # Re-index pair members to the subset used by matching.
    pair_for_scoring = []
    for pair in eval_pairs:
        pair_for_scoring.append(pair)
    pred_pairs, ref_pairs, correct_pairs, pp, pr, pf = pair_metrics(
        pair_for_scoring, eval_events, mapping, refs
    )
    return {
        "subject": subject, "variant": variant["name"],
        "reference_saccades": len(refs), "detected_candidates": len(eval_events),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "predicted_complete_pairs": pred_pairs, "reference_complete_pairs": ref_pairs,
        "unmatched_pair_candidates": sum(e["start_sample"] >= calibration_end
                                          for e in unmatched_pair_events),
        "correct_pairs": correct_pairs,
        "pair_precision": pp, "pair_recall": pr, "pair_f1": pf,
        "calibration_end_sample": calibration_end,
        "threshold_summary": json.dumps(threshold_summary, sort_keys=True),
        "diagnostics": json.dumps(diagnostics, sort_keys=True),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "detector_comparison", "v3_matrix"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for variant in VARIANTS:
        for subject in SUBJECTS:
            try:
                row = evaluate_one(subject, args.data_path, variant)
                rows.append(row)
                print(f"{variant['name']:18} {subject}: events={row['detected_candidates']:3} "
                      f"F1={row['f1']:.3f} pairs={row['correct_pairs']}/{row['reference_complete_pairs']}")
            except Exception as exc:
                print(f"[ERROR] {variant['name']} {subject}: {exc}")
    if not rows:
        return 1
    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(args.output_dir, "subject_variant_metrics.csv"), index=False)
    summary = (frame.groupby("variant", as_index=False)
               .agg(mean_event_precision=("precision", "mean"),
                    mean_event_recall=("recall", "mean"), mean_event_f1=("f1", "mean"),
                    mean_pair_precision=("pair_precision", "mean"),
                    mean_pair_recall=("pair_recall", "mean"), mean_pair_f1=("pair_f1", "mean"),
                    total_events=("detected_candidates", "sum"), total_correct_pairs=("correct_pairs", "sum")))
    summary.to_csv(os.path.join(args.output_dir, "variant_summary.csv"), index=False)
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as stream:
        json.dump({"variants": VARIANTS, "match_rule": MATCH_RULE,
                   "evaluation_region": "after first 10 marker-defined saccade runs",
                   "v3_noise_estimation": "median/MAD estimated from the lower 70% of the entire supplied recording; offline and unsupervised",
                   "v3_inference_inputs": ["horizontal_eog", "vertical_eog", "fs"],
                   "note": "Exploratory detector comparison; no variant selected as final model."},
                  stream, indent=2)
    print("[SAVED]", os.path.join(args.output_dir, "variant_summary.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
