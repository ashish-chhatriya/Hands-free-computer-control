"""Attribute missed v2 reference phases to trigger, blink, or overlap failures.

This is an offline diagnostic. It does not change or select detector settings.
Run from files/:
    python diagnose_missed_events.py --data-path ../DATASET
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from src.data_loader import SUBJECTS
from evaluate_detector_v2 import evaluate_subject


def longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(np.max(ends - starts)) if len(starts) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "diagnostics", "missed_events"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    missed_rows = []
    summary_rows = []

    for subject in SUBJECTS:
        row, data, refs_all, preds_all, preds, mapping, calibration = evaluate_subject(subject, args.data_path)
        refs = [ref for ref in refs_all if ref["event_code"] in (1, 2)
                and ref["start_sample"] >= row["calibration_end_sample"]]
        matched_refs = set(mapping.values())
        rejected = [event for event in data.get("rejected_blink_events", [])
                    if event["start_sample"] >= row["calibration_end_sample"]]
        velocity = median_filter(np.asarray(data["velocity_magnitude"], dtype=float), size=5, mode="nearest")
        high = float(calibration["threshold"])
        reason_counts = {"blink_gate_overlap": 0, "below_high_trigger": 0,
                         "insufficient_trigger_dwell": 0, "candidate_low_iou": 0}

        for ref_i, ref in enumerate(refs):
            if ref_i in matched_refs:
                continue
            start, end = ref["start_sample"], ref["end_sample"]
            overlapping = [event for event in preds
                           if max(start, event["start_sample"]) < min(end, event["end_sample"])]
            blink_overlap = [event for event in rejected
                             if max(start, event["start_sample"]) < min(end, event["end_sample"])]
            window = velocity[start:end]
            peak = float(np.max(window)) if len(window) else float("nan")
            active = window >= high
            dwell = longest_run(active)
            if overlapping:
                reason = "candidate_low_iou"
            elif blink_overlap:
                reason = "blink_gate_overlap"
            elif peak < high:
                reason = "below_high_trigger"
            else:
                reason = "insufficient_trigger_dwell"
            reason_counts[reason] += 1
            missed_rows.append({
                "subject": subject, "event_code": ref["event_code"], "pair_id": ref["pair_id"],
                "start_sample": start, "end_sample": end, "duration_samples": end - start,
                "threshold_units_per_sample": high, "peak_velocity_in_reference": peak,
                "max_consecutive_samples_over_threshold": dwell,
                "peak_vertical_abs": float(np.max(np.abs(data["vertical_eog_proc"][start:end]))),
                "overlapping_candidate_count": len(overlapping),
                "overlapping_blink_rejection_count": len(blink_overlap),
                "blink_rejection_duration_samples": max(
                    (event["end_sample"] - event["start_sample"] for event in blink_overlap), default=0
                ),
                "blink_rejection_peak_vertical": max(
                    (event["peak_vertical_abs"] for event in blink_overlap), default=0.0
                ),
                "diagnostic_reason": reason,
            })

        rejection_durations = [event["end_sample"] - event["start_sample"] for event in rejected]
        summary_rows.append({"subject": subject, "missed_reference_phases": len(refs) - len(matched_refs),
                             "threshold": high, "rejected_blink_windows": len(rejected),
                             "median_rejected_blink_duration_samples": float(np.median(rejection_durations)) if rejection_durations else 0,
                             "max_rejected_blink_duration_samples": max(rejection_durations, default=0),
                             **reason_counts})
        print(subject, summary_rows[-1])

    pd.DataFrame(missed_rows).to_csv(os.path.join(args.output_dir, "missed_reference_phases.csv"), index=False)
    pd.DataFrame(summary_rows).to_csv(os.path.join(args.output_dir, "subject_reason_counts.csv"), index=False)
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
