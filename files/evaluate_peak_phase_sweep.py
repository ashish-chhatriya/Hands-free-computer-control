"""Sensitivity check: match each event's velocity peak to a marked phase.

ControlSignal runs denote long protocol phases, not precise physiological
boundaries. This script therefore reports peak-in-phase event scores separately
from the established IoU scores; it does not replace or relabel those scores.
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.data_loader import SUBJECTS
from src.pairing import pair_forward_returns
from evaluate_detector_v2 import evaluate_subject, metric_counts

RESTING_THRESHOLDS = (0.5, 1.0, 2.0, 3.0, 4.0)
DEVELOPMENT_SUBJECTS = {"S1", "S3", "S4", "S6"}
HOLDOUT_SUBJECTS = {"S2", "S5"}


def peak_phase_matches(events, references, velocity):
    """One-to-one match a predicted window to a phase containing its peak."""
    if not events or not references:
        return {}
    peaks = []
    for event in events:
        start, end = int(event["start_sample"]), int(event["end_sample"])
        segment = velocity[start:end]
        peaks.append(start + int(np.nanargmax(segment)) if len(segment) else start)
    score = np.zeros((len(events), len(references)), dtype=float)
    for i, peak in enumerate(peaks):
        for j, ref in enumerate(references):
            start, end = int(ref["start_sample"]), int(ref["end_sample"])
            if start <= peak < end:
                center = (start + end) / 2.0
                halfwidth = max(1.0, (end - start) / 2.0)
                score[i, j] = 1.0 + max(0.0, 1.0 - abs(peak - center) / halfwidth)
    rows, cols = linear_sum_assignment(score, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if score[i, j] > 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "diagnostics", "peak_phase_sweep"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for resting, subject in itertools.product(RESTING_THRESHOLDS, SUBJECTS):
        evaluated = evaluate_subject(subject, args.data_path, percentile=95,
                                     detector_options={"resting_threshold": resting})
        base, data, refs_all, _, events, _, _ = evaluated
        refs = [ref for ref in refs_all if ref["event_code"] in (1, 2)
                and ref["start_sample"] >= base["calibration_end_sample"]]
        matches = peak_phase_matches(events, refs, np.asarray(data["velocity_magnitude"]))
        p, r, f = metric_counts(len(matches), len(events) - len(matches), len(refs) - len(matches))
        ref_for_event = {id(events[event_i]): refs[ref_i]
                         for event_i, ref_i in matches.items()}
        pairing = pair_forward_returns(events, fs=256, min_gap_seconds=0.15,
                                       max_gap_seconds=1.75, require_opposite=False)
        correct_pairs = 0
        for pair in pairing["pairs"]:
            forward_ref = ref_for_event.get(id(pair["forward"]))
            return_ref = ref_for_event.get(id(pair["return"]))
            if (forward_ref is not None and return_ref is not None
                    and forward_ref["event_code"] == 1 and return_ref["event_code"] == 2
                    and forward_ref["pair_id"] == return_ref["pair_id"]):
                correct_pairs += 1
        reference_pairs = len({ref["pair_id"] for ref in refs if ref["event_code"] == 1
                               and any(other["event_code"] == 2 and other["pair_id"] == ref["pair_id"]
                                       for other in refs)})
        pair_p, pair_r, pair_f = metric_counts(
            correct_pairs, len(pairing["pairs"]) - correct_pairs,
            reference_pairs - correct_pairs,
        )
        rows.append({"subject": subject, "split": "development" if subject in DEVELOPMENT_SUBJECTS else "holdout",
                     "resting_threshold": resting, "detected_candidates": len(events),
                     "reference_phases": len(refs), "phase_peak_tp": len(matches),
                     "phase_peak_fp": len(events) - len(matches), "phase_peak_fn": len(refs) - len(matches),
                     "phase_peak_precision": p, "phase_peak_recall": r, "phase_peak_f1": f,
                     "predicted_pairs": len(pairing["pairs"]), "correct_pairs": correct_pairs,
                     "phase_pair_precision": pair_p, "phase_pair_recall": pair_r,
                     "phase_pair_f1": pair_f,
                     "interval_iou_f1": base["candidate_f1"], "interval_iou_precision": base["candidate_precision"],
                     "interval_iou_recall": base["candidate_recall"]})
        print(f"rest={resting:g} {subject}: peak-phase F1={f:.3f}; IoU F1={base['candidate_f1']:.3f}")

    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(args.output_dir, "subject_metrics.csv"), index=False)
    summary = (detail.groupby(["resting_threshold", "split"], as_index=False)
               .agg(subjects=("subject", "count"), peak_phase_precision=("phase_peak_precision", "mean"),
                    peak_phase_recall=("phase_peak_recall", "mean"), peak_phase_f1=("phase_peak_f1", "mean"),
                    pair_precision=("phase_pair_precision", "mean"),
                    pair_recall=("phase_pair_recall", "mean"), pair_f1=("phase_pair_f1", "mean"),
                    interval_iou_f1=("interval_iou_f1", "mean")))
    summary.to_csv(os.path.join(args.output_dir, "configuration_summary.csv"), index=False)
    dev = summary[summary["split"] == "development"].sort_values("peak_phase_f1", ascending=False)
    if len(dev):
        chosen = float(dev.iloc[0]["resting_threshold"])
        print("\nDEVELOPMENT SUMMARY")
        print(dev.to_string(index=False))
        print("\nCHOSEN SETTING ON S2/S5 (diagnostic holdout)")
        print(summary[(summary["split"] == "holdout") & (summary["resting_threshold"] == chosen)].to_string(index=False))
        with open(os.path.join(args.output_dir, "selection.txt"), "w", encoding="utf-8") as stream:
            stream.write(f"Selected resting threshold by development peak-phase F1: {chosen:g}\n")
            stream.write("Holdout subjects: S2, S5. This phase-hit metric scores peak membership, not physiological boundaries.\n")
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
