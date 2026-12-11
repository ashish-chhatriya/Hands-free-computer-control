"""Sweep calibration and artifact gates on development subjects, then audit holds.

The detector receives EOG plus a threshold calibrated from the first ten
ControlSignal-marked saccade windows. Those windows are excluded from scoring.
S1/S3/S4/S6 are development subjects; S2/S5 are reserved holdout subjects.
This is a small, transparent parameter sweep, not a final independent test.

Run from files/:
    python evaluate_detector_sweep.py --data-path ../DATASET
"""
import argparse
import itertools
import json
import os

import pandas as pd

from src.data_loader import SUBJECTS
from evaluate_detector_v2 import evaluate_subject

DEVELOPMENT_SUBJECTS = {"S1", "S3", "S4", "S6"}
HOLDOUT_SUBJECTS = {"S2", "S5"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "detector_comparison", "v2_parameter_sweep"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    configurations = list(itertools.product((85.0, 90.0, 95.0), (400.0, 500.0, 600.0), (3, 5)))
    rows = []
    for percentile, blink_limit, min_trigger in configurations:
        config_name = f"p{int(percentile)}_blink{int(blink_limit)}_dwell{min_trigger}"
        detector_options = {
            "blink_amplitude_threshold": blink_limit,
            "min_trigger_samples": min_trigger,
        }
        for subject in SUBJECTS:
            try:
                result = evaluate_subject(subject, args.data_path, percentile, detector_options)
                row = result[0]
                row.update({
                    "configuration": config_name,
                    "split": "development" if subject in DEVELOPMENT_SUBJECTS else "holdout",
                    "blink_limit_units": blink_limit,
                    "min_trigger_samples": min_trigger,
                })
                rows.append(row)
                print(f"{config_name:24} {subject}: eventF1={row['candidate_f1']:.3f} "
                      f"pairF1={row['pair_f1']:.3f} detected={row['detected_candidates']}")
            except Exception as exc:
                print(f"[ERROR] {config_name} {subject}: {exc}")

    if not rows:
        return 1
    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(args.output_dir, "subject_metrics.csv"), index=False)
    summary = (detail.groupby(["configuration", "split", "calibration_percentile",
                               "blink_limit_units", "min_trigger_samples"], as_index=False)
               .agg(subjects=("subject", "count"), mean_event_precision=("candidate_precision", "mean"),
                    mean_event_recall=("candidate_recall", "mean"), mean_event_f1=("candidate_f1", "mean"),
                    mean_pair_precision=("pair_precision", "mean"), mean_pair_recall=("pair_recall", "mean"),
                    mean_pair_f1=("pair_f1", "mean"), total_detected=("detected_candidates", "sum"),
                    total_correct_pairs=("correct_pairs", "sum")))
    summary.to_csv(os.path.join(args.output_dir, "configuration_summary.csv"), index=False)

    dev = summary[summary["split"] == "development"].sort_values(
        ["mean_event_f1", "mean_pair_f1"], ascending=False
    )
    if len(dev):
        selected = dev.iloc[0]
        held = summary[summary["configuration"] == selected["configuration"]]
        with open(os.path.join(args.output_dir, "selection.json"), "w", encoding="utf-8") as stream:
            json.dump({
                "selection_rule": "Highest mean candidate event F1 over S1/S3/S4/S6; pair F1 breaks ties",
                "development_subjects": sorted(DEVELOPMENT_SUBJECTS),
                "reserved_holdout_subjects": sorted(HOLDOUT_SUBJECTS),
                "selected_configuration": selected["configuration"],
                "selected_parameters": {
                    "calibration_percentile": float(selected["calibration_percentile"]),
                    "blink_limit_units": float(selected["blink_limit_units"]),
                    "min_trigger_samples": int(selected["min_trigger_samples"]),
                },
                "development_metrics": {k: float(selected[k]) for k in
                                         ("mean_event_precision", "mean_event_recall", "mean_event_f1",
                                          "mean_pair_precision", "mean_pair_recall", "mean_pair_f1")},
                "holdout_metrics": held[["configuration", "split", "mean_event_precision",
                                          "mean_event_recall", "mean_event_f1", "mean_pair_precision",
                                          "mean_pair_recall", "mean_pair_f1"]].to_dict(orient="records"),
                "caution": "Holdout results are a small two-subject diagnostic; thresholds still use the first ten reference-marked movements for simulated calibration.",
            }, stream, indent=2)
        print("\nDEVELOPMENT TOP CONFIGURATION")
        print(dev.head(5).to_string(index=False))
        print("\nSELECTED CONFIGURATION ON RESERVED HOLDOUT SUBJECTS")
        print(held.to_string(index=False))
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
