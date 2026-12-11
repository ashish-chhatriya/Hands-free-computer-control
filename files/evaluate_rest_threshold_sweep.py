"""Test whether a higher hysteresis resting threshold shortens contaminated windows.

All settings except resting_threshold match the selected v2 configuration.
S1/S3/S4/S6 select a setting; S2/S5 are held out for a diagnostic check.
"""
import argparse
import json
import os

import pandas as pd

from src.data_loader import SUBJECTS
from evaluate_detector_v2 import evaluate_subject

DEVELOPMENT_SUBJECTS = {"S1", "S3", "S4", "S6"}
HOLDOUT_SUBJECTS = {"S2", "S5"}
RESTING_THRESHOLDS = (0.5, 1.0, 2.0, 3.0, 4.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "detector_comparison", "rest_threshold_sweep"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for resting in RESTING_THRESHOLDS:
        for subject in SUBJECTS:
            try:
                result = evaluate_subject(subject, args.data_path, percentile=95,
                                          detector_options={"resting_threshold": resting})
                row = result[0]
                row.update({"resting_threshold": resting,
                            "split": "development" if subject in DEVELOPMENT_SUBJECTS else "holdout"})
                rows.append(row)
                print(f"rest={resting:g} {subject}: eventF1={row['candidate_f1']:.3f} "
                      f"pairF1={row['pair_f1']:.3f} candidates={row['detected_candidates']} "
                      f"blinkReject={row['blink_windows_rejected']}")
            except Exception as exc:
                print(f"[ERROR] rest={resting:g} {subject}: {exc}")

    if not rows:
        return 1
    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(args.output_dir, "subject_metrics.csv"), index=False)
    summary = (detail.groupby(["resting_threshold", "split"], as_index=False)
               .agg(subjects=("subject", "count"), mean_event_precision=("candidate_precision", "mean"),
                    mean_event_recall=("candidate_recall", "mean"), mean_event_f1=("candidate_f1", "mean"),
                    mean_pair_precision=("pair_precision", "mean"), mean_pair_recall=("pair_recall", "mean"),
                    mean_pair_f1=("pair_f1", "mean"), total_candidates=("detected_candidates", "sum"),
                    total_blink_rejections=("blink_windows_rejected", "sum")))
    summary.to_csv(os.path.join(args.output_dir, "configuration_summary.csv"), index=False)
    dev = summary[summary["split"] == "development"].sort_values(
        ["mean_event_f1", "mean_pair_f1"], ascending=False)
    if len(dev):
        selected = dev.iloc[0]
        holdout = summary[(summary["split"] == "holdout") &
                          (summary["resting_threshold"] == selected["resting_threshold"])]
        with open(os.path.join(args.output_dir, "selection.json"), "w", encoding="utf-8") as stream:
            json.dump({"selection_rule": "Highest development mean event F1; pair F1 breaks ties",
                       "development_subjects": sorted(DEVELOPMENT_SUBJECTS),
                       "reserved_holdout_subjects": sorted(HOLDOUT_SUBJECTS),
                       "selected_resting_threshold": float(selected["resting_threshold"]),
                       "development": selected.to_dict(),
                       "holdout": holdout.to_dict(orient="records"),
                       "other_settings": {"calibration_percentile": 95, "blink_limit_units": 400,
                                          "min_trigger_samples": 5},
                       "caution": "Offline diagnostic; thresholds are marker-calibrated and the holdout contains only S2 and S5."},
                      stream, indent=2)
        print("\nDEVELOPMENT CONFIGURATIONS")
        print(dev.to_string(index=False))
        print("\nSELECTED CONFIGURATION ON HOLDOUT")
        print(holdout.to_string(index=False))
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
