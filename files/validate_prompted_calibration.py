"""Compare EOG-only prompted calibration with the existing offline calibrator.

ControlSignal is read only by this validation script to provide simulated
prompt intervals. The CLI calibration function itself receives EOG arrays and
intervals and never opens ControlSignal.mat or TargetGA.mat.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.data_loader import SUBJECTS, load_subject
from src.inference import calibrate_velocity_threshold
from src.preprocessing_v2 import preprocess_subject
from src.segmentation_v2 import find_control_runs
from calibrate_velocity_thresholds import calibrate_subject_threshold


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "diagnostics", "prompted_calibration"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for subject in SUBJECTS:
        loaded = load_subject(subject, args.data_path)
        intervals = [(start, end) for start, end, code in find_control_runs(loaded["ControlSignal"])
                     if code in (1, 2)][:10]
        offline = {"subject": subject, "horizontal_eog": loaded["horizontal_eog"],
                   "vertical_eog": loaded["vertical_eog"], "ControlSignal": loaded["ControlSignal"]}
        preprocess_subject(offline, fs=256)
        old = calibrate_subject_threshold(offline, fs=256, first_movements=10, percentile=95)
        prompted = calibrate_velocity_threshold(loaded["horizontal_eog"], loaded["vertical_eog"],
                                                intervals, sampling_rate=256, percentile=95)
        rows.append({"subject": subject, "control_marker_calibration": old["threshold"],
                     "prompted_interval_calibration": prompted["threshold"],
                     "absolute_difference": abs(old["threshold"] - prompted["threshold"]),
                     "n_intervals": len(intervals), "n_samples": prompted["calibration_samples"]})
        if subject == "S1":
            with open(os.path.join(args.output_dir, "S1_simulated_prompt_intervals.json"),
                      "w", encoding="utf-8") as stream:
                json.dump({"intervals": [{"start_sample": start, "end_sample": end}
                                          for start, end in intervals],
                           "provenance": "simulated from ControlSignal for validation; real deployment intervals must come from prompted calibration timing"},
                          stream, indent=2)
    frame = pd.DataFrame(rows)
    frame.to_csv(os.path.join(args.output_dir, "calibration_comparison.csv"), index=False)
    print(frame.to_string(index=False))
    print("maximum threshold difference:", frame["absolute_difference"].max())
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
