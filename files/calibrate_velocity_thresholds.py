"""Calibrate per-subject continuous EOG velocity trigger thresholds.

ControlSignal is used only to locate the first calibration movements. The
resulting threshold can then be passed to the continuous EOG detector, which
does not use ControlSignal for event boundaries.

Run from this directory:
    python calibrate_velocity_thresholds.py --data-path ../DATASET
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from src.data_loader import SUBJECTS, load_subject
from src.preprocessing_v2 import (
    VELOCITY_SMOOTHING_SAMPLES,
    preprocess_subject,
)
from src.segmentation_v2 import find_control_runs


def calibrate_subject_threshold(sdata, fs=256, first_movements=10,
                                 percentile=95.0,
                                 smoothing_samples=VELOCITY_SMOOTHING_SAMPLES):
    """Set and return a subject's p-th velocity percentile over initial saccades."""
    if first_movements < 1:
        raise ValueError("first_movements must be at least 1")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in the interval (0, 100]")
    if "velocity_magnitude" not in sdata:
        raise ValueError("Run preprocessing_v2.preprocess_subject before calibration")
    if "ControlSignal" not in sdata:
        raise ValueError("ControlSignal is needed for calibration windows")

    velocity = np.asarray(sdata["velocity_magnitude"], dtype=float)
    if smoothing_samples > 1:
        size = int(smoothing_samples) + (int(smoothing_samples) % 2 == 0)
        velocity = median_filter(velocity, size=size, mode="nearest")

    movement_runs = [
        (start, end, code)
        for start, end, code in find_control_runs(sdata["ControlSignal"])
        if code in (1, 2)
    ][:first_movements]
    if not movement_runs:
        raise ValueError(f"{sdata.get('subject', 'subject')}: no saccade calibration windows found")

    samples = np.concatenate([velocity[start:end] for start, end, _ in movement_runs])
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        raise ValueError(f"{sdata.get('subject', 'subject')}: calibration windows have no finite velocity")

    threshold = float(np.percentile(samples, percentile))
    per_movement = [float(np.percentile(velocity[start:end], percentile))
                    for start, end, _ in movement_runs]
    sdata["velocity_trigger_threshold"] = threshold
    sdata["velocity_calibration"] = {
        "percentile": float(percentile),
        "first_movements": len(movement_runs),
        "calibration_samples": int(samples.size),
        "threshold": threshold,
        "per_movement_percentiles": per_movement,
        "smoothing_samples": int(smoothing_samples),
    }
    return sdata["velocity_calibration"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output", default=os.path.join("results", "subject_velocity_thresholds.csv"))
    parser.add_argument("--first-movements", type=int, default=10,
                        help="number of initial forward/return saccades used per subject")
    parser.add_argument("--percentile", type=float, default=95.0)
    args = parser.parse_args(argv)

    rows = []
    for subject in SUBJECTS:
        try:
            data = preprocess_subject(load_subject(subject, args.data_path))
            calibration = calibrate_subject_threshold(
                data, first_movements=args.first_movements, percentile=args.percentile
            )
            rows.append({"subject": subject, **{
                key: value for key, value in calibration.items()
                if key != "per_movement_percentiles"
            }})
            print(f"{subject}: trigger={calibration['threshold']:.4f} signal units/sample "
                  f"(p{args.percentile:g}, {calibration['first_movements']} movements)")
        except Exception as exc:
            print(f"[WARN] {subject}: calibration failed: {exc}")

    if not rows:
        print("[ERROR] No subjects could be calibrated.")
        return 1
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"[SAVED] {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
