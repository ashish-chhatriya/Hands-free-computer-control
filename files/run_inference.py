"""Run the detector-only EOG inference path from an EOG.mat file.

Example from files/:
    python run_inference.py --eog-mat ../DATASET/S1/EOG.mat --threshold 8.94

Only EOG.mat, optional prompted calibration intervals, and an optional trained
classifier are loaded. No ground-truth MAT files are used during inference.
"""
import argparse
import json

import joblib
import numpy as np
from scipy.io import loadmat

from src.inference import calibrate_velocity_threshold, predict_eye_events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eog-mat", required=True, help="MAT file containing EOG with two channels")
    parser.add_argument("--threshold", type=float,
                        help="subject-calibrated velocity trigger, signal units/sample")
    parser.add_argument("--calibration-windows-json",
                        help="JSON containing user-prompted calibration sample intervals")
    parser.add_argument("--calibration-percentile", type=float, default=95.0)
    parser.add_argument("--model", help="optional trained direction classifier joblib file")
    parser.add_argument("--resting-threshold", type=float, default=2.0,
                        help="hysteresis offset threshold, signal units/sample (default: 2.0)")
    parser.add_argument("--fs", type=float, default=256.0)
    parser.add_argument("--output", help="optional JSON output path")
    parser.add_argument("--view", action="store_true", help="open the interactive prediction viewer after inference")
    args = parser.parse_args(argv)
    if (args.threshold is None) == (args.calibration_windows_json is None):
        parser.error("provide exactly one of --threshold or --calibration-windows-json")
    eog = np.asarray(loadmat(args.eog_mat)["EOG"], dtype=float)
    if eog.ndim != 2 or 2 not in eog.shape:
        raise ValueError(f"Expected EOG shape (2, N) or (N, 2), got {eog.shape}")
    if eog.shape[0] != 2:
        eog = eog.T
    calibration = None
    if args.calibration_windows_json:
        with open(args.calibration_windows_json, "r", encoding="utf-8") as stream:
            calibration_input = json.load(stream)
        intervals = (calibration_input["intervals"]
                     if isinstance(calibration_input, dict) and "intervals" in calibration_input
                     else calibration_input)
        calibration = calibrate_velocity_threshold(
            eog[0], eog[1], intervals, sampling_rate=args.fs,
            percentile=args.calibration_percentile,
        )
        threshold = calibration["threshold"]
    else:
        threshold = args.threshold
    classifier = joblib.load(args.model) if args.model else None
    result = predict_eye_events(eog[0], eog[1], sampling_rate=args.fs,
                                velocity_trigger_threshold=threshold,
                                resting_threshold=args.resting_threshold,
                                classifier=classifier,
                                classification_exclude_intervals=(
                                    [(item["start_sample"], item["end_sample"])
                                     for item in calibration["calibration_intervals"]]
                                    if calibration else None
                                ))
    if args.view:
        from eog_viewer import events_from_predictions, launch_viewer
        predictions = {int(item["pair_id"]): item for item in (result["classification"] or [])}
        events = result["events"]
        segments = [(event["start_sample"], event["end_sample"]) for event in events]
        roles = [event.get("event_type") for event in events]
        pair_ids = [event.get("pair_id") for event in events]
        predicted = [predictions.get(int(event["pair_id"]), {}).get("predicted_direction")
                     if event.get("event_type") == "FORWARD" and event.get("pair_id") is not None
                     else None for event in events]
        confidences = [predictions.get(int(event["pair_id"]), {}).get("uncalibrated_class_probability")
                       if event.get("pair_id") is not None else None for event in events]
        label = args.eog_mat.replace("\\", "/").split("/")[-2]
        viewer_events = events_from_predictions(eog, args.fs, segments, predicted, subject=label,
                                                confidences=confidences, pair_ids=pair_ids, roles=roles)
        print(f"{label}: detected={len(events)}, usable={len(viewer_events)}, skipped={len(events)-len(viewer_events)}, "
              f"forward={roles.count('FORWARD')}, return={roles.count('RETURN')}")
        launch_viewer(viewer_events, labels_are="ML-predicted")
    payload = {
        "sampling_rate_hz": args.fs,
        "threshold_units_per_sample": threshold,
        "resting_threshold_units_per_sample": args.resting_threshold,
        "calibration": calibration,
        "events": [{key: event.get(key) for key in
                    ("start_sample", "end_sample", "n_samples", "duration_s",
                     "peak_vertical_abs", "event_type", "pair_id")}
                   for event in result["events"]],
        "pairs": [{"pair_id": pair["pair_id"],
                   "forward_start": pair["forward"]["start_sample"],
                   "return_start": pair["return"]["start_sample"],
                   "onset_gap_samples": pair["onset_gap_samples"],
                   "vector_cosine": (pair["vector_cosine"]
                                     if np.isfinite(pair["vector_cosine"]) else None)}
                  for pair in result["pairs"]],
        "unmatched_event_starts": [event["start_sample"] for event in result["unmatched_events"]],
        "rejected_blink_count": len(result["rejected_blinks"]),
        "rejected_short_count": len(result["rejected_short"]),
        "classification": result["classification"],
        "commands": result["commands"],
        "diagnostics": result["diagnostics"],
    }
    rendered = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
        print(f"[SAVED] {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
