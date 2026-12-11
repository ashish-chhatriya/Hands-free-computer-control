"""Run EOG-only inference for S1-S6 and open the prediction viewer."""
import csv
from pathlib import Path

import joblib
import numpy as np
from scipy.io import loadmat

from eog_viewer import events_from_predictions, launch_viewer
from src.inference import predict_eye_events


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "results/final_evaluation/detected_classifier_rest2_peak/direction_classifier.joblib"
THRESHOLDS = ROOT / "results/subject_velocity_thresholds.csv"


def run_viewer(data_path=None):
    root = Path(data_path) if data_path else ROOT.parent / "DATASET"
    with THRESHOLDS.open(newline="", encoding="utf-8") as stream:
        thresholds = {row["subject"].upper(): float(row["threshold"])
                      for row in csv.DictReader(stream)}
    classifier = joblib.load(MODEL)
    all_events = []
    for number in range(1, 7):
        subject = f"S{number}"
        path = root / subject / "EOG.mat"
        eog = np.asarray(loadmat(path, variable_names=["EOG"])["EOG"], dtype=float)
        if eog.ndim != 2 or 2 not in eog.shape:
            raise ValueError(f"{path}: expected EOG shape (2, N) or (N, 2), got {eog.shape}")
        if eog.shape[0] != 2:
            eog = eog.T
        result = predict_eye_events(eog[0], eog[1], sampling_rate=256,
                                    velocity_trigger_threshold=thresholds[subject],
                                    resting_threshold=2.0, classifier=classifier)
        predictions = {int(item["pair_id"]): item for item in (result["classification"] or [])}
        detected = result["events"]
        roles = [event.get("event_type") for event in detected]
        pairs = [event.get("pair_id") for event in detected]
        labels = [predictions.get(int(event["pair_id"]), {}).get("predicted_direction")
                  if event.get("event_type") == "FORWARD" and event.get("pair_id") is not None
                  else None for event in detected]
        confidences = [predictions.get(int(event["pair_id"]), {}).get("uncalibrated_class_probability")
                       if event.get("pair_id") is not None else None for event in detected]
        segments = [(event["start_sample"], event["end_sample"]) for event in detected]
        converted = events_from_predictions(eog, 256, segments, labels, subject=subject,
                                            confidences=confidences, pair_ids=pairs, roles=roles)
        all_events.extend(converted)
        print(f"{subject}: detected={len(detected)}, usable={len(converted)}, "
              f"skipped={len(detected)-len(converted)}, forward={roles.count('FORWARD')}, "
              f"return={roles.count('RETURN')}")
    launch_viewer(all_events, labels_are="ML-predicted")
