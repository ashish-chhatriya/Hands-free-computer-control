"""ControlSignal/TargetGA-independent entry point for EOG event proposals.

This function supports EOG-only event detection and optional direction
classification. Labels are emitted only when a trained classifier is supplied.
"""
import numpy as np
from scipy.ndimage import median_filter

from src.preprocessing_v2 import preprocess_subject
from src.segmentation_v2 import detect_velocity_events
from src.pairing import pair_forward_returns
from src.features import FEATURE_SETS, extract_event_feature_vector

def calibrate_velocity_threshold(horizontal_eog, vertical_eog, calibration_intervals,
                                 sampling_rate=256, percentile=95.0,
                                 smoothing_samples=5):
    """Estimate the trigger from user-prompted EOG calibration intervals.

    ``calibration_intervals`` is an iterable of ``(start, end)`` sample pairs
    recorded while the user performs prompted eye movements. It is timing
    information supplied by the calibration UI, not a ground-truth marker
    file. The returned threshold uses signal units/sample.
    """
    h = np.asarray(horizontal_eog, dtype=float).reshape(-1)
    v = np.asarray(vertical_eog, dtype=float).reshape(-1)
    if h.size != v.size:
        raise ValueError("Horizontal and vertical EOG arrays must have equal length.")
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive.")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100].")
    intervals = []
    for interval in calibration_intervals:
        if isinstance(interval, dict):
            start = interval.get("start_sample", interval.get("start"))
            end = interval.get("end_sample", interval.get("end"))
            if start is None or end is None:
                raise ValueError("Calibration interval objects need start/end sample values.")
        else:
            start, end = interval
        intervals.append((int(start), int(end)))
    if not intervals:
        raise ValueError("At least one prompted calibration interval is required.")
    for start, end in intervals:
        if start < 0 or end <= start or end > h.size:
            raise ValueError(f"Invalid calibration interval ({start}, {end}) for {h.size} samples.")
    if smoothing_samples < 1:
        raise ValueError("smoothing_samples must be at least 1.")

    calibration_data = {"horizontal_eog": h, "vertical_eog": v}
    preprocess_subject(calibration_data, fs=sampling_rate)
    velocity = calibration_data["velocity_magnitude"]
    if smoothing_samples > 1:
        size = int(smoothing_samples) + (int(smoothing_samples) % 2 == 0)
        velocity = median_filter(velocity, size=size, mode="nearest")
    samples_by_interval = [velocity[start:end] for start, end in intervals]
    samples = np.concatenate(samples_by_interval)
    samples = samples[np.isfinite(samples)]
    if not samples.size:
        raise ValueError("Calibration intervals contain no finite velocity samples.")
    return {
        "threshold": float(np.percentile(samples, percentile)),
        "percentile": float(percentile),
        "sampling_rate_hz": float(sampling_rate),
        "threshold_units": "signal units/sample",
        "smoothing_samples": int(smoothing_samples),
        "calibration_intervals": [{"start_sample": start, "end_sample": end}
                                   for start, end in intervals],
        "calibration_samples": int(samples.size),
        "per_interval_percentiles": [float(np.percentile(x, percentile))
                                      for x in samples_by_interval],
    }


def predict_eye_events(horizontal_eog, vertical_eog, sampling_rate=256,
                       velocity_trigger_threshold=None,
                       resting_threshold=2.0,
                       blink_amplitude_threshold=400.0,
                       smoothing_samples=5,
                       min_trigger_samples=5,
                       merge_gap_seconds=0.05,
                       min_event_duration_seconds=0.02,
                       pair_min_gap_seconds=0.15,
                       pair_max_gap_seconds=1.75,
                       require_opposite_return=False,
                       classifier=None,
                       classification_exclude_intervals=None):
    """Return EOG-only movement candidates, pairs, and unmatched candidates.

    ``velocity_trigger_threshold`` must be supplied from an allowed subject
    calibration. The function accepts no paths or ground-truth arrays and
    never loads MAT files. Outputs are event detections only; no direction
    label or computer command is produced unless a trained ``classifier`` is
    supplied. The classifier's SVM decision values are not treated as calibrated
    confidence, and this function never executes computer commands.
    """
    if velocity_trigger_threshold is None:
        raise ValueError("Provide a calibrated velocity_trigger_threshold for this subject.")
    h = np.asarray(horizontal_eog, dtype=float).reshape(-1)
    v = np.asarray(vertical_eog, dtype=float).reshape(-1)
    if h.size != v.size:
        raise ValueError("Horizontal and vertical EOG arrays must have equal length.")
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive.")

    data = {
        "subject": "inference",
        "horizontal_eog": h,
        "vertical_eog": v,
        "velocity_trigger_threshold": float(velocity_trigger_threshold),
    }
    preprocess_subject(data, fs=sampling_rate)
    events = detect_velocity_events(
        data, fs=sampling_rate, high_threshold=velocity_trigger_threshold,
        resting_threshold=resting_threshold,
        blink_amplitude_threshold=blink_amplitude_threshold,
        smoothing_samples=smoothing_samples,
        min_trigger_samples=min_trigger_samples,
        merge_gap_seconds=merge_gap_seconds,
        min_duration_seconds=min_event_duration_seconds,
    )

    # Re-pair with a time-aware state tracker. The detector's baseline
    # alternation is removed so unmatched candidates remain explicitly so.
    for event in events:
        event.pop("event_type", None)
        event.pop("pair_id", None)
    pairing = pair_forward_returns(
        events, fs=sampling_rate,
        min_gap_seconds=pair_min_gap_seconds,
        max_gap_seconds=pair_max_gap_seconds,
        require_opposite=require_opposite_return,
    )
    classification = None
    if classifier is not None and pairing["pairs"]:
        excluded = [(int(start), int(end)) for start, end in
                    (classification_exclude_intervals or [])]
        forward_events = [
            pair["forward"] for pair in pairing["pairs"]
            if not any(max(pair["forward"]["start_sample"], start)
                       < min(pair["forward"]["end_sample"], end)
                       for start, end in excluded)
        ]
        classification = []
        if forward_events:
            expected_features = getattr(classifier, "n_features_in_", len(FEATURE_SETS["baseline16"]))
            feature_set = next((name for name, columns in FEATURE_SETS.items()
                                if len(columns) == expected_features), None)
            if feature_set is None:
                raise ValueError(f"Classifier expects {expected_features} features; no matching EOG feature set.")
            features = np.vstack([
                extract_event_feature_vector(event["h"], event["v"], fs=sampling_rate,
                                             feature_set=feature_set)
                for event in forward_events
            ])
            labels = classifier.predict(features)
            probabilities = classifier.predict_proba(features) if hasattr(classifier, "predict_proba") else None
            for index, (event, label) in enumerate(zip(forward_events, labels)):
                prediction = {"start_sample": int(event["start_sample"]),
                              "pair_id": int(event["pair_id"]),
                              "predicted_direction": str(label)}
                if probabilities is not None and hasattr(classifier, "classes_"):
                    matches = np.flatnonzero(np.asarray(classifier.classes_) == label)
                    if matches.size:
                        prediction["uncalibrated_class_probability"] = float(
                            probabilities[index, matches[0]]
                        )
                classification.append(prediction)
    return {
        "events": events,
        "pairs": pairing["pairs"],
        "unmatched_events": pairing["unmatched"],
        "rejected_blinks": data["rejected_blink_events"],
        "rejected_short": data["rejected_short_events"],
        "diagnostics": data["velocity_detection_report"],
        "classification": classification,
        "commands": [],
    }
