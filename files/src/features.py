"""Per-event EOG features (horizontal + vertical): mean, std, min, max, range, RMS,
energy (sum of squares) and max derivative (signed slope, in units/s, of the sample
with the largest |derivative| - the sign keeps saccade direction information)."""
import numpy as np
import pandas as pd

STATS = ("mean", "std", "min", "max", "range", "rms", "energy", "max_deriv")
FEATURE_COLUMNS = [f"{ax}_{s}" for ax in ("h", "v") for s in STATS]
TEMPORAL_FEATURE_COLUMNS = [
    "duration_s", "h_endpoint_delta", "v_endpoint_delta",
    "h_peak_abs_velocity", "v_peak_abs_velocity",
    "velocity_magnitude_max", "velocity_magnitude_mean", "velocity_peak_time_fraction",
]
FEATURE_SETS = {
    "baseline16": FEATURE_COLUMNS,
    "extended24": FEATURE_COLUMNS + TEMPORAL_FEATURE_COLUMNS,
}
META_COLUMNS = ["subject", "trial_id", "event_id", "event_type", "event_code",
                "start_sample", "end_sample", "n_samples", "duration_s"]
# TargetGA-derived / diagnostic columns: kept for labelling only, never features.
TARGET_COLUMNS = ["target_h", "target_v", "target_row", "target_matched",
                  "defl_h", "defl_v", "sign_ok_h", "sign_ok_v"]


def extract_signal_features(x, fs):
    x = np.asarray(x, dtype=float)
    d = np.diff(x) * fs if len(x) > 1 else np.zeros(1)
    return {
        "mean": float(np.mean(x)), "std": float(np.std(x)),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "range": float(np.max(x) - np.min(x)),
        "rms": float(np.sqrt(np.mean(x ** 2))), "energy": float(np.sum(x ** 2)),
        "max_deriv": float(d[np.argmax(np.abs(d))]),
    }


def extract_event_feature_vector(h, v, fs=256, feature_set="baseline16"):
    """Extract features for one detected window in a stable, named order."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; choose from {tuple(FEATURE_SETS)}")
    h = np.asarray(h, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    if h.size != v.size or h.size == 0:
        raise ValueError("Event channels must have equal, non-zero lengths.")
    h_features = extract_signal_features(h, fs)
    v_features = extract_signal_features(v, fs)
    values = {**{f"h_{key}": value for key, value in h_features.items()},
              **{f"v_{key}": value for key, value in v_features.items()}}
    if feature_set == "extended24":
        q = max(1, h.size // 5)
        dh = np.gradient(h)
        dv = np.gradient(v)
        # Keep the temporal velocity features in signal units/second, matching
        # the existing max_deriv features (np.gradient itself is per sample).
        velocity = np.hypot(dh, dv) * fs
        values.update({
            "duration_s": float(h.size / fs),
            "h_endpoint_delta": float(np.median(h[-q:]) - np.median(h[:q])),
            "v_endpoint_delta": float(np.median(v[-q:]) - np.median(v[:q])),
            "h_peak_abs_velocity": float(np.max(np.abs(dh)) * fs),
            "v_peak_abs_velocity": float(np.max(np.abs(dv)) * fs),
            "velocity_magnitude_max": float(np.max(velocity)),
            "velocity_magnitude_mean": float(np.mean(velocity)),
            "velocity_peak_time_fraction": (float(np.argmax(velocity) / max(1, h.size - 1))),
        })
    return np.asarray([values[column] for column in FEATURE_SETS[feature_set]], dtype=float)


def build_feature_dataset(all_trials, fs=256, use_processed=True):
    rows = []
    for ev in all_trials:
        h, v = (ev["h_proc"], ev["v_proc"]) if use_processed else (ev["h_raw"], ev["v_raw"])
        if h is None or v is None:
            raise ValueError("Processed signals missing - run preprocess_subject before segmentation.")
        row = {c: ev[c] for c in META_COLUMNS + TARGET_COLUMNS}
        row.update({f"h_{k}": val for k, val in extract_signal_features(h, fs).items()})
        row.update({f"v_{k}": val for k, val in extract_signal_features(v, fs).items()})
        rows.append(row)
    return pd.DataFrame(rows)
