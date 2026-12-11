"""Baseline-drift removal. Raw signals are never modified; processed copies are added."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

HP_CUTOFF_HZ = 0.1   # zero-phase high-pass cutoff
HP_ORDER = 2
VELOCITY_THRESHOLD_VALUE = 5.0  # signal units/sample; tune for the acquisition scale
RESTING_VELOCITY_THRESHOLD = 1.0  # lower hysteresis threshold, signal units/sample
VELOCITY_SMOOTHING_SAMPLES = 5  # median-filter window to suppress isolated derivative spikes


def preprocess_eog(x, fs, cutoff_hz=HP_CUTOFF_HZ, order=HP_ORDER):
    """Zero-phase Butterworth high-pass on a 1-D signal. Returns a new array."""
    x = np.array(x, dtype=float)  # copy
    bad = ~np.isfinite(x)
    if bad.any():  # linear interpolation over NaN/inf so the filter is not poisoned
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    sos = butter(order, cutoff_hz, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def preprocess_subject(sdata, fs=256, velocity_threshold=VELOCITY_THRESHOLD_VALUE, **kw):
    """Add drift-removed EOG and its per-sample derivatives to the subject dict.

    Derivatives are computed after filtering, in signal units per sample. The
    combined magnitude highlights movement regardless of direction.
    """
    sdata["horizontal_eog_proc"] = preprocess_eog(sdata["horizontal_eog"], fs, **kw)
    sdata["vertical_eog_proc"] = preprocess_eog(sdata["vertical_eog"], fs, **kw)
    sdata["horizontal_eog_velocity"] = np.gradient(sdata["horizontal_eog_proc"])
    sdata["vertical_eog_velocity"] = np.gradient(sdata["vertical_eog_proc"])
    sdata["velocity_magnitude"] = np.hypot(
        sdata["horizontal_eog_velocity"], sdata["vertical_eog_velocity"]
    )
    sdata["movement_mask"] = sdata["velocity_magnitude"] > velocity_threshold
    return sdata
