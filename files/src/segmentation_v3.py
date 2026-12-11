"""Robust adaptive EOG event detector; this module never imports ground truth."""
import numpy as np
from scipy.ndimage import median_filter

from src.pairing import pair_forward_returns
from src.preprocessing_v2 import preprocess_eog


def _robust_noise_threshold(values, onset_sigma=6.0, offset_sigma=2.0,
                            noise_quantile=0.70):
    """Estimate a threshold from the lower-activity distribution using MAD."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("Cannot estimate noise from an empty signal.")
    cutoff = np.quantile(x, noise_quantile)
    quiet = x[x <= cutoff]
    center = float(np.median(quiet))
    sigma = float(1.4826 * np.median(np.abs(quiet - center)))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        sigma = float(np.std(quiet))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        sigma = np.finfo(float).eps
    return {
        "center": center,
        "sigma": sigma,
        "onset": center + onset_sigma * sigma,
        "offset": center + offset_sigma * sigma,
        "noise_quantile": float(noise_quantile),
    }


def preprocess_signals(horizontal_eog, vertical_eog, fs=256,
                       highpass_hz=0.1, highpass_order=2):
    """Offline preprocessing and per-sample derivatives for already acquired EOG.

    The supplied dataset documentation reports a 0-30 Hz bandpass and 50 Hz
    notch before saving. This optional additional 0.1 Hz zero-phase high-pass
    removes residual baseline drift; it is offline-only because filtfilt uses
    samples on both sides of each point. Derivatives are signal units/sample.
    """
    h = np.asarray(horizontal_eog, dtype=float).reshape(-1)
    v = np.asarray(vertical_eog, dtype=float).reshape(-1)
    if h.size != v.size:
        raise ValueError("Horizontal and vertical EOG arrays must have equal length.")
    if h.size < 4:
        raise ValueError("At least four samples are needed for preprocessing.")
    if highpass_hz is None:
        def finite_copy(x):
            x = x.copy()
            bad = ~np.isfinite(x)
            if bad.any():
                good = ~bad
                if not good.any():
                    raise ValueError("An EOG channel contains no finite samples.")
                x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(good), x[good])
            return x
        hp, vp = finite_copy(h), finite_copy(v)
    else:
        hp = preprocess_eog(h, fs, cutoff_hz=highpass_hz, order=highpass_order)
        vp = preprocess_eog(v, fs, cutoff_hz=highpass_hz, order=highpass_order)
    dh, dv = np.gradient(hp), np.gradient(vp)
    return {
        "horizontal_eog_proc": hp,
        "vertical_eog_proc": vp,
        "horizontal_velocity": dh,
        "vertical_velocity": dv,
        "velocity_magnitude": np.hypot(dh, dv),
        "sampling_rate_hz": fs,
        "derivative_units": "signal units/sample",
    }


def _qualified_trigger_runs(trigger_mask, min_trigger_samples):
    edges = np.diff(np.r_[False, trigger_mask, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends)
            if end - start >= min_trigger_samples]


def _hysteresis_windows(trigger_score, resting_score, min_trigger_samples,
                        merge_gap_samples):
    qualified = _qualified_trigger_runs(trigger_score, min_trigger_samples)
    expanded = []
    for onset, trigger_end in qualified:
        start, end = onset, trigger_end
        while start > 0 and resting_score[start - 1]:
            start -= 1
        while end < len(resting_score) and resting_score[end]:
            end += 1
        if expanded and start - expanded[-1][1] <= merge_gap_samples:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], end))
        else:
            expanded.append((start, end))
    return qualified, expanded


def detect_eog_events(horizontal_eog, vertical_eog, fs=256, strategy="robust_combined",
                      onset_sigma=6.0, offset_sigma=2.0, noise_quantile=0.70,
                      smoothing_samples=5, min_trigger_samples=5,
                      merge_gap_seconds=0.05, min_duration_seconds=0.02,
                      blink_amplitude_threshold=400.0,
                      highpass_hz=0.1, highpass_order=2):
    """Detect EOG movement events from channels only, with robust MAD thresholds.

    ``strategy`` is either ``robust_combined`` (magnitude) or ``separate``
    (either axis may trigger; axis-specific robust thresholds are used).
    The returned windows have exclusive end indices and preserve rejected
    blink/short events for offline diagnostics.
    """
    if strategy not in {"robust_combined", "separate"}:
        raise ValueError("strategy must be 'robust_combined' or 'separate'.")
    if fs <= 0 or min_trigger_samples < 1 or smoothing_samples < 1:
        raise ValueError("Sampling rate and sample-count parameters must be positive.")
    proc = preprocess_signals(horizontal_eog, vertical_eog, fs,
                              highpass_hz=highpass_hz, highpass_order=highpass_order)
    h, v = proc["horizontal_eog_proc"], proc["vertical_eog_proc"]
    dh = median_filter(np.abs(proc["horizontal_velocity"]), size=smoothing_samples, mode="nearest")
    dv = median_filter(np.abs(proc["vertical_velocity"]), size=smoothing_samples, mode="nearest")
    mag = median_filter(proc["velocity_magnitude"], size=smoothing_samples, mode="nearest")

    if strategy == "robust_combined":
        mag_thresholds = _robust_noise_threshold(mag, onset_sigma, offset_sigma, noise_quantile)
        trigger_score = mag >= mag_thresholds["onset"]
        resting_score = mag > mag_thresholds["offset"]
        thresholds = {"combined": mag_thresholds}
    else:
        h_thresholds = _robust_noise_threshold(dh, onset_sigma, offset_sigma, noise_quantile)
        v_thresholds = _robust_noise_threshold(dv, onset_sigma, offset_sigma, noise_quantile)
        trigger_score = ((dh >= h_thresholds["onset"]) | (dv >= v_thresholds["onset"]))
        resting_score = ((dh > h_thresholds["offset"]) | (dv > v_thresholds["offset"]))
        thresholds = {"horizontal": h_thresholds, "vertical": v_thresholds}

    qualified, windows = _hysteresis_windows(
        trigger_score, resting_score, min_trigger_samples,
        int(round(merge_gap_seconds * fs)),
    )
    min_duration = max(1, int(round(min_duration_seconds * fs)))
    events, short_events, rejected_blinks = [], [], []
    for start, end in windows:
        if end - start < min_duration:
            short_events.append({"start_sample": start, "end_sample": end})
            continue
        event = {
            "start_sample": start, "end_sample": end,
            "n_samples": end - start, "duration_s": (end - start) / fs,
            "h": h[start:end], "v": v[start:end],
            "peak_vertical_abs": float(np.max(np.abs(v[start:end]))),
        }
        if event["peak_vertical_abs"] >= blink_amplitude_threshold:
            event["event_type"] = "BLINK_REJECTED"
            rejected_blinks.append(event)
        else:
            events.append(event)

    return {
        "events": events,
        "rejected_short": short_events,
        "rejected_blinks": rejected_blinks,
        "diagnostics": {
            "strategy": strategy,
            "thresholds": thresholds,
            "onset_sigma": onset_sigma,
            "offset_sigma": offset_sigma,
            "noise_quantile": noise_quantile,
            "smoothing_samples": smoothing_samples,
            "min_trigger_samples": min_trigger_samples,
            "merge_gap_seconds": merge_gap_seconds,
            "n_qualified_trigger_runs": len(qualified),
            "n_merged_events": len(qualified) - len(windows),
            "n_candidate_events": len(events),
            "n_rejected_short": len(short_events),
            "n_rejected_blinks": len(rejected_blinks),
        },
        "signals": proc,
    }


def pair_events(events, fs=256, min_gap_seconds=0.15, max_gap_seconds=1.75,
                require_opposite=False):
    """Pair candidates separately from detection; unmatched events are retained."""
    return pair_forward_returns(
        events, fs=fs, min_gap_seconds=min_gap_seconds,
        max_gap_seconds=max_gap_seconds, require_opposite=require_opposite,
    )
