"""Continuous EOG detection with a ControlSignal helper for offline evaluation."""
import numpy as np
from scipy.ndimage import median_filter
from src.preprocessing_v2 import (
    VELOCITY_THRESHOLD_VALUE,
    RESTING_VELOCITY_THRESHOLD,
    VELOCITY_SMOOTHING_SAMPLES,
)

EVENT_NAMES = {1: "FORWARD", 2: "RETURN", 3: "BLINK"}


def find_control_runs(control):
    changes = np.where(np.diff(control) != 0)[0] + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(control)]
    return [(int(s), int(e), int(control[s])) for s, e in zip(starts, ends) if control[s] in EVENT_NAMES]


def detect_velocity_events(sdata, fs=256,
                           high_threshold=None,
                           resting_threshold=RESTING_VELOCITY_THRESHOLD,
                           blink_amplitude_threshold=400.0,
                           smoothing_samples=VELOCITY_SMOOTHING_SAMPLES,
                           min_trigger_samples=5,
                           merge_gap_seconds=0.05,
                           min_duration_seconds=0.02):
    """Scan continuously with hysteresis, reject blinks, and sequence saccades.

    A high-threshold crossing triggers an event. Its edges expand until the
    signal stays below the lower resting threshold. Small sub-threshold gaps
    are merged. Non-blink candidates are assigned alternating FORWARD/RETURN
    roles, beginning with FORWARD, based on the dataset's stated sequence.
    Bounds use an inclusive start and exclusive end.
    """
    required = ("velocity_magnitude", "horizontal_eog_proc", "vertical_eog_proc")
    missing = [key for key in required if key not in sdata]
    if missing:
        raise ValueError(f"Missing {missing}; run preprocessing_v2.preprocess_subject first.")
    if high_threshold is None:
        high_threshold = float(sdata.get("velocity_trigger_threshold", VELOCITY_THRESHOLD_VALUE))
        threshold_source = "subject_calibration" if "velocity_trigger_threshold" in sdata else "fallback_default"
    else:
        high_threshold = float(high_threshold)
        threshold_source = "argument"
    if not 0 <= resting_threshold < high_threshold:
        raise ValueError("Thresholds must satisfy 0 <= resting_threshold < high_threshold.")

    velocity = np.asarray(sdata["velocity_magnitude"], dtype=float)
    h = np.asarray(sdata["horizontal_eog_proc"], dtype=float)
    v = np.asarray(sdata["vertical_eog_proc"], dtype=float)
    if not (len(velocity) == len(h) == len(v)):
        raise ValueError("Velocity and EOG channels must have matching lengths.")
    if smoothing_samples < 1:
        raise ValueError("smoothing_samples must be at least 1.")
    if min_trigger_samples < 1:
        raise ValueError("min_trigger_samples must be at least 1.")
    if smoothing_samples > 1:
        # An odd window keeps the median centered on each sample.
        if smoothing_samples % 2 == 0:
            smoothing_samples += 1
        velocity = median_filter(velocity, size=smoothing_samples, mode="nearest")

    merge_gap = max(0, int(round(merge_gap_seconds * fs)))
    min_duration = max(1, int(round(min_duration_seconds * fs)))
    trigger_mask = np.isfinite(velocity) & (velocity >= high_threshold)
    trigger_edges = np.diff(np.r_[False, trigger_mask, False].astype(np.int8))
    trigger_starts = np.flatnonzero(trigger_edges == 1)
    trigger_ends = np.flatnonzero(trigger_edges == -1)
    qualified_triggers = [
        (int(start), int(end))
        for start, end in zip(trigger_starts, trigger_ends)
        if end - start >= min_trigger_samples
    ]
    raw_windows = []
    qualified_window_count = 0
    for trigger_start, trigger_end in qualified_triggers:
        if raw_windows and trigger_start < raw_windows[-1][1]:
            qualified_window_count += 1
            continue
        start = trigger_start
        while start > 0 and np.isfinite(velocity[start - 1]) and velocity[start - 1] > resting_threshold:
            start -= 1
        end = trigger_end
        while end < len(velocity) and np.isfinite(velocity[end]) and velocity[end] > resting_threshold:
            end += 1
        if raw_windows and start - raw_windows[-1][1] <= merge_gap:
            qualified_window_count += 1
            raw_windows[-1] = (raw_windows[-1][0], max(raw_windows[-1][1], end))
        else:
            raw_windows.append((start, end))

    candidates, rejected_blinks, rejected_short = [], [], []
    # The stored raw channel has a large DC offset (several thousand in this
    # dataset), so compare the baseline-corrected vertical EOG amplitude to
    # the 400-unit ceiling. This still measures EOG_v itself, not its derivative.
    vertical_for_blink = v
    for start, end in raw_windows:
        if end - start < min_duration:
            rejected_short.append({"start_sample": start, "end_sample": end,
                                   "n_samples": end - start})
            continue
        peak_vertical = (float(np.max(np.abs(vertical_for_blink[start:end])))
                         if end > start else 0.0)
        event = {
            "subject": sdata.get("subject"),
            "start_sample": start, "end_sample": end,
            "n_samples": end - start, "duration_s": (end - start) / fs,
            "peak_vertical_abs": peak_vertical,
            "h": h[start:end], "v": v[start:end],
        }
        if peak_vertical >= blink_amplitude_threshold:
            event["event_type"] = "BLINK_REJECTED"
            rejected_blinks.append(event)
        else:
            candidates.append(event)

    # Only a complete forward/return pair contributes a forward event. An
    # unmatched candidate is kept for inspection but never forced into a label.
    complete_pairs = len(candidates) // 2
    for pair_index in range(complete_pairs):
        forward_event = candidates[2 * pair_index]
        return_event = candidates[2 * pair_index + 1]
        for event, role in ((forward_event, "FORWARD"), (return_event, "RETURN")):
            event["event_type"] = role
            event["pair_id"] = pair_index
            event["event_id"] = f"{event['subject']}_{event['start_sample']}"
    if len(candidates) % 2:
        orphan = candidates[-1]
        orphan["event_type"] = "UNPAIRED"
        orphan["event_id"] = f"{orphan['subject']}_{orphan['start_sample']}"

    sdata["velocity_detection_report"] = {
        "high_threshold": float(high_threshold),
        "threshold_source": threshold_source,
        "resting_threshold": float(resting_threshold),
        "blink_amplitude_threshold": float(blink_amplitude_threshold),
        "smoothing_samples": int(smoothing_samples),
        "min_trigger_samples": int(min_trigger_samples),
        "min_trigger_duration_ms": float(1000 * min_trigger_samples / fs),
        "n_qualified_trigger_runs": len(qualified_triggers),
        "n_events_merged": qualified_window_count,
        "n_trigger_windows": len(raw_windows),
        "n_rejected_short": len(rejected_short),
        "n_blinks_rejected": len(rejected_blinks),
        "n_saccade_candidates": len(candidates),
        "n_complete_pairs": complete_pairs,
        "n_unpaired_candidates": len(candidates) % 2,
        "n_forward": sum(e["event_type"] == "FORWARD" for e in candidates),
        "n_return": sum(e["event_type"] == "RETURN" for e in candidates),
    }
    sdata["rejected_blink_events"] = rejected_blinks
    sdata["rejected_short_events"] = rejected_short
    return candidates
