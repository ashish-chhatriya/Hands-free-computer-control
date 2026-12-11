"""Forward/return pairing for ordered, continuous EOG movement candidates."""
import numpy as np


def movement_vector(event):
    """Estimate signed horizontal/vertical displacement inside an event."""
    h = np.asarray(event.get("h", []), dtype=float)
    v = np.asarray(event.get("v", []), dtype=float)
    if len(h) < 4 or len(v) < 4:
        return np.zeros(2, dtype=float)
    q = max(1, len(h) // 4)
    return np.array([np.median(h[-q:]) - np.median(h[:q]),
                     np.median(v[-q:]) - np.median(v[:q])])


def pair_forward_returns(events, fs=256, min_gap_seconds=0.15,
                         max_gap_seconds=1.75, require_opposite=False,
                         opposite_cosine_max=-0.25):
    """Pair consecutive candidates by time with an explicit unmatched pool.

    The first event in a valid pair is forward; the second is return. Events
    outside the plausible onset gap, or with incompatible vectors when
    ``require_opposite`` is enabled, remain unmatched and are reconsidered as
    a possible next forward event. Ground-truth labels are never consulted.
    """
    if min_gap_seconds < 0 or max_gap_seconds <= min_gap_seconds:
        raise ValueError("Pair timing must satisfy 0 <= min_gap < max_gap.")
    ordered = sorted(events, key=lambda event: event["start_sample"])
    min_gap = int(round(min_gap_seconds * fs))
    max_gap = int(round(max_gap_seconds * fs))
    pairs, unmatched, i = [], [], 0
    while i < len(ordered):
        forward = ordered[i]
        if i + 1 >= len(ordered):
            unmatched.append(forward)
            break
        candidate = ordered[i + 1]
        gap = int(candidate["start_sample"] - forward["start_sample"])
        if not min_gap <= gap <= max_gap:
            unmatched.append(forward)
            i += 1
            continue

        fvec, rvec = movement_vector(forward), movement_vector(candidate)
        denom = float(np.linalg.norm(fvec) * np.linalg.norm(rvec))
        cosine = float(np.dot(fvec, rvec) / denom) if denom > 0 else np.nan
        if require_opposite and (not np.isfinite(cosine) or cosine > opposite_cosine_max):
            unmatched.append(forward)
            i += 1
            continue

        pair_id = len(pairs)
        forward.update(event_type="FORWARD", pair_id=pair_id)
        candidate.update(event_type="RETURN", pair_id=pair_id)
        pairs.append({"pair_id": pair_id, "forward": forward, "return": candidate,
                      "onset_gap_samples": gap, "vector_cosine": cosine})
        i += 2
    return {"pairs": pairs, "unmatched": unmatched}
