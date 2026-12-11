"""LEFT/RIGHT/UP/DOWN labels for forward-saccade events, derived from TargetGA.

Convention (same as the original analysis): h < -thr LEFT, h > thr RIGHT,
v > thr UP, v < -thr DOWN. If both axes exceed the threshold, the axis with the
larger |angle| decides. If neither does, the label is CENTER (dropped for ML).
Only events whose subject passed target verification (target_matched) are labelled.
"""
import numpy as np
import pandas as pd

THRESHOLD = 2.0  # degrees, centre region = +/- THRESHOLD


def label_from_target(h, v, threshold=THRESHOLD):
    if not (np.isfinite(h) and np.isfinite(v)):
        return None
    h_out, v_out = abs(h) > threshold, abs(v) > threshold
    if not h_out and not v_out:
        return "CENTER"
    use_h = h_out and (not v_out or abs(h) >= abs(v))
    if use_h:
        return "RIGHT" if h > 0 else "LEFT"
    return "UP" if v > 0 else "DOWN"


def assign_directional_labels(feature_df, threshold=THRESHOLD):
    df = feature_df.copy()
    df["direction_label"] = None
    mask = (df["event_type"] == "FORWARD") & df["target_matched"].astype(bool)
    df.loc[mask, "direction_label"] = [
        label_from_target(h, v, threshold)
        for h, v in zip(df.loc[mask, "target_h"], df.loc[mask, "target_v"])
    ]
    return df


def get_ml_ready_dataset(labeled_df, drop_center=True):
    df = labeled_df[labeled_df["direction_label"].notna()]
    if drop_center:
        df = df[df["direction_label"] != "CENTER"]
    return df.reset_index(drop=True)
