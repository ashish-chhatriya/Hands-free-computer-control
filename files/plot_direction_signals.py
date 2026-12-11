"""Interactive viewer for raw, target-labelled EOG forward-saccade waveforms.

Run from the project root or from files/:
    python files/plot_direction_signals.py
    python files/plot_direction_signals.py --subject 3
    python files/plot_direction_signals.py --combined-only
    python files/plot_direction_signals.py --csv files/results/direction_plots/events.csv

The viewer opens interactive windows and does not save plot images. Direction
names follow the existing TargetGA label function; physical angle polarity is
marked provisional because the dataset document does not state the sign map.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib

# The project is Windows-based and already depends on Tkinter for eog_demo.
# TkAgg provides an interactive window; do not select the non-interactive Agg.
if sys.platform.startswith("win"):
    matplotlib.use("TkAgg", force=True)
import matplotlib.pyplot as plt
from matplotlib.widgets import RangeSlider


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILES_DIR = Path(__file__).resolve().parent
if str(FILES_DIR) not in sys.path:
    sys.path.insert(0, str(FILES_DIR))

from src.data_loader import SUBJECTS as DATA_SUBJECTS, load_all_subjects
from src.labels import THRESHOLD, label_from_target
from src.preprocessing import preprocess_subject
from src.segmentation import segment_all_subjects


DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
SUBJECTS = [int(subject[1:]) for subject in DATA_SUBJECTS]
FS = 256.0
SIGN_CONVENTION_VERIFIED = False


def build_events(data_path=None):
    """Use the existing loader, matcher and labels to collect raw forward events.

    Returns ``(events, excluded)``. Each plotted event has integer subject and
    event IDs, exclusive start/end sample boundaries, target angles, and copies
    of the unfiltered horizontal and vertical EOG waveform slices.
    """
    data_path = Path(data_path) if data_path else PROJECT_ROOT / "DATASET"
    loaded = load_all_subjects(DATA_SUBJECTS, str(data_path))
    print(f"Subjects loaded: {len(loaded)}/{len(DATA_SUBJECTS)}"
          + (f" ({', '.join(loaded)})" if loaded else " (none)"))
    if not loaded:
        raise RuntimeError(f"No subjects could be loaded from {data_path}")

    # The existing matcher uses the preprocessed copies for its EOG sign check.
    # Waveforms below are sliced from the untouched raw arrays.
    for data in loaded.values():
        preprocess_subject(data, fs=FS)
    segmented = segment_all_subjects(loaded, fs=FS, threshold=THRESHOLD)

    events, excluded = [], []
    for subject, data in loaded.items():
        report = data.get("target_match_report", {})
        print(f"  {subject} target match: verified={report.get('verified', False)}, "
              f"layout={report.get('layout', 'unknown')}, "
              f"sign agreement={report.get('sign_agreement', float('nan')):.3f}")
        n_samples = int(data["EOG"].shape[1])
        subject_events = [event for event in segmented
                          if event.get("subject") == subject
                          and event.get("event_type") == "FORWARD"]
        for event in subject_events:
            event_idx = int(event.get("trial_id", -1))
            try:
                start, end = int(event["start_sample"]), int(event["end_sample"])
            except (KeyError, TypeError, ValueError):
                excluded.append((int(subject[1:]), event_idx, "missing or invalid event boundaries"))
                continue
            if start < 0 or end > n_samples or end <= start:
                excluded.append((int(subject[1:]), event_idx,
                                 f"invalid boundaries [{start}, {end}) for {n_samples} samples"))
                continue
            if not report.get("verified", False) or not event.get("target_matched", False):
                why = report.get("detail") or "no verified TargetGA match"
                excluded.append((int(subject[1:]), event_idx, f"target match failed: {why}"))
                continue

            target_h, target_v = event.get("target_h"), event.get("target_v")
            if target_h is None or target_v is None or not np.isfinite([target_h, target_v]).all():
                excluded.append((int(subject[1:]), event_idx, "missing or non-finite TargetGA angles"))
                continue
            direction = label_from_target(target_h, target_v, threshold=THRESHOLD)
            if direction not in DIRECTIONS:
                excluded.append((int(subject[1:]), event_idx,
                                 f"unlabeled direction: {direction}"))
                continue

            raw_h = np.asarray(data["horizontal_eog"][start:end], dtype=float).copy()
            raw_v = np.asarray(data["vertical_eog"][start:end], dtype=float).copy()
            if raw_h.size == 0 or raw_h.size != raw_v.size:
                excluded.append((int(subject[1:]), event_idx, "empty or mismatched raw waveform"))
                continue
            events.append({
                "subject": int(subject[1:]),
                "event_idx": event_idx,
                "start": start,
                "end": end,
                "fs": FS,
                "direction": direction,
                "target_h": float(target_h),
                "target_v": float(target_v),
                "h": raw_h,
                "v": raw_v,
            })
    return events, excluded


def _time(event):
    """Time from event onset; event end is exclusive."""
    return np.arange(len(event["h"]), dtype=float) / event["fs"]


def _tmax(events):
    return max((len(event["h"]) / event["fs"] for event in events), default=1.0)


def _add_slider(fig, axes, tmax):
    """Add a time-window slider linked to the shared x axes."""
    tmax = float(tmax) if tmax and tmax > 0 else 1.0
    fig.subplots_adjust(bottom=0.14)
    slider_axis = fig.add_axes([0.15, 0.02, 0.70, 0.03])
    slider = RangeSlider(
        slider_axis,
        label="Time window (s)",
        valmin=0.0,
        valmax=tmax,
        valinit=(0.0, tmax),
    )
    state = {"busy": False}

    def on_slide(bounds):
        if state["busy"]:
            return
        state["busy"] = True
        try:
            axes[0].set_xlim(bounds[0], bounds[1])
            fig.canvas.draw_idle()
        finally:
            state["busy"] = False

    def on_xlim(_axis):
        if state["busy"]:
            return
        state["busy"] = True
        try:
            lo, hi = axes[0].get_xlim()
            lo = min(max(lo, 0.0), tmax)
            hi = min(max(hi, lo + 1e-6), tmax)
            if hi <= lo:
                lo, hi = max(0.0, tmax - 1e-6), tmax
            slider.set_val((lo, hi))
        finally:
            state["busy"] = False

    slider.on_changed(on_slide)
    axes[0].callbacks.connect("xlim_changed", on_xlim)
    fig._time_slider = slider  # Keep a live reference for Matplotlib.
    return slider


def _mark_provisional(fig):
    if not SIGN_CONVENTION_VERIFIED:
        fig.text(0.5, 0.955, "Target-angle sign to physical direction is provisional",
                 ha="center", color="darkred", fontsize=9)


def _set_window_title(fig, title):
    manager = getattr(fig.canvas, "manager", None)
    set_title = getattr(manager, "set_window_title", None)
    if set_title:
        set_title(title)


def subject_window(events, subject):
    subject_events = [event for event in events if event["subject"] == subject]
    fig, axes = plt.subplots(2, 4, sharex=True, sharey="row", figsize=(16, 7))
    _set_window_title(fig, f"S{subject} - raw EOG by direction")
    for column, direction in enumerate(DIRECTIONS):
        selected = [event for event in subject_events if event["direction"] == direction]
        for event in selected:
            time = _time(event)
            axes[0, column].plot(time, event["h"], lw=0.6, alpha=0.55)
            axes[1, column].plot(time, event["v"], lw=0.6, alpha=0.55)
        axes[0, column].set_title(f"{direction} (n={len(selected)})")
        axes[1, column].set_xlabel("Time from onset (s)")
        if not selected:
            axes[0, column].text(0.5, 0.5, "No events", ha="center", va="center",
                                 transform=axes[0, column].transAxes)
    axes[0, 0].set_ylabel("Horizontal EOG (raw, dataset units)")
    axes[1, 0].set_ylabel("Vertical EOG (raw, dataset units)")
    fig.suptitle(f"Subject S{subject}: raw EOG, aligned to event onset", y=0.99)
    fig.subplots_adjust(bottom=0.15, top=0.87, hspace=0.25)
    _mark_provisional(fig)
    _add_slider(fig, list(axes.flat), _tmax(subject_events))
    return fig


def combined_window(events, direction):
    selected = [event for event in events if event["direction"] == direction]
    fig, axes = plt.subplots(2, 1, sharex=True, sharey="row", figsize=(11, 7))
    _set_window_title(fig, f"All subjects - {direction}")
    color_map = plt.get_cmap("tab10")
    counts = Counter()
    for event in selected:
        color = color_map((event["subject"] - 1) % 10)
        time = _time(event)
        axes[0].plot(time, event["h"], color=color, lw=0.5, alpha=0.35)
        axes[1].plot(time, event["v"], color=color, lw=0.5, alpha=0.35)
        counts[event["subject"]] += 1
    handles = [plt.Line2D([], [], color=color_map((subject - 1) % 10), lw=2,
                           label=f"S{subject} (n={counts[subject]})")
               for subject in SUBJECTS if counts[subject]]
    if handles:
        axes[0].legend(handles=handles, ncol=3, fontsize=8,
                       title=f"{direction}: {len(selected)} events")
    else:
        axes[0].text(0.5, 0.5, f"No valid {direction} events", ha="center", va="center",
                     transform=axes[0].transAxes)
    axes[0].set_ylabel("Horizontal EOG (raw, dataset units)")
    axes[1].set_ylabel("Vertical EOG (raw, dataset units)")
    axes[1].set_xlabel("Time from onset (s)")
    fig.suptitle(f"{direction}: all subjects, raw EOG, aligned to event onset", y=0.99)
    fig.subplots_adjust(bottom=0.15, top=0.88)
    _mark_provisional(fig)
    _add_slider(fig, list(axes), _tmax(selected))
    return fig


def save_csv(events, path):
    """Save valid plotted event metadata only when --csv is requested."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject", "event_idx", "start", "end", "duration_s",
                         "target_h", "target_v", "direction"])
        for event in events:
            writer.writerow([
                event["subject"], event["event_idx"], event["start"], event["end"],
                (event["end"] - event["start"]) / event["fs"],
                event["target_h"], event["target_v"], event["direction"],
            ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=str(PROJECT_ROOT / "DATASET"),
                        help="dataset root containing S1 through S6")
    parser.add_argument("--subject", type=int, choices=SUBJECTS,
                        help="show only one subject's 2x4 window")
    parser.add_argument("--combined-only", action="store_true",
                        help="show only the four combined direction windows")
    parser.add_argument("--csv", help="optional path for valid event metadata")
    args = parser.parse_args(argv)

    try:
        events, excluded = build_events(args.data_path)
    except Exception as exc:
        print(f"Could not build direction events: {type(exc).__name__}: {exc}")
        return 1
    if not SIGN_CONVENTION_VERIFIED:
        print("WARNING: target-angle sign convention is unverified by the dataset "
              "documentation; direction labels may be mirrored.")
    print("\nValid events (subject x direction):")
    for subject in SUBJECTS:
        print(f"  S{subject}: " + ", ".join(
            f"{direction}={sum(event['subject'] == subject and event['direction'] == direction for event in events)}"
            for direction in DIRECTIONS
        ))
    print(f"Valid directional events: {len(events)}; excluded forward events: {len(excluded)}")
    if excluded:
        print("Exclusions:")
        for subject, event_idx, reason in excluded:
            print(f"  S{subject} event {event_idx}: {reason}")
    if args.csv:
        save_csv(events, args.csv)
        print(f"[SAVED] event metadata: {args.csv}")

    if not args.combined_only:
        selected_subjects = [args.subject] if args.subject else SUBJECTS
        for subject in selected_subjects:
            subject_window(events, subject)
    if args.subject is None:
        for direction in DIRECTIONS:
            combined_window(events, direction)

    print("Interactive figures opened; close the windows to exit. No plot images are saved.")
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
