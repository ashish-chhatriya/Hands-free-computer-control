"""Small recorded EOG demo; playback is simulated and actions are never executed."""
import argparse
import csv
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
from scipy.io import loadmat

from src.inference import predict_eye_events


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "results" / "final_evaluation" / "detected_classifier_rest2_peak" / "direction_classifier.joblib"
DEFAULT_THRESHOLDS = ROOT / "results" / "subject_velocity_thresholds.csv"
DIRECTION_OUTPUTS = {
    "UP": "⬆️ SIMULATED COMMAND: MOVE UP",
    "DOWN": "⬇️ SIMULATED COMMAND: MOVE DOWN",
    "LEFT": "⬅️ SIMULATED COMMAND: MOVE LEFT",
    "RIGHT": "➡️ SIMULATED COMMAND: MOVE RIGHT",
}
DIRECTION_LABELS = {direction: f"MOVE {direction}" for direction in DIRECTION_OUTPUTS}


def direction_output(direction):
    """Render only directions supported by the saved classifier."""
    return DIRECTION_OUTPUTS.get(str(direction).upper(), "UNKNOWN MOVEMENT")


def build_event_rows(result):
    """Build display rows strictly from the detector's events and predictions."""
    predictions = {int(item["pair_id"]): item for item in (result.get("classification") or [])}
    visible = (list(result.get("events") or [])
               + list(result.get("rejected_blinks") or [])
               + [{**event, "event_type": "SHORT_REJECTED"}
                  for event in (result.get("rejected_short") or [])])
    visible.sort(key=lambda event: event["start_sample"])
    rows = []
    for event in visible:
        pair_id = event.get("pair_id")
        prediction = predictions.get(int(pair_id)) if pair_id is not None else None
        event_type = event.get("event_type")
        if event_type == "BLINK_REJECTED":
            detected, output, confidence = "BLINK", "👁️ BLINK DETECTED", None
        elif event_type == "SHORT_REJECTED":
            detected, output, confidence = "REJECTED SHORT EVENT", "NOT CLASSIFIED", None
        elif event_type == "FORWARD" and prediction:
            detected = "EYE MOVEMENT"
            output = direction_output(prediction["predicted_direction"])
            confidence = prediction.get("uncalibrated_class_probability")
        elif event_type == "FORWARD":
            detected, output, confidence = "EYE MOVEMENT", "UNKNOWN MOVEMENT", None
        elif event_type == "RETURN":
            detected, output, confidence = "RETURN MOVEMENT", "NO SIMULATED COMMAND", None
        else:
            detected, output, confidence = "UNPAIRED MOVEMENT", "UNKNOWN MOVEMENT", None
        rows.append((event, detected, output, confidence))
    return rows


class EOGDemo(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.title("EOG Recorded-Data Gesture Demo")
        self.geometry("1180x820")
        self.minsize(900, 640)
        self.fs = float(args.fs)
        self.speed = max(1.0, float(args.speed))
        self.path_var = tk.StringVar(value=args.eog_mat or "")
        self.model_var = tk.StringVar(value=str(DEFAULT_MODEL))
        self.threshold_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Choose an EOG.mat recording. This demo is offline analysis with simulated playback.")
        self.state_var = tk.StringVar(value="READY")
        self.output_var = tk.StringVar(value="⏸️ NO MOVEMENT DETECTED")
        self.action_var = tk.StringVar(value="Waiting to process a recording")
        self.time_var = tk.StringVar(value="0.00 s")
        self.latency_var = tk.StringVar(value="Pipeline latency: not measured")
        self.summary_var = tk.StringVar(value="No recording processed yet")
        self.h = self.v = None
        self.selected_event = None
        self.event_by_iid = {}
        self.playing = False
        self.stop_requested = False
        self.load_thread = None
        self.result_queue = queue.Queue()
        self._build_ui()
        if self.path_var.get():
            self._set_threshold_for_path(self.path_var.get())
        self.after(100, self._poll_worker)

    def _build_ui(self):
        controls = ttk.Frame(self, padding=8)
        controls.pack(fill="x")
        ttk.Label(controls, text="Recording").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.path_var, width=72).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(controls, text="Browse…", command=self._browse_recording).grid(row=0, column=2, padx=3)
        ttk.Label(controls, text="Model").grid(row=1, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.model_var, width=72).grid(row=1, column=1, sticky="ew", padx=5)
        ttk.Button(controls, text="Browse…", command=self._browse_model).grid(row=1, column=2, padx=3)
        ttk.Label(controls, text="Trigger threshold (signal units/sample)").grid(row=2, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.threshold_var, width=14).grid(row=2, column=1, sticky="w", padx=5)
        ttk.Label(controls, text=f"fs {self.fs:g} Hz  ·  replay {self.speed:g}×  ·  dry-run only").grid(row=2, column=1, sticky="e", padx=5)
        buttons = ttk.Frame(controls)
        buttons.grid(row=0, column=3, rowspan=3, padx=12)
        self.start_button = ttk.Button(buttons, text="Start demo", command=self.start_demo)
        self.start_button.pack(fill="x", pady=3)
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop_demo, state="disabled")
        self.stop_button.pack(fill="x", pady=3)
        controls.columnconfigure(1, weight=1)

        ttk.Label(self, textvariable=self.status_var, padding=(10, 4), foreground="#174a7e").pack(fill="x")
        plot_frame = ttk.LabelFrame(self, text="Horizontal and vertical EOG · detected event markers", padding=6)
        plot_frame.pack(fill="both", expand=True, padx=8, pady=5)
        self.plot = tk.Canvas(plot_frame, background="white", highlightthickness=1, highlightbackground="#bbb")
        self.plot.pack(fill="both", expand=True)
        self.plot.bind("<Configure>", lambda _event: self._draw_plot())

        lower = ttk.Frame(self, padding=8)
        lower.pack(fill="x")
        state_box = ttk.LabelFrame(lower, text="Current simulated state", padding=8)
        state_box.pack(side="left", fill="y", padx=(0, 8))
        ttk.Label(state_box, textvariable=self.output_var, font=("Segoe UI", 24, "bold"),
                  wraplength=300).pack(anchor="w", pady=(2, 8))
        ttk.Label(state_box, text="Playback status:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(state_box, textvariable=self.state_var, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(state_box, textvariable=self.action_var, wraplength=230).pack(anchor="w", pady=(5, 0))
        ttk.Label(state_box, textvariable=self.time_var).pack(anchor="w", pady=(5, 0))
        ttk.Label(state_box, textvariable=self.latency_var, wraplength=230).pack(anchor="w", pady=(8, 0))
        summary = ttk.LabelFrame(self, text="Final results", padding=6)
        summary.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(summary, textvariable=self.summary_var).pack(anchor="w")
        ttk.Label(summary, text="Confidence values are uncalibrated classifier probabilities.",
                  foreground="#8b3c00").pack(anchor="w")

        events_box = ttk.LabelFrame(lower, text="Event history · actual inference output", padding=6)
        events_box.pack(side="left", fill="both", expand=True)
        columns = ("time", "detected", "output", "confidence")
        self.event_table = ttk.Treeview(events_box, columns=columns, show="headings", height=10)
        for col, title, width in (("time", "Time (s)", 75), ("detected", "Detected event", 145),
                                  ("output", "Predicted / simulated output", 255),
                                  ("confidence", "Confidence (uncalibrated)", 165)):
            self.event_table.heading(col, text=title)
            self.event_table.column(col, width=width, anchor="w")
        self.event_table.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(events_box, orient="vertical", command=self.event_table.yview)
        scroll.pack(side="right", fill="y")
        self.event_table.configure(yscrollcommand=scroll.set)
        self.event_table.bind("<<TreeviewSelect>>", self._on_event_selected)
        ttk.Label(self, text="OFFLINE / NONCAUSAL: zero-phase filtering uses future samples. Playback is simulated; no keyboard or mouse actions are sent.",
                  padding=(10, 6), foreground="#8b3c00").pack(fill="x")

    def _browse_recording(self):
        path = filedialog.askopenfilename(title="Select EOG recording", filetypes=[("MAT files", "*.mat"), ("All files", "*.*")])
        if path:
            self.path_var.set(path)
            self._set_threshold_for_path(path)

    def _browse_model(self):
        path = filedialog.askopenfilename(title="Select trained classifier", filetypes=[("Joblib model", "*.joblib"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)

    def _set_threshold_for_path(self, path):
        subject = Path(path).parent.name.upper()
        try:
            with DEFAULT_THRESHOLDS.open(newline="", encoding="utf-8") as stream:
                rows = csv.DictReader(stream)
                match = next((row for row in rows if row.get("subject", "").upper() == subject), None)
            if match:
                self.threshold_var.set(match["threshold"])
                self.status_var.set(f"{subject}: loaded the saved development calibration value. You can edit it. Inference reads EOG.mat only; this threshold table was derived offline using marker-defined calibration.")
        except (OSError, KeyError):
            pass

    def start_demo(self):
        if self.playing or (self.load_thread and self.load_thread.is_alive()):
            return
        path, model_path = self.path_var.get().strip(), self.model_var.get().strip()
        try:
            if not Path(path).is_file():
                raise ValueError("Select an existing EOG.mat recording first.")
            if not Path(model_path).is_file():
                raise ValueError("The trained classifier file was not found. Choose a valid .joblib model.")

            # Also load the saved subject threshold when a path was typed or
            # pasted directly instead of selected with Browse.
            if not self.threshold_var.get().strip():
                self._set_threshold_for_path(path)
            threshold_text = self.threshold_var.get().strip()
            if not threshold_text:
                raise ValueError(
                    "Trigger threshold is missing. Select an S1–S6 EOG.mat recording "
                    "to load its saved threshold, or enter a numeric threshold."
                )
            try:
                threshold = float(threshold_text)
            except ValueError as exc:
                raise ValueError("Trigger threshold must be a number, for example 8.94.") from exc
            if not np.isfinite(threshold) or threshold <= 2.0:
                raise ValueError("Trigger threshold must be finite and greater than the 2.0 resting threshold.")
        except (ValueError, TypeError) as exc:
            self._show_error(str(exc))
            return
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.stop_requested = False
        self.status_var.set("PROCESSING EOG RECORDING…")
        self.state_var.set("PROCESSING")
        self.output_var.set("PROCESSING EOG…")
        self.selected_event = None
        self.summary_var.set("Processing EOG signal through preprocessing, detection, pairing, and classification…")
        for item in self.event_table.get_children():
            self.event_table.delete(item)
        self.load_thread = threading.Thread(target=self._process_recording,
                                            args=(path, model_path, threshold), daemon=True)
        self.load_thread.start()

    def _process_recording(self, path, model_path, threshold):
        started = time.perf_counter()
        try:
            # Deliberately load only the EOG variable from the chosen MAT file.
            mat = loadmat(path, variable_names=["EOG"])
            if "EOG" not in mat:
                raise ValueError("Selected MAT file has no 'EOG' variable.")
            eog = np.asarray(mat["EOG"], dtype=float)
            if eog.ndim != 2 or 2 not in eog.shape:
                raise ValueError(f"Expected EOG shape (2, N) or (N, 2); got {eog.shape}.")
            if eog.shape[0] != 2:
                eog = eog.T
            if eog.shape[1] < 4 or not np.isfinite(eog).any():
                raise ValueError("EOG recording is empty or contains no finite samples.")
            classifier = joblib.load(model_path)
            result = predict_eye_events(
                eog[0], eog[1], sampling_rate=self.fs,
                velocity_trigger_threshold=threshold, resting_threshold=2.0,
                classifier=classifier,
            )
            elapsed = time.perf_counter() - started
            self.result_queue.put(("success", {
                "path": path, "h": eog[0], "v": eog[1], "result": result,
                "elapsed": elapsed,
                "supported_directions": [str(label) for label in getattr(classifier, "classes_", [])],
            }))
        except Exception as exc:  # Surface corrupt input and model errors in the UI.
            self.result_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll_worker(self):
        try:
            status, payload = self.result_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_worker)
            return
        if status == "error":
            self.playing = False
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self._show_error(payload)
        elif self.stop_requested:
            self.playing = False
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.status_var.set("Stopped after offline inference completed. No commands were executed.")
        else:
            self.h, self.v = payload["h"], payload["v"]
            result = payload["result"]
            movement_events = result["events"]
            predictions = result["classification"] or []
            self.event_rows = build_event_rows(result)
            self.event_table_items = {}
            self.event_by_iid = {}
            for index, (event, detected, output, confidence) in enumerate(self.event_rows):
                confidence_text = (f"{float(confidence):.3f} · uncalibrated"
                                   if confidence is not None else "—")
                item = self.event_table.insert("", "end", iid=f"event-{index}", values=(
                    f"{event['start_sample'] / self.fs:.2f}", detected, output, confidence_text,
                ))
                self.event_table_items[int(event["start_sample"])] = item
                self.event_by_iid[item] = event
            self.n_samples = self.h.size
            self.play_sample = 0
            duration = self.n_samples / self.fs
            self.latency_var.set(f"Inference: {payload['elapsed']:.2f} s for {duration:.1f} s recording")
            diagnostics = result["diagnostics"]
            unclassified = max(0, len(result["pairs"]) - len(predictions))
            self.summary_var.set(
                f"Movement candidates: {len(movement_events)}  |  Pairs: {len(result['pairs'])} "
                f"({2 * len(result['pairs'])} movements)  |  Classified forward events: {len(predictions)}  |  "
                f"Unclassified pairs: {unclassified}  |  Unpaired movements: {len(result['unmatched_events'])}  |  "
                f"Blinks rejected: {len(result['rejected_blinks'])}  |  Short events rejected: {len(result['rejected_short'])}  |  "
                f"Model classes: {', '.join(payload['supported_directions']) or 'unavailable'}  |  "
                f"Trigger windows: {diagnostics.get('n_trigger_windows', 0)}"
            )
            if not self.event_rows:
                self.status_var.set("⏸️ NO MOVEMENT DETECTED · waiting for next event")
                self.state_var.set("NO MOVEMENT DETECTED")
                self.output_var.set("⏸️ NO MOVEMENT DETECTED")
            else:
                self.status_var.set(
                    f"WAITING FOR NEXT EVENT · {len(movement_events)} movements, "
                    f"{len(result['rejected_blinks'])} blinks · simulated replay at {self.speed:g}×"
                )
                self.state_var.set("WAITING FOR NEXT EVENT")
                self.output_var.set("WAITING FOR NEXT EVENT")
            self.playing = True
            self.stop_button.configure(state="normal")
            self.start_button.configure(state="disabled")
            self._tick_playback()
        self.after(100, self._poll_worker)

    def _tick_playback(self):
        if not self.playing:
            return
        if self.play_sample >= self.n_samples:
            self.stop_demo(completed=True)
            return
        chunk = max(1, int(self.fs * 0.10 * self.speed))
        previous, self.play_sample = self.play_sample, min(self.n_samples, self.play_sample + chunk)
        active = next(((event, detected, output, confidence) for event, detected, output, confidence in self.event_rows
                       if event["start_sample"] <= self.play_sample < event["end_sample"]), None)
        if active:
            event, detected, output, confidence = active
            if detected == "EYE MOVEMENT" and output in DIRECTION_OUTPUTS.values():
                direction = next(key for key, value in DIRECTION_OUTPUTS.items() if value == output)
                self.output_var.set(DIRECTION_LABELS[direction])
                self.state_var.set("MOVEMENT DETECTED")
            elif detected == "BLINK":
                self.output_var.set("👁️ BLINK DETECTED")
                self.state_var.set("BLINK DETECTED")
            elif detected in ("RETURN MOVEMENT", "UNPAIRED MOVEMENT"):
                self.output_var.set("UNKNOWN MOVEMENT" if detected == "UNPAIRED MOVEMENT" else "RETURN MOVEMENT")
                self.state_var.set("MOVEMENT DETECTED")
            else:
                self.output_var.set(output)
                self.state_var.set("EVENT DETECTED")
            confidence_text = (f" · confidence {float(confidence):.3f} (uncalibrated)"
                               if confidence is not None else "")
            self.action_var.set(f"{detected} at {event['start_sample'] / self.fs:.2f} s{confidence_text}")
            start = int(event["start_sample"])
            if previous <= start < self.play_sample:
                iid = self.event_table_items.get(start)
                if iid:
                    self.event_table.selection_set(iid)
                    self.event_table.see(iid)
            self.status_var.set("BLINK DETECTED" if detected == "BLINK" else
                                "DETECTING MOVEMENT" if detected in ("EYE MOVEMENT", "RETURN MOVEMENT") else
                                "UNKNOWN MOVEMENT")
        else:
            self.state_var.set("NO MOVEMENT DETECTED")
            self.output_var.set("⏸️ NO MOVEMENT DETECTED")
            self.action_var.set("Waiting for next event")
            self.status_var.set("WAITING FOR NEXT EVENT · simulated replay")
        self.time_var.set(f"{self.play_sample / self.fs:.2f} / {self.n_samples / self.fs:.2f} s")
        self._draw_plot()
        self.after(50, self._tick_playback)

    def _draw_plot(self):
        if self.h is None or self.v is None:
            return
        canvas = self.plot
        canvas.delete("all")
        width, height = max(10, canvas.winfo_width()), max(10, canvas.winfo_height())
        selected = self.selected_event
        if selected is not None:
            padding = int(self.fs)
            start = max(0, int(selected["start_sample"]) - padding)
            end = min(self.n_samples, int(selected["end_sample"]) + padding)
        else:
            visible = int(self.fs * 10)
            end = max(1, min(self.play_sample if self.playing else self.n_samples, self.n_samples))
            start = max(0, end - visible)
        a, b = self.h[start:end], self.v[start:end]
        if not len(a):
            return
        mid = height / 2
        canvas.create_text(8, 8, text="H EOG", anchor="nw", fill="#2457a6")
        canvas.create_text(8, mid + 8, text="V EOG", anchor="nw", fill="#a64b24")
        if selected is not None:
            canvas.create_text(width - 8, 8,
                               text=f"Selected event · {selected['start_sample'] / self.fs:.2f} s · ±1 s context",
                               anchor="ne", fill="#202124")
        canvas.create_line(0, mid, width, mid, fill="#bbb")
        stride = max(1, int(math.ceil(len(a) / max(2, width))))
        xs = np.arange(0, len(a), stride)
        for values, top, bottom, color in ((a, 24, mid - 8, "#2457a6"),
                                           (b, mid + 24, height - 12, "#a64b24")):
            section = values[::stride]
            scale = np.nanpercentile(np.abs(values), 98) if np.isfinite(values).any() else 1.0
            scale = max(float(scale), 1e-9)
            points = []
            for x, value in zip(xs, section):
                y = (top + bottom) / 2 - (value / scale) * (bottom - top) * 0.45
                points.extend((float(x) / max(1, len(a) - 1) * width, y))
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=1)
        for event, detected, _output, _confidence in self.event_rows:
            sample = event["start_sample"]
            if start <= sample < end:
                x = (sample - start) / max(1, end - start) * width
                color = "#b3261e" if detected == "BLINK" else "#12805c" if detected == "EYE MOVEMENT" else "#888"
                is_selected = selected is not None and event is selected
                canvas.create_line(x, 16, x, height - 10, fill=color,
                                   width=3 if is_selected else 1, dash=() if is_selected else (3, 3))
                canvas.create_text(x + 3, 18, text=detected, anchor="nw", fill=color)

    def _on_event_selected(self, _event=None):
        selection = self.event_table.selection()
        self.selected_event = self.event_by_iid.get(selection[0]) if selection else None
        if self.selected_event is not None:
            self.time_var.set(f"Selected event: {self.selected_event['start_sample'] / self.fs:.2f} s")
        self._draw_plot()

    def stop_demo(self, completed=False):
        self.playing = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.state_var.set("PLAYBACK COMPLETE" if completed else "PLAYBACK STOPPED")
        self.output_var.set("PLAYBACK COMPLETE" if completed else "PLAYBACK STOPPED")
        self.action_var.set("Waiting for next event")
        if completed:
            self.status_var.set("PLAYBACK COMPLETE · no computer actions were executed")
        elif self.load_thread and self.load_thread.is_alive():
            self.stop_requested = True
            self.start_button.configure(state="disabled")
            self.status_var.set("Stopping requested; the current offline inference call cannot be interrupted.")
        else:
            self.status_var.set("PLAYBACK STOPPED · no computer actions were executed")

    def _show_error(self, message):
        self.status_var.set(f"Error: {message}")
        self.state_var.set("ERROR")
        self.output_var.set("PROCESSING ERROR")
        self.summary_var.set(f"Processing failed: {message}")
        messagebox.showerror("EOG demo error", message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eog-mat", help="optional initial recording, e.g. ../DATASET/S1/EOG.mat")
    parser.add_argument("--fs", type=float, default=256.0)
    parser.add_argument("--speed", type=float, default=50.0,
                        help="simulated playback speed factor; default 50x")
    args = parser.parse_args()
    EOGDemo(args).mainloop()


if __name__ == "__main__":
    main()
