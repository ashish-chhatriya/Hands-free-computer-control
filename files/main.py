"""Main controller for the EOG gaze-gesture pipeline.

load data -> analyze raw EOG -> remove drift -> segment events -> extract features
-> label gestures -> train/evaluate ML (LOSO) -> save plots/results -> simulate commands
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_subject, load_all_subjects, SUBJECTS
from src.preprocessing import preprocess_subject
from src.segmentation import segment_all_subjects
from src.features import build_feature_dataset, TARGET_COLUMNS
from src.labels import assign_directional_labels, get_ml_ready_dataset, THRESHOLD
from src.ml_model import build_random_forest, build_svm, get_feature_columns
from src.evaluation import (
    leave_one_subject_out,
    compute_confusion_matrix,
    compute_per_class_metrics,
    fit_full_model_for_importance,
    get_feature_importance,
)
from src.command_mapping import map_gesture_to_command

# settings
FS = 256
DATA_PATH = "C:\\Users\\ASHISH\\Desktop\\acc_project\\DATASET\\"

SUBJECT = "S1"                   
SUBJECTS_TO_PROCESS = SUBJECTS 
SHOW_PLOTS = True             
SAVE_PLOTS = True
RESULTS_DIR = "results"
PLOTS_DIR = "plots"

def banner(title):
    print("\n" + "=" * 55)
    print(f"{title:^55}")
    print("=" * 55)

def angle_range(values):
    """(min, max) rounded to 2 decimals, or (nan, nan) if there are no values."""
    if len(values) == 0:
        return np.nan, np.nan
    return round(float(np.min(values)), 2), round(float(np.max(values)), 2)

def analyze_subject(subject, data=None, data_path=DATA_PATH, threshold=THRESHOLD,
                    show=SHOW_PLOTS, save_plots=SAVE_PLOTS, plots_dir=PLOTS_DIR):
    """Descriptive analysis of one subject (raw signals only): counts, gaze ranges, distributions, plots."""
    if data is None:
        data = load_subject(subject, data_path)
    eog = data["EOG"]
    control = data["ControlSignal"]
    target = data["TargetGA"]
    h_eog = data["horizontal_eog"]
    v_eog = data["vertical_eog"]

    banner(f"EOG DATASET ANALYSIS - {subject}")
    print("\nDataset information")
    print("-" * 55)
    print("Subject                :", subject)
    print("Sampling frequency     :", FS, "Hz")
    print("EOG shape              :", eog.shape)
    print("Horizontal EOG samples :", len(h_eog))
    print("Vertical EOG samples   :", len(v_eog))
    print("Control signal samples :", len(control))
    print("TargetGA shape         :", target.shape)

    # control signal: 1 = forward saccade, 2 = return saccade, 3 = blink
    banner("CONTROL SIGNAL ANALYSIS")

    forward_samples = int(np.sum(control == 1))
    return_samples = int(np.sum(control == 2))
    blink_samples = int(np.sum(control == 3))

    print("\nSample counts")
    print("-" * 55)
    print("Forward saccade samples :", forward_samples)
    print("Return saccade samples  :", return_samples)
    print("Blink samples           :", blink_samples)

    # one gesture = one run of identical values, so count runs instead of samples
    run_starts = np.r_[0, np.where(np.diff(control) != 0)[0] + 1]
    run_values = control[run_starts]
    forward_count = int(np.sum(run_values == 1))
    return_count = int(np.sum(run_values == 2))
    blink_count = int(np.sum(run_values == 3))

    print("\nGesture occurrences")
    print("-" * 55)
    print("Forward saccades :", forward_count)
    print("Return saccades  :", return_count)
    print("Blinks           :", blink_count)

    # target gaze: drop the [0, 0] rows (return to centre)
    h_target, v_target = target[:, 0], target[:, 1]
    valid = ~((h_target == 0) & (v_target == 0))
    h_target, v_target = h_target[valid], v_target[valid]

    banner("TARGET GAZE ANALYSIS")
    print("\nNumber of target locations:", len(h_target))

    h_min, h_max = angle_range(h_target)
    v_min, v_max = angle_range(v_target)

    print("\nHorizontal angle range:")
    print("Minimum:", h_min, "degrees")
    print("Maximum:", h_max, "degrees")
    print("\nVertical angle range:")
    print("Minimum:", v_min, "degrees")
    print("Maximum:", v_max, "degrees")

    # centre region is +/- threshold degrees
    left_count = int(np.sum(h_target < -threshold))
    right_count = int(np.sum(h_target > threshold))
    centre_count = len(h_target) - left_count - right_count

    banner("HORIZONTAL GAZE DISTRIBUTION")
    print(f"\nUsing ±{threshold} degrees as the centre region:")
    print("Left   :", left_count)
    print("Centre :", centre_count)
    print("Right  :", right_count)
    print("Total  :", left_count + centre_count + right_count)

    up_count = int(np.sum(v_target > threshold))
    down_count = int(np.sum(v_target < -threshold))
    vertical_centre_count = len(v_target) - up_count - down_count

    banner("VERTICAL GAZE DISTRIBUTION")
    print(f"\nUsing ±{threshold} degrees as the centre region:")
    print("Up     :", up_count)
    print("Centre :", vertical_centre_count)
    print("Down   :", down_count)
    print("Total  :", up_count + vertical_centre_count + down_count)

    # plots (first 4 seconds of signal)
    t = np.arange(len(h_eog)) / FS
    n = 4 * FS
    figs = {}

    fig = plt.figure(figsize=(12, 7))
    for i, (name, sig) in enumerate([("Horizontal", h_eog), ("Vertical", v_eog)], start=1):
        plt.subplot(2, 1, i)
        plt.plot(t[:n], sig[:n])
        plt.title(f"{subject} - {name} EOG Signal")
        plt.xlabel("Time (s)"); plt.ylabel("Amplitude"); plt.grid(True)
    plt.tight_layout()
    figs["eog_signals"] = fig

    fig = plt.figure(figsize=(12, 4))
    plt.plot(t[:n], control[:n])
    plt.yticks([1, 2, 3], ["Forward Saccade", "Return Saccade", "Blink"])
    plt.xlabel("Time (s)"); plt.ylabel("Gesture")
    plt.title(f"{subject} - Control Signal"); plt.grid(True)
    plt.tight_layout()
    figs["control_signal"] = fig

    fig = plt.figure(figsize=(8, 7))
    plt.scatter(h_target, v_target, alpha=0.7)
    plt.axhline(0, linestyle="--"); plt.axvline(0, linestyle="--")
    plt.xlabel("Horizontal gaze angle (degrees)")
    plt.ylabel("Vertical gaze angle (degrees)")
    plt.title(f"{subject} - Target Gaze Locations"); plt.grid(True)
    plt.tight_layout()
    figs["target_gaze"] = fig

    bar_specs = [
        ("horizontal", ["Left", "Centre", "Right"], [left_count, centre_count, right_count]),
        ("vertical", ["Up", "Centre", "Down"], [up_count, vertical_centre_count, down_count]),
    ]
    for name, labels, counts in bar_specs:
        fig = plt.figure(figsize=(7, 5))
        plt.bar(labels, counts)
        plt.title(f"{subject} - {name.capitalize()} Gaze Distribution")
        plt.xlabel("Gaze direction"); plt.ylabel("Number of target locations")
        plt.grid(axis="y"); plt.tight_layout()
        figs[f"{name}_distribution"] = fig

    if save_plots:
        os.makedirs(plots_dir, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(os.path.join(plots_dir, f"{subject}_{name}.png"), dpi=150)

    if show:
        # only pop up the EOG signals and target gaze figures; the rest are saved only
        for name in ("control_signal", "horizontal_distribution", "vertical_distribution"):
            plt.close(figs[name])
        plt.show()
    plt.close("all")

    return {
        "subject": subject,
        "n_eog_samples": len(h_eog),
        "forward_saccade_samples": forward_samples,
        "return_saccade_samples": return_samples,
        "blink_samples": blink_samples,
        "forward_saccade_count": forward_count,
        "return_saccade_count": return_count,
        "blink_count": blink_count,
        "n_target_locations": len(h_target),
        "h_angle_min": h_min, "h_angle_max": h_max,
        "v_angle_min": v_min, "v_angle_max": v_max,
        "left_count": left_count, "centre_count": centre_count, "right_count": right_count,
        "up_count": up_count, "vertical_centre_count": vertical_centre_count, "down_count": down_count,
    }


def plot_preprocessing(sdata, subject, plots_dir, save_plots, seconds=20):
    """Raw vs drift-removed EOG. Saved for documentation, never shown interactively."""
    if not save_plots:
        return
    n = min(seconds * FS, len(sdata["horizontal_eog"]))
    t = np.arange(n) / FS
    fig = plt.figure(figsize=(12, 7))
    for i, (name, raw, proc) in enumerate([("Horizontal", "horizontal_eog", "horizontal_eog_proc"),
                                           ("Vertical", "vertical_eog", "vertical_eog_proc")], start=1):
        plt.subplot(2, 1, i)
        plt.plot(t, sdata[raw][:n], label="raw", alpha=0.7)
        plt.plot(t, sdata[proc][:n], label="drift removed")
        plt.title(f"{subject} - {name} EOG: raw vs baseline-drift removed")
        plt.xlabel("Time (s)"); plt.ylabel("Amplitude"); plt.grid(True); plt.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"{subject}_preprocessing.png"), dpi=150)
    plt.close(fig)


def run_offline_simulation(labeled_df, ml_df, feature_cols, results_dir, fs=FS):
    """Replay one held-out subject's events in time order against a model trained on the other subjects.

    Event boundaries come from the recorded ControlSignal (stands in for a gesture detector);
    the direction of each forward saccade is predicted from EOG features only.
    """
    sim_subject = sorted(ml_df["subject"].unique())[-1]
    train_df = ml_df[ml_df["subject"] != sim_subject]
    stream = (labeled_df[labeled_df["subject"] == sim_subject]
              .sort_values("start_sample").reset_index(drop=True))
    if train_df.empty or stream.empty:
        print("[WARN] Not enough data to run the offline real-time simulation.")
        return None

    # trees don't need feature scaling, so the model is fit on the raw features
    model = build_random_forest().fit(train_df[feature_cols].values, train_df["direction_label"].values)

    # predict every forward saccade in one call rather than one call per event
    fwd = stream[stream["event_type"] == "FORWARD"]
    preds = {}
    if not fwd.empty:
        preds = dict(zip(fwd.index, model.predict(fwd[feature_cols].values.astype(float))))

    print(f"Simulating subject {sim_subject} ({len(stream)} events in recorded order), "
          f"model trained on all other subjects:\n")
    rows = []
    for idx, ev in stream.iterrows():
        t = ev["start_sample"] / fs
        rec = {"subject": sim_subject, "trial_id": ev["trial_id"], "time_s": round(t, 3),
               "event_type": ev["event_type"], "predicted": None, "command": None,
               "true_label": ev["direction_label"]}
        if ev["event_type"] == "FORWARD":
            pred = preds[idx]
            rec["predicted"] = pred
            rec["command"] = map_gesture_to_command(pred, execute=False, verbose=False)
            true = ev["direction_label"]
            if pd.isna(true) or true == "CENTER":
                tag = ""
            else:
                tag = "  [correct]" if true == pred else f"  [true: {true}]"
            print(f"  t={t:8.2f}s  forward saccade -> {pred:<5} -> {rec['command']}{tag}")
        elif ev["event_type"] == "BLINK":
            rec["command"] = map_gesture_to_command("BLINK", execute=False, verbose=False)
            print(f"  t={t:8.2f}s  blink            -> {rec['command']}")
        else:
            print(f"  t={t:8.2f}s  return saccade   -> (no command)")
        rows.append(rec)

    sim_df = pd.DataFrame(rows)
    out_path = os.path.join(results_dir, "realtime_simulation.csv")
    sim_df.to_csv(out_path, index=False)

    scored = sim_df[sim_df["event_type"].eq("FORWARD") & sim_df["true_label"].isin(["LEFT", "RIGHT", "UP", "DOWN"])]
    if len(scored):
        print(f"\nSimulation direction accuracy on {sim_subject}: "
              f"{(scored['predicted'] == scored['true_label']).mean():.4f} ({len(scored)} labelled forward saccades)")
    print(f"[SAVED] {out_path}")
    return sim_df


def save_confusion_plot(cm_df, title, path, show=False):
    fig = plt.figure(figsize=(6, 5))
    plt.imshow(cm_df.values, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(cm_df.shape[1]), cm_df.columns)
    plt.yticks(range(cm_df.shape[0]), cm_df.index)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title(title)
    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            plt.text(j, i, str(cm_df.values[i, j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def print_loso(title, per_subject, overall):
    banner(title)
    print(per_subject.to_string(index=False))
    print("\nOverall (pooled across folds):")
    for k, v in overall.items():
        print(f"  {k}: {v}")


def evaluate_model(name, tag, builder, ml_df, feature_cols, results_dir, plots_dir,
                   show=False, cm_csv=None):
    """Run LOSO for one model and save its metrics, confusion matrix CSV and plot.

    Returns (overall metrics dict, pooled predictions).
    """
    per_subject, overall, y_true, y_pred, class_labels = leave_one_subject_out(
        ml_df, feature_cols, "direction_label", "subject", builder
    )
    print_loso(f"{name.upper()} - LEAVE-ONE-SUBJECT-OUT", per_subject, overall)
    per_subject.to_csv(os.path.join(results_dir, f"classification_results_{tag}.csv"), index=False)
    pd.DataFrame([overall]).to_csv(os.path.join(results_dir, f"overall_results_{tag}.csv"), index=False)
    compute_per_class_metrics(y_true, y_pred, class_labels).to_csv(
        os.path.join(results_dir, f"per_class_metrics_{tag}.csv"), index=False)

    cm_df = compute_confusion_matrix(y_true, y_pred, class_labels)
    cm_path = os.path.join(results_dir, cm_csv or f"confusion_matrix_{tag}.csv")
    cm_df.to_csv(cm_path)
    save_confusion_plot(cm_df, f"{name} - Confusion Matrix (pooled LOSO)",
                        os.path.join(plots_dir, f"confusion_matrix_{tag}.png"), show=show)
    print(f"\nConfusion matrix (rows=true, cols=predicted):\n{cm_df}")
    print(f"[SAVED] {cm_path}")
    return overall, y_pred


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default=DATA_PATH)
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--plots-dir", default=PLOTS_DIR)
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="centre region +/- degrees")
    ap.add_argument("--no-show", action="store_true", help="do not open plot windows")
    ap.add_argument("--no-view", action="store_true", help="skip the final EOG prediction viewer")
    args = ap.parse_args(argv)

    show = SHOW_PLOTS and not args.no_show
    results_dir, plots_dir, threshold = args.results_dir, args.plots_dir, args.threshold
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    if not show:
        plt.switch_backend("Agg")

    # load all subjects
    all_subject_data = load_all_subjects(SUBJECTS_TO_PROCESS, args.data_path)
    if not all_subject_data:
        print("\n[ERROR] No subjects could be loaded from", args.data_path)
        print(f"Check that S1..S6 exist under {args.data_path} and contain "
              "EOG.mat, ControlSignal.mat, TargetGA.mat.")
        return 1

    detail_subject = SUBJECT if SUBJECT in all_subject_data else next(iter(all_subject_data))
    if detail_subject != SUBJECT:
        print(f"[WARN] {SUBJECT} not available; using {detail_subject} for the detailed visualization")

    # raw-signal analysis; only the detail subject opens plot windows
    summaries = []
    order = [detail_subject] + [s for s in all_subject_data if s != detail_subject]
    for subject in order:
        try:
            summaries.append(analyze_subject(subject, data=all_subject_data[subject], threshold=threshold,
                                             show=show and subject == detail_subject,
                                             save_plots=SAVE_PLOTS, plots_dir=plots_dir))
        except Exception as e:
            print(f"[WARN] Could not analyze {subject}: {e}")
    if summaries:
        summary_path = os.path.join(results_dir, "subject_summary.csv")
        pd.DataFrame(summaries).sort_values("subject").to_csv(summary_path, index=False)
        print(f"\n[SAVED] {summary_path}")

    # baseline-drift removal (raw signals are kept alongside the processed ones)
    for sdata in all_subject_data.values():
        preprocess_subject(sdata, fs=FS)
    plot_preprocessing(all_subject_data[detail_subject], detail_subject, plots_dir, SAVE_PLOTS)

    # segment events from ControlSignal and verify the TargetGA matching
    all_trials = segment_all_subjects(all_subject_data, fs=FS, threshold=threshold)
    print(f"\n[INFO] Total segmented events across all subjects: {len(all_trials)}")
    match_path = os.path.join(results_dir, "target_matching_report.csv")
    pd.DataFrame([s["target_match_report"] for s in all_subject_data.values()]).to_csv(match_path, index=False)
    print(f"[SAVED] {match_path}")

    # EOG features from the drift-removed signals (saved copy has no TargetGA columns)
    feature_df = build_feature_dataset(all_trials, fs=FS, use_processed=True)
    saved_features = feature_df.drop(columns=TARGET_COLUMNS)
    feature_path = os.path.join(results_dir, "feature_dataset.csv")
    saved_features.to_csv(feature_path, index=False)
    print(f"[SAVED] {feature_path}  (shape={saved_features.shape})")

    # directional labels for forward saccades (verified target matches only)
    labeled_df = assign_directional_labels(feature_df, threshold=threshold)
    fwd = labeled_df[labeled_df["event_type"] == "FORWARD"]
    audit_cols = ["subject", "trial_id", "start_sample", "end_sample", "target_row", "target_h", "target_v",
                  "target_matched", "defl_h", "defl_v", "sign_ok_h", "sign_ok_v", "direction_label"]
    audit_path = os.path.join(results_dir, "forward_event_target_matching.csv")
    fwd[audit_cols].to_csv(audit_path, index=False)
    print(f"[SAVED] {audit_path}")

    ml_df = get_ml_ready_dataset(labeled_df, drop_center=True)
    print(f"\n[INFO] ML-ready trials (forward saccades, labeled LEFT/RIGHT/UP/DOWN): {len(ml_df)}")
    if not ml_df.empty:
        print(ml_df["direction_label"].value_counts())

    if ml_df.empty or ml_df["subject"].nunique() < 2:
        print("\n[WARN] Not enough verified, labeled, multi-subject data to run LOSO classification. "
              "See results/target_matching_report.csv for why matching was rejected. Stopping before ML.")
        return 1

    feature_cols = get_feature_columns(ml_df)
    print(f"[INFO] Using {len(feature_cols)} EOG-derived features (no TargetGA, "
          f"no ControlSignal, no subject ID).")

    # Random Forest, subject-independent LOSO (keeps the original confusion_matrix.csv name)
    rf_overall, rf_pred = evaluate_model("Random Forest", "rf", build_random_forest, ml_df, feature_cols,
                                         results_dir, plots_dir, show=show, cm_csv="confusion_matrix.csv")

    # feature importance from one RF fit on all labeled trials (never used for accuracy)
    full_rf = fit_full_model_for_importance(ml_df, feature_cols, "direction_label", build_random_forest)
    importance = get_feature_importance(full_rf, feature_cols)
    importance_path = os.path.join(results_dir, "feature_importance.csv")
    importance.to_csv(importance_path, header=["importance"])
    print(f"[SAVED] {importance_path}")
    fig_fi = plt.figure(figsize=(8, 6))
    importance.sort_values().plot(kind="barh")
    plt.title("Random Forest Feature Importance (fit on all subjects)")
    plt.xlabel("Importance")
    plt.tight_layout()
    fig_fi.savefig(os.path.join(plots_dir, "feature_importance_rf.png"), dpi=150)
    if show:
        plt.show()
    plt.close(fig_fi)

    # SVM comparison, same features and same LOSO protocol
    svm_overall, _ = evaluate_model("SVM", "svm", build_svm, ml_df, feature_cols, results_dir, plots_dir)

    comparison_path = os.path.join(results_dir, "model_comparison.csv")
    pd.DataFrame([{"model": "RandomForest", **rf_overall},
                  {"model": "SVM", **svm_overall}]).to_csv(comparison_path, index=False)
    print(f"\n[SAVED] {comparison_path}")

    # command mapping demo (no real cursor control)
    banner("COMMAND MAPPING - DEMO MODE")
    for pred in list(rf_pred[:5]) + ["BLINK"]:
        map_gesture_to_command(pred, execute=False)

    # offline "real-time" simulation
    banner("OFFLINE REAL-TIME SIMULATION")
    run_offline_simulation(labeled_df, ml_df, feature_cols, results_dir)

    # Show the separately evaluated pooled LOSO result from saved held-out
    # predictions; never build this matrix from the baseline models above.
    if show:
        from compile_loso_confusion import main as compile_loso_main

        project_dir = os.path.dirname(os.path.abspath(__file__))
        compiled_dir = os.path.join(project_dir, "results", "final_evaluation", "compiled_loso")
        code = compile_loso_main([
            "--input-dir", os.path.join(compiled_dir, "fold_evaluation"),
            "--output-dir", compiled_dir,
            "--model", "ExtraTrees",
            "--data-path", os.path.abspath(args.data_path),
        ])
        if code:
            print("[ERROR] Could not display the saved pooled LOSO confusion matrix.")
            return code

    if not args.no_view:
        try:
            from view_all_subjects import run_viewer
            run_viewer(args.data_path)
        except Exception as exc:
            print(f"[viewer] could not start: {exc}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
