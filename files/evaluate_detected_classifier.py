"""Evaluate direction models on v2 detector windows with LOSO and grouped trials.

Ground truth is used offline only: the first ten saccade marker runs set a
development calibration threshold and are excluded from scoring; one-to-one
matched forward detector candidates receive TargetGA labels for training and
evaluation. Neither marker array is passed to the detector or inference API.

Run from files/:
    python evaluate_detected_classifier.py --data-path ../DATASET --trigger-threshold 5.0

The fixed-threshold option keeps held-out event detection independent of that
subject's ControlSignal markers. Ground truth is still used offline to label
training examples and align/score held-out predictions.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import SUBJECTS, load_subject
from src.features import FEATURE_SETS, extract_event_feature_vector
from src.labels import THRESHOLD, label_from_target
from src.ml_model import build_extra_trees, build_random_forest, build_svm
from src.pairing import pair_forward_returns
from src.preprocessing_v2 import preprocess_subject
from src.segmentation_v2 import detect_velocity_events, find_control_runs
from calibrate_velocity_thresholds import calibrate_subject_threshold
from evaluate_detector_v2 import (MATCH_RULE, annotate_reference_pairs,
                                  match_intervals, metric_counts)
from evaluate_peak_phase_sweep import peak_phase_matches

FS = 256
CALIBRATION_MOVEMENTS = 10
CLASSES = ["DOWN", "LEFT", "RIGHT", "UP"]
MODEL_BUILDERS = {"RandomForest": build_random_forest, "SVM": build_svm,
                  "ExtraTrees": build_extra_trees}


def event_feature_vector(event, feature_set="baseline16"):
    return extract_event_feature_vector(event["h"], event["v"], fs=FS,
                                        feature_set=feature_set)


def prepare_subject(subject, data_path, resting_threshold=1.0,
                    match_rule="interval_iou", feature_set="baseline16",
                    trigger_threshold=None):
    loaded = load_subject(subject, data_path)
    runs = find_control_runs(loaded["ControlSignal"])
    if trigger_threshold is None:
        movement_runs = [(start, end, code) for start, end, code in runs if code in (1, 2)]
        calibration_end = movement_runs[CALIBRATION_MOVEMENTS - 1][1]
        calibration_data = {
            "subject": subject,
            "horizontal_eog": loaded["horizontal_eog"],
            "vertical_eog": loaded["vertical_eog"],
            "ControlSignal": loaded["ControlSignal"],
        }
        preprocess_subject(calibration_data, fs=FS)
        calibration = calibrate_subject_threshold(
            calibration_data, fs=FS, first_movements=CALIBRATION_MOVEMENTS, percentile=95
        )
        high_threshold = calibration["threshold"]
    else:
        calibration_end = 0
        high_threshold = float(trigger_threshold)

    # This detector dictionary intentionally has no ControlSignal or TargetGA.
    detector_data = {
        "subject": subject,
        "horizontal_eog": loaded["horizontal_eog"],
        "vertical_eog": loaded["vertical_eog"],
        "velocity_trigger_threshold": high_threshold,
    }
    preprocess_subject(detector_data, fs=FS)
    events = detect_velocity_events(detector_data, fs=FS, resting_threshold=resting_threshold)
    for event in events:
        event.pop("event_type", None)
        event.pop("pair_id", None)
    pairing = pair_forward_returns(events, fs=FS, min_gap_seconds=0.15,
                                   max_gap_seconds=1.75, require_opposite=False)

    references_all = annotate_reference_pairs(runs)
    targets = np.asarray(loaded["TargetGA"], dtype=float)
    target_rows = np.flatnonzero(~(np.isclose(targets[:, 0], 0) & np.isclose(targets[:, 1], 0)))
    reference_forward_all = [ref for ref in references_all if ref["event_code"] == 1]
    if len(reference_forward_all) != len(target_rows):
        raise ValueError(f"{subject}: {len(reference_forward_all)} forward phases do not match "
                         f"{len(target_rows)} non-zero target rows")
    for ordinal, ref in enumerate(reference_forward_all):
        target_row = int(target_rows[ordinal])
        target_h, target_v = targets[target_row]
        ref["target_row"] = target_row
        ref["target_h"] = float(target_h)
        ref["target_v"] = float(target_v)
        ref["direction_label"] = label_from_target(target_h, target_v, THRESHOLD)

    references = [ref for ref in references_all
                  if ref["event_code"] in (1, 2) and ref["start_sample"] >= calibration_end]
    eval_events = [event for event in events if event["start_sample"] >= calibration_end]
    if match_rule == "peak_in_phase":
        local_match = peak_phase_matches(
            eval_events, references, detector_data["velocity_magnitude"]
        )
    else:
        local_match = match_intervals(eval_events, references)
    event_to_reference = {
        id(eval_events[pred_i]): references[ref_i]
        for pred_i, ref_i in local_match.items()
    }

    # Valid training examples are predicted-forward windows aligned to a
    # reference-forward interval, then labeled from its validated TargetGA row.
    training_rows = []
    for event in eval_events:
        ref = event_to_reference.get(id(event))
        if event.get("event_type") != "FORWARD" or ref is None or ref["event_code"] != 1:
            continue
        label = ref["direction_label"]
        if label in CLASSES:
            training_rows.append({
                "subject": subject, "trial_group": int(ref["pair_id"]),
                "event": event, "feature": event_feature_vector(event, feature_set),
                "label": label, "target_row": ref["target_row"],
            })

    # Map each candidate to the trial region for leakage-safe grouped splits.
    forward_starts = np.array([ref["start_sample"] for ref in reference_forward_all], dtype=int)
    for event in eval_events:
        group = int(np.searchsorted(forward_starts, event["start_sample"], side="right") - 1)
        event["diagnostic_trial_group"] = group

    return {
        "subject": subject,
        "calibration_end": calibration_end,
        "calibration_threshold": high_threshold,
        "events": events,
        "eval_events": eval_events,
        "references": references,
        "event_to_reference": event_to_reference,
        "training_rows": training_rows,
        "pairing": pairing,
        "reference_forward": [r for r in references if r["event_code"] == 1],
    }


def predict_and_score(model, cache, eval_events=None, reference_groups=None,
                      feature_set="baseline16"):
    """Score paired-forward commands; missed/unpaired target events count as misses."""
    events = cache["eval_events"] if eval_events is None else eval_events
    forward_events = [event for event in events if event.get("event_type") == "FORWARD"]
    if forward_events:
        X = np.vstack([event_feature_vector(event, feature_set) for event in forward_events])
        predictions = model.predict(X)
        probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None
        if probabilities is not None and hasattr(model, "classes_"):
            classes = np.asarray(model.classes_)
            confidence = np.asarray([
                probabilities[i, np.flatnonzero(classes == label)[0]]
                for i, label in enumerate(predictions)
            ], dtype=float)
        else:
            confidence = np.full(len(forward_events), np.nan)
    else:
        predictions = np.array([], dtype=object)
        confidence = np.array([], dtype=float)

    y_true_conditional, y_pred_conditional = [], []
    correct_commands = 0
    matched_directional_predictions = 0
    command_correct_flags = []
    for event, pred in zip(forward_events, predictions):
        ref = cache["event_to_reference"].get(id(event))
        correct = bool(ref is not None and ref["event_code"] == 1
                       and ref["direction_label"] in CLASSES
                       and pred == ref["direction_label"])
        command_correct_flags.append(int(correct))
        if ref is not None and ref["event_code"] == 1 and ref["direction_label"] in CLASSES:
            matched_directional_predictions += 1
            y_true_conditional.append(ref["direction_label"])
            y_pred_conditional.append(pred)
            if pred == ref["direction_label"]:
                correct_commands += 1

    n_reference_directional = sum(
        ref["direction_label"] in CLASSES
        and (reference_groups is None or ref["pair_id"] in reference_groups)
        for ref in cache["reference_forward"]
    )
    command_precision, e2e_recall, e2e_f1 = metric_counts(
        correct_commands,
        len(forward_events) - correct_commands,
        n_reference_directional - correct_commands,
    )
    conditional_accuracy = (accuracy_score(y_true_conditional, y_pred_conditional)
                            if y_true_conditional else np.nan)
    conditional_f1 = (f1_score(y_true_conditional, y_pred_conditional,
                               labels=CLASSES, average="macro", zero_division=0)
                      if y_true_conditional else np.nan)
    return {
        "n_predicted_forward_commands": len(forward_events),
        "n_matched_directional_forward": matched_directional_predictions,
        "n_reference_directional_forward": n_reference_directional,
        "correct_commands": correct_commands,
        "conditional_accuracy": conditional_accuracy,
        "conditional_macro_f1": conditional_f1,
        "end_to_end_precision": command_precision,
        "end_to_end_recall": e2e_recall,
        "end_to_end_f1": e2e_f1,
        "conditional_true": y_true_conditional,
        "conditional_pred": y_pred_conditional,
        "predictions": predictions,
        "confidence": confidence,
        "command_correct_flags": command_correct_flags,
        "forward_events": forward_events,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "final_evaluation", "detected_classifier"))
    parser.add_argument("--resting-threshold", type=float, default=1.0)
    parser.add_argument("--trigger-threshold", type=float, default=None,
                        help="fixed EOG-only trigger threshold; omit to use marker-defined per-subject calibration")
    parser.add_argument("--feature-set", choices=tuple(FEATURE_SETS), default="baseline16")
    parser.add_argument("--match-rule", choices=("interval_iou", "peak_in_phase"), default="interval_iou",
                        help="peak_in_phase uses the maximum-velocity sample inside a ControlSignal phase; it does not assess exact boundaries")
    parser.add_argument("--save-model", action="store_true",
                        help="after evaluation, fit the selected model on all matched examples and save it")
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    caches = {subject: prepare_subject(subject, args.data_path, args.resting_threshold,
                                       args.match_rule, args.feature_set,
                                       args.trigger_threshold) for subject in SUBJECTS}
    loso_rows, within_rows, confusion_rows, prediction_rows, within_prediction_rows = [], [], [], [], []

    for model_name, builder in MODEL_BUILDERS.items():
        # Leave-one-subject-out: train on five subjects, test on the sixth.
        for heldout in SUBJECTS:
            train_rows = [row for subject, cache in caches.items() if subject != heldout
                          for row in cache["training_rows"]]
            test = caches[heldout]
            if not train_rows:
                raise ValueError("No training examples were built from matched forward candidates")
            model = make_pipeline(StandardScaler(), builder())
            model.fit(np.vstack([r["feature"] for r in train_rows]),
                      np.array([r["label"] for r in train_rows]))
            scores = predict_and_score(model, test, feature_set=args.feature_set)
            row = {
                "evaluation": "LOSO", "model": model_name, "heldout_subject": heldout,
                "n_train_subjects": 5, "n_train_samples": len(train_rows),
                "n_detected_candidates": len(test["eval_events"]),
                "n_reference_saccade_phases": len(test["references"]),
                "n_correct_pairs": sum(
                    pair["forward"].get("event_type") == "FORWARD"
                    and test["event_to_reference"].get(id(pair["forward"])) is not None
                    and test["event_to_reference"][id(pair["forward"])]["event_code"] == 1
                    and test["event_to_reference"].get(id(pair["return"])) is not None
                    and test["event_to_reference"][id(pair["return"])]["event_code"] == 2
                    and test["event_to_reference"][id(pair["forward"])]["pair_id"]
                    == test["event_to_reference"][id(pair["return"])]["pair_id"]
                    for pair in test["pairing"]["pairs"]
                    if pair["forward"]["start_sample"] >= test["calibration_end"]
                    and pair["return"]["start_sample"] >= test["calibration_end"]
                ),
                "predicted_complete_pairs": sum(
                    pair["forward"]["start_sample"] >= test["calibration_end"]
                    and pair["return"]["start_sample"] >= test["calibration_end"]
                    for pair in test["pairing"]["pairs"]
                ),
                **{k: v for k, v in scores.items()
                   if k not in ("conditional_true", "conditional_pred", "predictions", "confidence",
                                "command_correct_flags", "forward_events")},
            }
            loso_rows.append(row)
            cm = confusion_matrix(scores["conditional_true"], scores["conditional_pred"], labels=CLASSES)
            for i, truth in enumerate(CLASSES):
                for j, predicted in enumerate(CLASSES):
                    confusion_rows.append({"evaluation": "LOSO", "model": model_name,
                                           "heldout_subject": heldout, "true": truth,
                                           "predicted": predicted, "count": int(cm[i, j])})
            for event, pred, confidence, correct in zip(
                    scores["forward_events"], scores["predictions"], scores["confidence"],
                    scores["command_correct_flags"]):
                ref = test["event_to_reference"].get(id(event))
                prediction_rows.append({
                    "evaluation": "LOSO", "model": model_name, "subject": heldout,
                    "start_sample": event["start_sample"],
                    "reference_code": None if ref is None else ref["event_code"],
                    "target_row": None if ref is None or ref["event_code"] != 1 else ref["target_row"],
                    "true_label": None if ref is None or ref["event_code"] != 1 else ref["direction_label"],
                    "predicted_label": pred,
                    "predicted_class_probability": confidence,
                    "correct_command": correct,
                    "trial_group": event.get("diagnostic_trial_group"),
                    "n_reference_directional_forward": scores["n_reference_directional_forward"],
                })

        # Within-subject, five-fold grouped trials. The candidate detector is
        # evaluated separately; these classifier scores include all predicted
        # forward candidates assigned to each held-out trial group.
        for subject, cache in caches.items():
            training_rows = cache["training_rows"]
            group_ids = np.array(sorted({row["trial_group"] for row in training_rows}), dtype=int)
            if len(group_ids) < 5:
                continue
            folds = GroupKFold(n_splits=5).split(np.zeros(len(group_ids)), groups=group_ids)
            all_groups = group_ids.copy()
            for fold, (train_group_idx, test_group_idx) in enumerate(folds, start=1):
                train_groups = set(all_groups[train_group_idx].tolist())
                test_groups = set(all_groups[test_group_idx].tolist())
                fold_train = [r for r in training_rows if r["trial_group"] in train_groups]
                model = make_pipeline(StandardScaler(), builder())
                model.fit(np.vstack([r["feature"] for r in fold_train]),
                          np.array([r["label"] for r in fold_train]))
                fold_events = [event for event in cache["eval_events"]
                               if event.get("diagnostic_trial_group") in test_groups]
                scores = predict_and_score(model, cache, fold_events,
                                           reference_groups=test_groups,
                                           feature_set=args.feature_set)
                within_rows.append({
                    "evaluation": "within_subject_grouped", "model": model_name,
                    "subject": subject, "fold": fold,
                    "n_train_samples": len(fold_train), "n_test_groups": len(test_groups),
                    "n_test_candidates": len(fold_events),
                    **{k: v for k, v in scores.items()
                       if k not in ("conditional_true", "conditional_pred", "predictions", "confidence",
                                    "command_correct_flags", "forward_events")},
                })
                for event, pred, confidence, correct in zip(
                        scores["forward_events"], scores["predictions"], scores["confidence"],
                        scores["command_correct_flags"]):
                    ref = cache["event_to_reference"].get(id(event))
                    within_prediction_rows.append({
                        "model": model_name, "subject": subject, "fold": fold,
                        "trial_group": event.get("diagnostic_trial_group"),
                        "start_sample": event["start_sample"],
                        "reference_code": None if ref is None else ref["event_code"],
                        "true_label": None if ref is None or ref["event_code"] != 1 else ref["direction_label"],
                        "predicted_label": pred,
                        "predicted_class_probability": confidence,
                        "correct_command": correct,
                        "n_reference_directional_forward": scores["n_reference_directional_forward"],
                    })
                cm = confusion_matrix(scores["conditional_true"], scores["conditional_pred"], labels=CLASSES)
                for i, truth in enumerate(CLASSES):
                    for j, predicted in enumerate(CLASSES):
                        confusion_rows.append({"evaluation": "within_subject_grouped", "model": model_name,
                                               "heldout_subject": subject, "fold": fold, "true": truth,
                                               "predicted": predicted, "count": int(cm[i, j])})

    pd.DataFrame(loso_rows).to_csv(os.path.join(args.output_dir, "loso_subject_metrics.csv"), index=False)
    pd.DataFrame(within_rows).to_csv(os.path.join(args.output_dir, "within_subject_fold_metrics.csv"), index=False)
    pd.DataFrame(confusion_rows).to_csv(os.path.join(args.output_dir, "confusion_matrices.csv"), index=False)
    pd.DataFrame(prediction_rows).to_csv(os.path.join(args.output_dir, "loso_predictions.csv"), index=False)
    pd.DataFrame(within_prediction_rows).to_csv(
        os.path.join(args.output_dir, "within_subject_predictions.csv"), index=False
    )
    config = {
            "detector": "v2 continuous EOG detector; fixed high threshold from CLI or (legacy default) subject-specific calibration",
            "trigger_threshold_source": "fixed_cli_eog_only" if args.trigger_threshold is not None else "per_subject_ControlSignal_calibration",
            "fixed_trigger_threshold": args.trigger_threshold,
            "calibration_samples_excluded_from_scoring": args.trigger_threshold is None,
            "labels": "TargetGA row for the matched ControlSignal forward phase; only matched predicted-forward windows train the classifier",
            "feature_set": args.feature_set,
            "feature_columns": FEATURE_SETS[args.feature_set],
            "center_threshold_degrees": THRESHOLD,
            "pairing": "time-aware, max onset gap 1.75 s, no direction constraint",
            "resting_threshold_units_per_sample": args.resting_threshold,
            "event_matching_rule": args.match_rule,
            "models": {"RandomForest": {"n_estimators": 200, "random_state": 42},
                       "SVM": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
                       "ExtraTrees": {"n_estimators": 200, "random_state": 42}},
            "scaler": "StandardScaler fitted on training data only",
            "event_match_rule": MATCH_RULE if args.match_rule == "interval_iou" else
                                "one-to-one: maximum-velocity sample must lie inside reference phase; boundary accuracy is not measured",
            "inference_detector_inputs": ["EOG horizontal", "EOG vertical", "sampling rate",
                                          "threshold or prompted calibration intervals",
                                          "resting threshold", "optional classifier artifact"],
            "limitations": ["Detector thresholds were calibrated using marker-defined windows during development.",
                            "No confidence gating or live streaming evaluation.",
                            "Center targets are not a trained classifier class; predicted commands on center targets count as false commands in end-to-end precision."],
        }
    if args.save_model:
        all_training_rows = [row for cache in caches.values() for row in cache["training_rows"]]
        if not all_training_rows:
            raise ValueError("Cannot save a model without matched labeled training examples")
        validation_summary = (pd.DataFrame(within_rows).groupby("model")["end_to_end_f1"].mean()
                              .sort_values(ascending=False))
        selected_model_name = str(validation_summary.index[0])
        deployment_model = make_pipeline(StandardScaler(), MODEL_BUILDERS[selected_model_name]())
        deployment_model.fit(np.vstack([row["feature"] for row in all_training_rows]),
                             np.array([row["label"] for row in all_training_rows]))
        model_path = os.path.join(args.output_dir, "direction_classifier.joblib")
        joblib.dump(deployment_model, model_path)
        config["deployment_model"] = {
            "path": "direction_classifier.joblib", "type": selected_model_name,
            "fit_after_evaluation_on_all_six_subjects": True,
            "n_training_examples": len(all_training_rows),
            "selected_by": "highest mean within-subject grouped-trial end-to-end F1",
            "validation_mean_end_to_end_f1": float(validation_summary[selected_model_name]),
            "class_counts": pd.Series([row["label"] for row in all_training_rows]).value_counts().to_dict(),
            "note": "Evaluation metrics above remain fold-held-out; this final fit is for subsequent inference only.",
        }
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
    print("LOSO")
    print(pd.DataFrame(loso_rows)[["model", "heldout_subject", "conditional_accuracy",
                                   "conditional_macro_f1", "end_to_end_precision",
                                   "end_to_end_recall", "end_to_end_f1",
                                   "correct_commands", "n_reference_directional_forward"]].to_string(index=False))
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
