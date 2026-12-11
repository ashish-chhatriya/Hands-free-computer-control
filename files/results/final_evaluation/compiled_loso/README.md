# Pooled LOSO direction-classification results

This output pools the held-out predictions from one Leave-One-Subject-Out fold for every subject folder containing `EOG.mat` in `../DATASET` (currently S1–S6). The evaluated model is Extra Trees; the fixed class order is `DOWN`, `LEFT`, `RIGHT`, `UP`.

## Reproduce

Run from the `files/` directory:

```powershell
python evaluate_detected_classifier.py --data-path ..\DATASET --output-dir results\final_evaluation\compiled_loso\fold_evaluation --resting-threshold 2.0 --feature-set baseline16 --match-rule peak_in_phase --trigger-threshold 5.0
python compile_loso_confusion.py --input-dir results\final_evaluation\compiled_loso\fold_evaluation --output-dir results\final_evaluation\compiled_loso --model ExtraTrees --data-path ..\DATASET
```

The fixed trigger threshold is the existing detector default (5.0 signal-units/sample), used for all subjects. This bypasses the evaluator's legacy per-subject threshold calibration from the first ten `ControlSignal.mat` movement markers. Filtering and feature extraction use EOG data only; detector and pairing outputs are generated before marker references are used. Within each LOSO fold, the scaler and classifier are fit only on the other subjects' matched training examples.

Ground truth is used offline to construct direction labels from `TargetGA.mat` for training examples and to align/score held-out events against `ControlSignal.mat` reference phases. Held-out ground truth does not determine the EOG event windows or classifier predictions. The confusion matrix is **conditional direction-classification performance** on detected forward events that match a directional reference phase. Unmatched detections and missed target phases are excluded from this matrix, so its accuracy is not end-to-end detector/pairing/classifier accuracy.

`confusion_matrix.png` is the single figure; each cell shows the raw count and the percentage of that actual-class row. Running the compiler displays a Matplotlib window and waits for it to close. Pass `--no-open` to only save it. `classification_report.csv` contains per-class and macro/weighted metrics; `per_subject_metrics.csv` contains the number of matched evaluation samples and conditional accuracy per held-out subject. `fold_evaluation/loso_predictions.csv` and `fold_evaluation/loso_subject_metrics.csv` preserve the fold-level source predictions and scores.
