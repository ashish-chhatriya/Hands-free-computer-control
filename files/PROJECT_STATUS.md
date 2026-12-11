# EOG Pipeline Audit and Experiment Status

## Data and existing architecture

- `DATASET/S1` through `S6` each contain `EOG.mat`, `ControlSignal.mat`, and `TargetGA.mat`. The supplied data description says the recording was acquired at 256 Hz, bandpass-filtered at 0–30 Hz and notch-filtered at 50 Hz. Horizontal EOG is `V3-V4`; vertical EOG is `V1-V2`. The documentation does not specify the stored amplitude unit, so the project must not call the 400-unit blink ceiling 400 µV without external confirmation.
- Each subject has roughly 312k samples, 900 ControlSignal phases (300 forward, 300 return, 300 blink), and `TargetGA` shaped 600x2 (300 nonzero target rows and 300 center-return rows in the verified saved layout).
- `main.py` is the original end-to-end baseline. It loads all three MAT files, uses `ControlSignal` runs for event windows, verifies target alignment, extracts 16 EOG features, drops center labels, and scores Random Forest/SVM with six-fold leave-one-subject-out evaluation.
- The 0.1 Hz second-order Butterworth high-pass uses zero-phase `sosfiltfilt`. It is an additional filter beyond the filtering described in the dataset documentation, and it is offline-only. The detector velocities from `np.gradient` are signal units/sample; the existing feature `max_deriv` multiplies differences by 256 and is signal units/second.
- At the initial audit, no saved trained model, dependency manifest, or Git repository metadata was present. A trained Extra Trees model has since been saved for the independent inference path.

## Reproduced baseline

Baseline outputs are isolated under `results/baseline/` and `plots/baseline/`; the exact duplicate copies formerly at the roots of `results/` and `plots/` were consolidated during cleanup. The superseded root `results/realtime_simulation.csv` was also removed; its report baseline remains under `results/baseline/`.

| Model | Evaluation | Accuracy | Macro F1 | Trials |
|---|---|---:|---:|---:|
| Random Forest | LOSO, 6 subjects | 0.9078 | 0.8768 | 1,779 |
| SVM | LOSO, 6 subjects | 0.9005 | 0.8702 | 1,779 |

The RF confusion matrix and per-class metrics are saved with the baseline. The evaluated class supports were DOWN 238, LEFT 680, RIGHT 643, UP 218. Baseline LOSO folds hold entire subjects out; the scaler is fitted on each training fold. These scores belong to the ControlSignal-segmented baseline, not to the continuous detector.

A second baseline check used five-fold `GroupKFold` separately within each subject, grouped by trial (`trial_id // 3`). Mean subject accuracy / macro F1 were RF 0.9258 / 0.8976 and SVM 0.9281 / 0.9067. This is also on ControlSignal-derived windows and trusted TargetGA labels.

## Continuous detector evaluation

`evaluate_detector_v2.py` calibrates a subject threshold from the first ten ControlSignal-marked saccade runs, excludes that calibration interval from scoring, and then calls the detector with EOG-only arrays and a scalar threshold. The one-to-one matching rule is temporal IoU >= 0.10, maximizing match count then IoU. It compares against 590 remaining reference saccade phases and 295 remaining forward/return trial pairs per subject.

| Subject | Candidates | Event P | Event R | Event F1 | FP | FN | Correct timed pairs / 295 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 541 | 0.974 | 0.893 | 0.932 | 14 | 63 | 239 |
| S2 | 410 | 0.932 | 0.647 | 0.764 | 28 | 208 | 131 |
| S3 | 570 | 0.900 | 0.869 | 0.884 | 57 | 77 | 220 |
| S4 | 593 | 0.870 | 0.875 | 0.872 | 77 | 74 | 210 |
| S5 | 305 | 0.974 | 0.503 | 0.664 | 8 | 293 | 82 |
| S6 | 452 | 0.931 | 0.714 | 0.808 | 31 | 169 | 148 |

Mean event F1 is 0.821. The comparison shows that a time-aware pairing rule (maximum forward-to-return onset gap 1.75 s) improves mean pair F1 from 0.365 for simple alternation to 0.676; it is still incomplete, especially for S5. Requiring opposite waveform direction slightly reduced pair F1. The S1 plot is retained under `results/detector_comparison/v2_current/plots/`; the S2 and S5 rest=1 examples are retained once under `results/diagnostics/rest_threshold_sweep/plots/` because they are byte-identical to the old detector plot copies.

These event scores are relative to ControlSignal phase intervals. The data description defines a forward phase lasting up to the first second and a return phase during the next second; those labels are longer than the sharp physiological transition. Boundary error against these phase intervals is therefore not precise physiological onset/offset ground truth. No independent human event annotation is available.

## Detector experiments

- The v2 detector remains available as the comparison baseline. It uses a 95th-percentile per-subject trigger from the first ten marker-defined movement windows, hysteresis, 50 ms merging, a five-sample trigger dwell, and a 400-unit baseline-corrected vertical blink ceiling.
- `segmentation_v3.py` tests robust MAD thresholds and separate horizontal/vertical scores at onset multipliers 4, 6, and 8, plus one no-extra-high-pass run. Its robust scale is estimated from the lower 70% of the entire supplied recording; this is an offline, unsupervised comparison, not a causal streaming noise estimator. The best v3 variant in this exploratory matrix was separate-axis k=8 with mean event F1 0.295 and mean pair F1 0.102, below v2. It was not promoted.
- The 400 ceiling is in dataset signal units, not verified microvolts. The data description and signal distributions do not justify a universal 400 µV interpretation.
- The calibrated threshold CSV is a development artifact: its first-movement windows are found using ControlSignal. The inference module now also has `calibrate_velocity_threshold`, which accepts EOG arrays and prompted sample intervals only. Validation against marker-derived intervals produced exactly the same threshold for all six subjects; actual deployment would need its intervals from a calibration prompt, not from ControlSignal.

## Inference and classification status

`src/inference.py` and `run_inference.py` expose EOG-only event detection and optional classification. The CLI loads only `EOG.mat`, optional calibration-interval JSON, and an optional saved classifier; it supports either an explicit threshold or threshold calibration from prompted sample intervals. The inference default resting threshold is 2.0 to match the selected model configuration. The calibration function exactly reproduced the existing ControlSignal-derived threshold values on all six subjects when given the same ten movement intervals (maximum difference 0.0). Those intervals were used only for parity validation; real deployment intervals must come from prompts.

An EOG-only CLI run on a fixture folder containing only `EOG.mat` plus externally supplied calibration JSON and model completed successfully. It produced 579 candidates, 286 time-aware pairs, 7 unmatched events, and 303 blink rejections; the trained classifier returned directions for 281 forward events after excluding the calibration intervals. No computer commands are executed. The interval JSON was simulated from ControlSignal for validation; the inference code itself does not load `ControlSignal.mat` or `TargetGA.mat`.

The independent inference function accepts the saved classifier and returns a direction for each paired forward event. Without a classifier, `classification` remains `None`. The CLI includes Extra Trees class probabilities but marks them uncalibrated; they are not ready for confidence gating. It never executes computer commands. Live streaming, causal filtering, real-time latency, confidence gating, and computer control are not implemented or claimed.

### Exploratory detected-window classifier evaluation (2026-10-25)

An additional staged evaluation was run with `evaluate_detected_classifier.py`. For each subject, the first ten marker-defined saccade runs were used only to calibrate the experimental detector threshold and then excluded from scored time. After detection and pairing, only predicted-forward windows matched one-to-one to a ControlSignal forward phase (IoU >= 0.10) were given the associated non-center TargetGA direction label. This is an offline development evaluation; marker arrays were not passed to the detector, and this is not evidence that the system can self-calibrate in deployment.

| Split / model | Conditional accuracy | Conditional macro F1 | End-to-end precision | End-to-end recall | End-to-end F1 |
|---|---:|---:|---:|---:|---:|
| LOSO / Random Forest | 0.917 | 0.885 | 0.843 | 0.569 | 0.659 |
| LOSO / SVM | 0.917 | 0.887 | 0.843 | 0.571 | 0.660 |
| Grouped trials / Random Forest (rest=1, IoU) | 0.954 | 0.895 | 0.930 | 0.813 | 0.862 |
| Grouped trials / SVM (rest=1, IoU) | 0.940 | 0.873 | 0.915 | 0.801 | 0.849 |

Conditional classification scores apply only to detected forward candidates that matched directional reference events. End-to-end scores include unmatched detections and missed directional targets. The grouped-trial denominator was corrected to count only targets in each held-out fold; the earlier report's much lower grouped recall/F1 was incorrect and is superseded here. LOSO threshold calibration uses the first ten marker-defined movement windows, excluded from scoring; this simulates prompted calibration timing rather than actual user prompt collection.

Outputs, including per-subject LOSO metrics, fold metrics, confusion matrices, predictions, and configuration, are saved under `results/final_evaluation/detected_classifier/`. Reproduce with:

```powershell
python evaluate_detected_classifier.py --data-path ..\DATASET --output-dir results\final_evaluation\detected_classifier
```

### Targeted v2 parameter sweep

`evaluate_detector_sweep.py` compared 18 combinations: calibration percentiles 85/90/95, blink ceilings 400/500/600 signal units, and minimum trigger dwell of 3/5 samples. S1/S3/S4/S6 were development subjects; S2/S5 were reserved for a diagnostic holdout. Selection used development mean event F1, with event-pair F1 as a tie-breaker. The selected setting was the existing p95/400/5 configuration, so no new detector setting was promoted.

| Configuration | Split | Event precision | Event recall | Event F1 | Pair F1 |
|---|---|---:|---:|---:|---:|
| p95 / 400 / 5 (selected) | Development | 0.919 | 0.838 | 0.874 | 0.440 |
| p95 / 400 / 5 (selected) | S2/S5 holdout | 0.953 | 0.575 | 0.714 | 0.215 |
| p90 / 400 / 5 | Development | 0.703 | 0.850 | 0.757 | 0.284 |
| p85 / 400 / 5 | Development | 0.609 | 0.847 | 0.690 | 0.221 |
| p95 / 400 / 3 | Development | 0.898 | 0.850 | 0.870 | 0.362 |
| p95 / 500 / 5 | Development | 0.858 | 0.849 | 0.843 | 0.435 |
| p95 / 600 / 5 | Development | 0.854 | 0.851 | 0.843 | 0.387 |

Lowering the trigger percentile increased recall but produced more false detections and worse F1. A three-sample dwell had slightly higher development recall but lower precision and pairing F1. Relaxing the blink ceiling did not improve F1. The selected p95 setting remains weak on S2/S5, confirming that this sweep does not solve subject variability and should not be presented as a validated final detector. Full per-subject and configuration results are saved under `results/detector_comparison/v2_parameter_sweep/`.

Reproduce the sweep with:

```powershell
python evaluate_detector_sweep.py --data-path ..\DATASET --output-dir results\detector_comparison\v2_parameter_sweep
```

### Resting-threshold diagnosis and phase-aware sensitivity evaluation

Miss attribution found 884 missed reference phases under the original IoU rule. Of these, 497 (56%) overlapped a candidate window rejected by the blink ceiling; rejected-window maximum lengths reached 5,441 samples for S2 and 1,821 for S5. A focused sweep tested resting thresholds 0.5, 1, 2, 3, and 4 while holding the other settings fixed.

Because ControlSignal marks a protocol phase rather than exact physiological onset/offset, a separate one-to-one sensitivity metric matches the maximum-velocity sample in a predicted event to a reference phase containing that sample. It does not assess precise event boundaries and is reported separately from interval IoU.

| Rest threshold | Split | Peak-in-phase F1 | Timed pair F1 | Interval-IoU F1 |
|---:|---|---:|---:|---:|
| 1.0 | Development S1/S3/S4/S6 | 0.891 | 0.786 | 0.874 |
| 2.0 | Development S1/S3/S4/S6 | 0.906 | 0.799 | 0.522 |
| 1.0 | Diagnostic holdout S2/S5 | 0.713 | 0.502 | 0.714 |
| 2.0 | Diagnostic holdout S2/S5 | 0.903 | 0.770 | 0.675 |

The p95/400/5/rest=2 setting improved phase-hit and pairing metrics on both subject groups, especially S2/S5, while its interval-IoU scores decreased. The boundary disagreement prevents calling it a final detector until event windows are independently annotated or a suitable onset/offset tolerance is established. Per-subject peak-in-phase P/R/F1 and pair F1 for rest=2:

| Subject | Event P | Event R | Event F1 | Correct timed pairs | Pair F1 |
|---|---:|---:|---:|---:|---:|
| S1 | 0.996 | 0.961 | 0.978 | 280 | 0.972 |
| S2 | 0.855 | 0.886 | 0.870 | 208 | 0.718 |
| S3 | 0.904 | 0.905 | 0.904 | 223 | 0.778 |
| S4 | 0.814 | 0.920 | 0.864 | 224 | 0.750 |
| S5 | 0.914 | 0.958 | 0.935 | 238 | 0.821 |
| S6 | 0.861 | 0.892 | 0.876 | 199 | 0.695 |

The rest=2 configuration was evaluated with Random Forest, SVM, and Extra Trees using the same features and splits. The table reports conditional scores only on matched directional candidates, plus full end-to-end metrics:

| Split / model | Conditional accuracy | Conditional macro-F1 | E2E precision | E2E recall | E2E F1 |
|---|---:|---:|---:|---:|---:|
| LOSO / Random Forest | 0.908 | 0.874 | 0.806 | 0.785 | 0.795 |
| LOSO / SVM | 0.911 | 0.881 | 0.808 | 0.787 | 0.797 |
| LOSO / Extra Trees | 0.915 | 0.885 | 0.812 | 0.791 | 0.801 |
| Grouped trials / Random Forest | 0.937 | 0.906 | 0.887 | 0.930 | 0.908 |
| Grouped trials / SVM | 0.939 | 0.919 | 0.890 | 0.933 | 0.910 |
| Grouped trials / Extra Trees | 0.946 | 0.921 | 0.896 | 0.940 | 0.917 |

The validation-selected deployment model is Extra Trees, selected by mean within-subject grouped-trial end-to-end F1. The selection changed across detector/matching conditions: rest=2 with IoU alignment scored 0.492–0.497 LOSO end-to-end F1; rest=1 with phase-peak labels scored 0.685–0.689; rest=1 with IoU scored 0.659–0.661. Both boundary expansion and phase-membership association affect the result, so these scores should not be compared as if only the detector changed.

Per-subject Extra Trees LOSO end-to-end F1 at rest=2/peak-phase was S1 0.912, S2 0.788, S3 0.862, S4 0.688, S5 0.808, S6 0.750. S4 remains the weakest subject. The final Extra Trees pipeline is saved at `results/final_evaluation/detected_classifier_rest2_peak/direction_classifier.joblib` (1,511 matched training examples: LEFT 579, RIGHT 559, DOWN 203, UP 170). It was fit on all six subjects after held-out evaluation and must not be used to quote the fold metrics above.

### Confidence and abstention check

Out-of-fold Extra Trees probabilities were saved for each predicted-forward candidate, including unmatched candidates as incorrect commands. Across grouped-trial validation predictions, binary command-correctness Brier score was 0.065 and ten-bin ECE was 0.040. A nested threshold analysis selected a confidence cutoff on five subjects' grouped-trial predictions to target at least 0.95 command precision, then tested that cutoff on the sixth subject's LOSO predictions. Held-out mean precision was only 0.873, recall 0.738, F1 0.799, and coverage 0.866, compared with ungated LOSO precision/recall/F1 0.812/0.791/0.801. The precision target did not transfer reliably between subjects, and the gate slightly reduced mean F1. Therefore probabilities remain explicitly uncalibrated and no confidence gate or command execution is enabled.

The confidence files and nested results are saved under `results/final_evaluation/confidence_gate/`; reproduce with:

```powershell
python evaluate_confidence_gate.py --evaluation-dir results\final_evaluation\detected_classifier_rest2_peak --output-dir results\final_evaluation\confidence_gate
```

The separate `dry_run_commands.py` stage reads inference labels and a user-supplied JSON map, requires an explicit probability threshold, applies a configurable per-action refractory period, and records intended actions with `executed: false`. The example map only records `LOG_*_GESTURE` intents. Running it on the S1 EOG-only fixture logged 281 intents and executed none; that fixture uses a model trained on S1, so it is an interface check, not an accuracy result. A threshold of 0.60 was provided explicitly and remains uncalibrated.

```powershell
python dry_run_commands.py --inference-json results\diagnostics\eog_only_fixture\S1\classified_inference.json --command-map-json config\dry_run_command_map.example.json --min-probability 0.60 --refractory-seconds 0.5 --output results\diagnostics\eog_only_fixture\S1\dry_run_actions.json
```

The miss attribution, resting-threshold sweep, diagnostic plots, phase-peak sensitivity tables, and calibration parity output are in `results/diagnostics/`, with the rest-threshold tables under `results/detector_comparison/rest_threshold_sweep/`.

Reproduce the focused evaluations with:

```powershell
python diagnose_missed_events.py --data-path ..\DATASET --output-dir results\diagnostics\missed_events
python evaluate_rest_threshold_sweep.py --data-path ..\DATASET --output-dir results\detector_comparison\rest_threshold_sweep
python evaluate_peak_phase_sweep.py --data-path ..\DATASET --output-dir results\diagnostics\peak_phase_sweep
python evaluate_detected_classifier.py --data-path ..\DATASET --output-dir results\final_evaluation\detected_classifier_rest2_peak --resting-threshold 2.0 --match-rule peak_in_phase --save-model
```

## Tests and reproducibility

Twenty-six synthetic unit tests pass. They cover derivatives and units, interpolation, hysteresis boundaries, minimum dwell, event merging, blink rejection, recording edges, marker-free inference, prompted calibration, one-to-one phase matching, grouped end-to-end metric denominators, configurable dry-run mapping and refractory filtering, pairing, features, demo output mapping, legacy main-module import, and classifier I/O.

### Temporal feature experiment (2026-10-25)

Added an optional `extended24` feature set for a controlled comparison against the original `baseline16` features. The additional eight features describe window duration, robust endpoint changes, separate channel peak velocities, combined velocity maximum and mean, and the time of peak velocity. The evaluator accepts `--feature-set`; inference selects the feature set from the loaded classifier's expected input dimension. The default remains `baseline16`.

The experiment used the same detector configuration (rest threshold 2.0), peak-in-phase label association, Extra Trees model, LOSO folds, and within-subject trial-grouped folds as the existing `detected_classifier_rest2_peak` evaluation. It ran with `--feature-set extended24` and saved outputs separately in `results/final_evaluation/detected_classifier_rest2_peak_extended24/`. Across Extra Trees folds, LOSO end-to-end F1 changed from 0.8012 to 0.8023, while grouped-trial end-to-end F1 changed from 0.9167 to 0.9164. Conditional macro-F1 changed from 0.8847 to 0.8832 for LOSO and from 0.9205 to 0.9215 for grouped trials. These tiny, split-dependent shifts do not establish a reproducible improvement, so the 16-feature model remains the selected model; the existing saved model was not replaced. A later consistency fix changed the combined temporal velocity features to signal-units/second, after which a refresh was interrupted. Treat the values above as preliminary and do not use them to claim a validated feature improvement.

Added tests for feature vector dimensions and ordering, invalid event channels, and automatic 24-feature inference input selection. The complete synthetic suite now has 23 tests and passes. The experiment did not use `--save-model`, so no extended-feature deployment model was created.

From `files/`, reproduce the main experiments with:

```powershell
python main.py --data-path ..\DATASET --results-dir results\baseline --plots-dir plots\baseline --no-show
python evaluate_detector_v2.py --data-path ..\DATASET
python compare_detector_versions.py --data-path ..\DATASET
python evaluate_baseline_within_subject.py
python -m unittest discover -s tests -v
```

Run detector-only inference on EOG plus prompted calibration intervals (the sample JSON here is simulated from ControlSignal for validation only; real deployment intervals must come from prompted timing):

```powershell
python run_inference.py --eog-mat ..\DATASET\S1\EOG.mat --calibration-windows-json results\diagnostics\prompted_calibration\S1_simulated_prompt_intervals.json --resting-threshold 2.0 --model results\final_evaluation\detected_classifier_rest2_peak\direction_classifier.joblib
```

### Complete file cleanup (2026-10-25)

Audited the full project inventory (273 files, including 19 dataset files) and recorded original paths, sizes, and SHA-256 hashes in `CLEANUP_AUDIT.csv`. The 19 files under `DATASET/` were neither moved nor modified; their before/after hashes match. No Git repository was present for this workspace.

Removed 83 redundant/generated files totaling 5,802,267 bytes after first moving them to a temporary archive outside `files/` and validating the project. This includes 14 root-level result copies byte-identical to `results/baseline/`, 34 root-level plot copies byte-identical to `plots/baseline/`, the superseded root realtime simulation CSV, three duplicate inference JSONs, two duplicate diagnostic plots, and the original 29 regenerable Python bytecode files. Verification commands regenerated 20 bytecode files; those caches were removed again. The temporary archive was deleted after validation. `CLEANUP_AUDIT.csv` records every pre-cleanup file, its original hash, whether it was retained or removed, and the reason.

The old root `results/realtime_simulation.csv` contained obsolete `CURSOR_RIGHT` / `CLICK` labels. Its reproducible baseline counterpart remains under `results/baseline/`. The root-level copies of baseline results and plots were exact duplicates; their canonical copies remain under `results/baseline/` and `plots/baseline/`. The S2/S5 rest=1 diagnostic PNG duplicates were consolidated into `results/diagnostics/rest_threshold_sweep/plots/`; the S1 detector diagnostic remains under `results/detector_comparison/v2_current/plots/`.

No source modules, test files, configurations, calibration tables, saved models, evaluation scripts, or report results were removed. Earlier cleanup had already removed unused pass-through and legacy fixed-window helpers; the project-wide reference scan found no additional unreferenced production functions. The two preprocessing versions and three segmentation versions remain because they support separate baseline, inference, or documented experiment paths. `config/dry_run_command_map.example.json` and the EOG-only diagnostic fixture remain because they are used in documented validation.

The 26-test suite passed both before and after this cleanup. The S1 EOG-only inference JSON is byte-identical to the saved pre-cleanup baseline: 579 candidates, 286 pairs, 286 classifications, and zero commands. The simulator was launched on S1 and completed its display playback: 882 event-log rows (including rejected blink windows), 286 directional predictions, and zero computer actions. Example outputs include LEFT at 0.26 s, RIGHT at 4.25 s, and UP at 16.48 s; confidence values are uncalibrated.

The documented fixed-threshold six-subject LOSO evaluation was rerun without `--save-model`. Its held-out prediction CSV, fold metrics, and configuration matched their pre-cleanup SHA-256 values; the saved production Extra Trees model also matched. The compiler regenerated the single combined matrix and checked that all six folds were included, matrix and per-subject totals both equal 1,279, and accuracy equals the diagonal divided by the total (0.9109). The matrix remains in `results/final_evaluation/compiled_loso/confusion_matrix.png`.

## Files changed or created for this audit

- Changed: `src/segmentation_v2.py` (diagnostic counters for merged and short windows).
- Created: `src/segmentation_v3.py`, `src/pairing.py`, `src/inference.py`, `run_inference.py`, `evaluate_detector_v2.py`, `compare_detector_versions.py`, `evaluate_baseline_within_subject.py`, `tests/test_signal_pipeline.py`, and this report.
- Also created: `evaluate_detected_classifier.py`, `evaluate_detector_sweep.py`, `evaluate_rest_threshold_sweep.py`, `evaluate_peak_phase_sweep.py`, `diagnose_missed_events.py`, `render_rest_threshold_examples.py`, `validate_prompted_calibration.py`, `evaluate_confidence_gate.py`, and `dry_run_commands.py` for the staged experiments above; `src/command_mapping.py` and `config/dry_run_command_map.example.json` provide configurable intent logging.
- Changed: `src/inference.py` for EOG-only calibration and optional model classification; `src/ml_model.py` to add Extra Trees; `run_inference.py` for prompted intervals, optional classifier loading, and configurable resting threshold; `evaluate_detector_v2.py` for configurable calibration percentile and detector options; `evaluate_detected_classifier.py` for model comparison, grouped-metric correction, out-of-fold probabilities, configurable rest threshold/reference matching, and artifact saving; and `tests/test_signal_pipeline.py` for calibration, classification, metric, and dry-run mapping tests.
- Generated: `results/baseline/`, `plots/baseline/`, `results/detector_comparison/v2_current/`, `results/detector_comparison/v3_matrix/`, `results/detector_comparison/v2_parameter_sweep/`, `results/detector_comparison/rest_threshold_sweep/`, `results/diagnostics/`, `results/classifier_comparison/within_subject_grouped/`, and `results/final_evaluation/`.
- Left unchanged during this audit: `main.py`, `src/preprocessing.py`, `src/segmentation.py`, `src/preprocessing_v2.py`, `src/data_loader.py`, `src/features.py`, `src/labels.py`, and `src/evaluation.py`. These original modules include prior edits made before this audit; this report does not represent them as untouched project originals.
- The pre-existing `calibrate_velocity_thresholds.py` and `results/subject_velocity_thresholds.csv` were inspected and reused, not modified in this audit.

### Recorded-data demonstration (2026-10-25)

Created `eog_demo.py`, a small Tkinter interface around the existing `predict_eye_events` and saved Extra Trees model. It provides recording/model selection, an editable trigger threshold, horizontal and vertical signal plots with detected event markers, prominent simulated direction output, a timestamped event table with confidence, result counts, status indicator, Start/Stop controls, and chronological simulated replay. Displayed directions are limited to the saved model's four trained classes: UP, DOWN, LEFT, and RIGHT; unknown or unpaired movements do not receive invented directions. Blink windows rejected by the existing detector are shown as `BLINK DETECTED`. It reads only the `EOG` variable from the selected MAT file; it does not load `ControlSignal.mat` or `TargetGA.mat`. The subject threshold field can be populated from the existing CSV; that CSV was produced offline using marker-defined calibration, so this is a configured threshold during inference and the table is not a ground-truth-free calibration procedure. Users can edit the value.

Ran the existing EOG-only inference CLI on `../DATASET/S1/EOG.mat` with the saved Extra Trees model and the S1 configured threshold. It completed with 579 candidate events, 286 pairs, 286 direction predictions (DOWN 37, LEFT 119, RIGHT 103, UP 27), 303 blink rejections, and an empty `commands` list. A fresh run is saved at `results/demo_inference_S1_actual.json`. Example predictions include LEFT at 0.26 s (uncalibrated probability 0.980), RIGHT at 4.25 s (0.880), and UP at 16.48 s (0.560). The offline run time is measured and shown by the demo's worker when launched. This is an integration demonstration only; it uses the same saved model that was trained including S1 and is not an accuracy evaluation.

Launch the GUI from `files/` with:

```powershell
python eog_demo.py --eog-mat ..\DATASET\S1\EOG.mat --fs 256 --speed 100
```

From the project root, launch with `python files\eog_demo.py`; the app opens the recording picker and uses the bundled model by default.

The application currently runs inference on the complete recording, then replays the signal and logged events chronologically for display. This avoids implying that the detector is causal. The preprocessing uses `sosfiltfilt` (zero-phase, future-sample dependent) and centered median smoothing; event pairing also waits for a subsequent movement. The project contains no live hardware acquisition code or stream interface. Replay is simulated, not live EOG acquisition, and computer actions remain disabled. The inference JSON confirms no commands were executed.

The GUI could not be visually exercised in this run: the Windows computer-use runtime failed initialization twice with `failed to write kernel assets: The system cannot find the path specified`. The S1 inference CLI and all 26 unit tests passed, and `eog_demo.py` passed Python syntax compilation. Start/Stop interaction and visual layout therefore remain unverified on this desktop runtime. Confidence values shown by the app and in the JSON are uncalibrated probabilities.

### Legacy `main.py` mapping import fix (2026-10-25)

Restored `src.command_mapping.map_gesture_to_command`, which `main.py` still imports and calls with `execute=False`. It maps gesture labels to display-only text and raises an error if called with `execute=True`; it cannot execute computer actions. Added a test that imports `main.py` and verifies the compatibility function. All 26 tests pass. Note that `main.py` remains the older ground-truth-based offline analysis/evaluation script; launch the EOG-only simulator with `python eog_demo.py` instead.

The simulator UI was subsequently updated to show large `MOVE LEFT/RIGHT/UP/DOWN` output, display a selected event's waveform with one second of surrounding signal, and distinguish processing, movement detection, no movement, and playback completion. These are presentation changes over the existing inference results; no detector or model settings changed.

### Code cleanup pass (2026-10-25)

Removed the one-use `_event_feature_vector` pass-through from `src/inference.py`; event features now call the shared extractor directly. Threshold calibration now calls `preprocess_subject` once and reads its `velocity_magnitude`, replacing repeated manual channel filtering/gradient combination with the existing shared preprocessing path. In `eog_demo.py`, removed unused stored copies of `events`, `predictions`, and `event_logged`; the result summary uses local values, and playback's sample-range condition already ensures an event is selected only once. Also removed an unreachable `StopIteration` handler from subject-threshold lookup.

Project-wide search found a self-contained, unused TargetGA labeling and segmentation copy in `src/segmentation_v2.py`; its `detect_and_label_forward_events`, target matching helpers, and `segment_events` / `segment_all_subjects` had no callers anywhere in the project and duplicated the offline ground-truth path in `src/segmentation.py`. Removed that unused block. Kept `find_control_runs` for marker-based offline calibration/evaluation and `detect_velocity_events` for inference/evaluation. Retained both preprocessing versions and all evaluation scripts/results because they serve distinct pipelines or reproducibility.

A follow-up whole-project search found two additional unreferenced fixed-trial helpers in `src/segmentation.py` (`find_forward_saccade_window` and `detect_and_label_forward_trials`). Removed those and their now-unused velocity-threshold import. Kept the called ControlSignal/TargetGA offline segmentation and matching functions in this module.

The existing 26-test suite passed before cleanup and after the final removal. S1 was run with the same EOG recording, saved classifier, trigger threshold 8.942445605932255, and resting threshold 2.0 before and after cleanup. The JSON outputs matched exactly for detected event windows, pairs, predicted directions and probabilities, and commands: 579 candidates, 286 pairs, 286 classifications, 303 blink rejections, 0 short rejections, 7 unpaired events, and 0 commands. Comparison files are `results/cleanup_baseline_S1.json` and `results/cleanup_final_S1.json`.

The GUI launch command returned exit code 0, but the process did not remain open for playback inspection. The Windows computer-use runtime also failed initialization with `failed to write kernel assets: The system cannot find the path specified`, so GUI launch and playback are not visually verified in this cleanup pass. Inference equivalence and the direction/event formatting are covered by the existing automated tests.
