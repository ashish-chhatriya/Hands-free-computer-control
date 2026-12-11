# Hands-Free Computer Control Using EOG-Based Eye Gestures

An EOG research and demonstration project for recognizing **LEFT, RIGHT, UP, and DOWN** eye gestures from horizontal and vertical electrooculography signals. The project includes offline analysis, continuous event detection, forward/return pairing, machine-learning evaluation, and recorded-data interfaces that display simulated directional commands. It does not move the mouse or send keyboard input.

## Results at a glance

The project reports two separate evaluations. They use different event windows and should not be compared as if they measured the same pipeline stage.

| Evaluation | Model | Samples | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Reference-segmented baseline LOSO | Random Forest | 1,779 | 90.78% | 0.8768 |
| Reference-segmented baseline LOSO | RBF SVM | 1,779 | 90.05% | 0.8702 |
| Pooled detected-event LOSO | Extra Trees | 1,279 | 91.09% | 0.8802 |

The pooled Extra Trees result is **conditional direction-classification performance** on detected forward events matched to directional reference phases. It is not end-to-end event-detection, pairing, and classification accuracy. The validation folds hold out one subject at a time; each fold's scaler and classifier are fitted using only the other subjects.

## Screenshots and figures

### Example EOG recording and preprocessing

![S1 horizontal and vertical EOG signals](files/plots/baseline/S1_eog_signals.png)

*S1 horizontal and vertical EOG signal example.*

![S1 EOG preprocessing](files/plots/baseline/S1_preprocessing.png)

*Drift-removal example. Filtering is zero-phase and therefore uses future samples; this is an offline step.*

### Classification results

![Pooled Extra Trees LOSO confusion matrix](files/results/final_evaluation/compiled_loso/confusion_matrix.png)

*Pooled held-out Extra Trees predictions across S1–S6. Cells display counts and row-normalized percentages in the order DOWN, LEFT, RIGHT, UP.*

![Random Forest baseline confusion matrix](files/plots/baseline/confusion_matrix_rf.png)

*Random Forest baseline on reference-segmented events.*

![Random Forest feature importance](files/plots/baseline/feature_importance_rf.png)

*Feature importance from the Random Forest fit used for importance reporting.*

## Dataset

The dataset contains subjects **S1–S6**, recorded at **256 Hz**. Each subject folder contains `EOG.mat`, `ControlSignal.mat`, and `TargetGA.mat`.

- `EOG.mat`: two channel rows by time samples. Row 0 is horizontal EOG (`V3−V4`); row 1 is vertical EOG (`V1−V2`).
- `ControlSignal.mat`: reference codes for forward saccades, return saccades, and blinks.
- `TargetGA.mat`: horizontal and vertical target gaze angles, in degrees.

The dataset documentation does not state the stored EOG amplitude unit. The project therefore describes waveform amplitudes as raw dataset units, not degrees or confirmed microvolts. The dataset itself is excluded from Git by the root `.gitignore`; place the six subject folders under `DATASET/` to run the full analyses.

## How the project works

### Offline research and evaluation

`files/main.py` loads the EOG and reference files, makes descriptive plots, preprocesses signals, segments reference phases, checks target-row matching, extracts EOG features, trains/evaluates the Random Forest and SVM baselines, and displays the saved pooled LOSO confusion matrix. This research path uses `ControlSignal.mat` and `TargetGA.mat` to define reference windows and labels.

The baseline feature vector has 16 EOG-derived values: mean, standard deviation, minimum, maximum, range, RMS, energy, and signed maximum derivative for each channel. An extended 24-feature set is also included for experiments.

### EOG-only inference and simulation

`files/src/inference.py` preprocesses horizontal and vertical EOG, detects continuous velocity events, pairs forward and return candidates, extracts model features, and classifies paired forward movements when given a trained classifier. Return events are not assigned direction predictions. Inference does not load `ControlSignal.mat` or `TargetGA.mat`.

The saved deployment model is an Extra Trees classifier with four classes: DOWN, LEFT, RIGHT, and UP. Its prediction probabilities are uncalibrated. The subject-threshold CSV was calibrated during development using marker-defined movement intervals, so those thresholds have marker-informed provenance even though the inference function itself accepts only EOG and a threshold.

The desktop simulator and browser viewer display predictions and intended commands only. Playback uses recorded signals; there is no live hardware acquisition, and zero-phase filtering is non-causal.

## Project structure

```text
acc_project/
├── DATASET/                         # Local dataset; ignored by Git
├── README.md
├── .gitignore
└── files/
    ├── main.py                      # Offline analysis and baseline evaluation
    ├── eog_demo.py                  # Recorded-data desktop simulator
    ├── run_inference.py             # EOG-only command-line inference
    ├── view_all_subjects.py         # Six-subject prediction viewer runner
    ├── eog_viewer.py                # Dash/Plotly prediction viewer
    ├── plot_direction_signals.py   # Target-matched waveform viewer
    ├── interactive_direction_viewer.py
    ├── compile_loso_confusion.py    # Pooled LOSO confusion matrix
    ├── evaluate_*.py                # Evaluation and detector experiments
    ├── src/                         # Signal, feature, label, model, inference modules
    ├── tests/                       # Automated signal pipeline tests
    ├── plots/                       # Saved plots and screenshots
    └── results/                     # Metrics, predictions, models, and reports
```

## Setup

Use Python 3.11 or newer. Install the packages used by the project in the same environment that will run it:

```powershell
python -m pip install numpy pandas scipy scikit-learn matplotlib joblib dash plotly
```

Download or copy the dataset separately and arrange it as `DATASET/S1/`, ..., `DATASET/S6/`, with each subject's three MAT files inside.

## Run

Run commands from the `files/` directory:

```powershell
cd files
```

Run the offline analysis and evaluation, including the final viewer:

```powershell
python main.py
```

Skip the final prediction viewer:

```powershell
python main.py --no-view
```

Run the recorded-data desktop simulator on S1:

```powershell
python eog_demo.py --eog-mat ..\DATASET\S1\EOG.mat --fs 256 --speed 100
```

Run one-recording inference and save JSON:

```powershell
python run_inference.py --eog-mat ..\DATASET\S1\EOG.mat --threshold 8.942445605932255 --model results\final_evaluation\detected_classifier_rest2_peak\direction_classifier.joblib --output results\inference_S1.json
```

Add `--view` to the inference command to open the interactive browser viewer after prediction.

Rebuild the pooled Extra Trees LOSO results and figure:

```powershell
python evaluate_detected_classifier.py --data-path ..\DATASET --output-dir results\final_evaluation\compiled_loso\fold_evaluation --resting-threshold 2.0 --feature-set baseline16 --match-rule peak_in_phase --trigger-threshold 5.0
python compile_loso_confusion.py --input-dir results\final_evaluation\compiled_loso\fold_evaluation --output-dir results\final_evaluation\compiled_loso --model ExtraTrees --data-path ..\DATASET
```

## Important limitations

- The pooled classifier confusion matrix scores only matched directional forward events; it excludes unmatched detections and missed events.
- The EOG polarity to physical gaze-direction sign convention is not confirmed by the supplied dataset documentation.
- The saved threshold CSV was derived from marker-defined calibration windows during development.
- Zero-phase filtering and centered smoothing use future samples, so current playback is offline rather than live/causal.
- No actual mouse or keyboard actions are executed.

## Further details

See [`files/PROJECT_STATUS.md`](files/PROJECT_STATUS.md) for experiment history, detailed metrics, and validation notes. The pooled LOSO artifacts are under [`files/results/final_evaluation/compiled_loso/`](files/results/final_evaluation/compiled_loso/).
