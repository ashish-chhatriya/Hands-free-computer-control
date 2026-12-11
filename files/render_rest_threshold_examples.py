"""Render S2/S5 detector windows for resting thresholds 1.0 and 2.0."""
import argparse
import os

from evaluate_detector_v2 import evaluate_subject, make_diagnostic_plot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.path.join("..", "DATASET"))
    parser.add_argument("--output-dir", default=os.path.join("results", "diagnostics", "rest_threshold_sweep", "plots"))
    args = parser.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    for subject in ("S2", "S5"):
        for resting in (1.0, 2.0):
            row, data, refs, preds_all, preds, _, _ = evaluate_subject(
                subject, args.data_path, percentile=95,
                detector_options={"resting_threshold": resting},
            )
            make_diagnostic_plot(
                subject, data, refs, preds_all,
                os.path.join(args.output_dir, f"{subject}_rest{resting:g}.png"),
                row["calibration_end_sample"], duration_seconds=12,
            )
    print("[SAVED]", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
