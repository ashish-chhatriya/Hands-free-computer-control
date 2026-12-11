import unittest
from unittest.mock import patch

import numpy as np

from src.features import (FEATURE_COLUMNS, FEATURE_SETS, extract_event_feature_vector,
                          extract_signal_features)
from src.inference import calibrate_velocity_threshold, predict_eye_events
from src.ml_model import build_random_forest
from src.pairing import pair_forward_returns
from src.preprocessing import preprocess_eog, preprocess_subject
from src.segmentation_v2 import detect_velocity_events
from src.segmentation_v3 import detect_eog_events, preprocess_signals
from evaluate_peak_phase_sweep import peak_phase_matches
from evaluate_detected_classifier import predict_and_score
from src.command_mapping import build_dry_run_actions, map_gesture_to_command
from eog_demo import build_event_rows, direction_output


def synthetic_velocity_data(pulses, size=240, vertical_peak=0.0):
    velocity = np.zeros(size, dtype=float)
    h = np.zeros(size, dtype=float)
    v = np.zeros(size, dtype=float)
    for start, end in pulses:
        velocity[start:end] = 10.0
    if vertical_peak:
        for start, end in pulses:
            v[start:end] = vertical_peak
    return {
        "subject": "synthetic",
        "velocity_magnitude": velocity,
        "horizontal_eog_proc": h,
        "vertical_eog_proc": v,
    }


class PreprocessingTests(unittest.TestCase):
    def test_derivatives_and_magnitude_are_per_sample(self):
        x = np.linspace(0, 1, 2048)
        data = {"horizontal_eog": np.sin(2 * np.pi * x),
                "vertical_eog": np.cos(2 * np.pi * x)}
        preprocess_subject(data, fs=256)
        np.testing.assert_allclose(data["horizontal_eog_velocity"],
                                   np.gradient(data["horizontal_eog_proc"]))
        np.testing.assert_allclose(data["vertical_eog_velocity"],
                                   np.gradient(data["vertical_eog_proc"]))
        np.testing.assert_allclose(data["velocity_magnitude"],
                                   np.hypot(data["horizontal_eog_velocity"],
                                            data["vertical_eog_velocity"]))

    def test_nonfinite_samples_are_interpolated(self):
        x = np.linspace(0, 1, 512)
        x[100] = np.nan
        result = preprocess_eog(x, fs=256)
        self.assertTrue(np.isfinite(result).all())

    def test_v3_reports_sample_derivative_units(self):
        x = np.linspace(0, 5, 1024)
        proc = preprocess_signals(np.sin(x), np.cos(x), fs=256)
        self.assertEqual(proc["derivative_units"], "signal units/sample")
        np.testing.assert_allclose(proc["horizontal_velocity"],
                                   np.gradient(proc["horizontal_eog_proc"]))


class DetectionTests(unittest.TestCase):
    def test_legacy_main_mapping_is_display_only(self):
        self.assertEqual(map_gesture_to_command("left", execute=False),
                         "SIMULATED COMMAND: MOVE LEFT")
        self.assertEqual(map_gesture_to_command("BLINK", execute=False), "BLINK DETECTED")
        with self.assertRaises(RuntimeError):
            map_gesture_to_command("RIGHT", execute=True)

    def test_main_import_restores_legacy_mapping(self):
        import main
        self.assertIs(main.map_gesture_to_command, map_gesture_to_command)

    def test_configurable_dry_run_filters_low_confidence_and_repeats(self):
        classification = [
            {"start_sample": 100, "pair_id": 1, "predicted_direction": "LEFT",
             "uncalibrated_class_probability": 0.8},
            {"start_sample": 200, "pair_id": 2, "predicted_direction": "LEFT",
             "uncalibrated_class_probability": 0.9},
            {"start_sample": 210, "pair_id": 3, "predicted_direction": "RIGHT",
             "uncalibrated_class_probability": 0.7},
            {"start_sample": 400, "pair_id": 4, "predicted_direction": "UP",
             "uncalibrated_class_probability": 0.4},
        ]
        result = build_dry_run_actions(
            classification, {"LEFT": "LOG_LEFT", "RIGHT": "LOG_RIGHT", "UP": "LOG_UP"},
            min_probability=0.6, sampling_rate=256, refractory_seconds=0.5,
        )
        self.assertFalse(result["execution_enabled"])
        self.assertEqual(len(result["actions"]), 2)
        self.assertTrue(all(action["executed"] is False for action in result["actions"]))
        self.assertEqual({item["reason"] for item in result["rejected"]},
                         {"refractory_repeat", "below_probability_threshold"})

    def test_grouped_e2e_recall_uses_only_heldout_target_groups(self):
        class LeftClassifier:
            def predict(self, features):
                return np.array(["LEFT"] * len(features))

        event = {"start_sample": 10, "end_sample": 18, "event_type": "FORWARD",
                 "h": np.arange(8, dtype=float), "v": np.zeros(8),
                 "diagnostic_trial_group": 1}
        ref1 = {"event_code": 1, "direction_label": "LEFT", "pair_id": 1}
        ref2 = {"event_code": 1, "direction_label": "RIGHT", "pair_id": 2}
        cache = {"eval_events": [event], "event_to_reference": {id(event): ref1},
                 "reference_forward": [ref1, ref2]}
        result = predict_and_score(LeftClassifier(), cache, [event], reference_groups={1})
        self.assertEqual(result["n_reference_directional_forward"], 1)
        self.assertEqual(result["end_to_end_recall"], 1.0)

    def test_optional_direction_classifier_receives_sixteen_eog_features(self):
        class FixedClassifier:
            def predict(self, features):
                self.shape = features.shape
                return np.array(["LEFT"] * len(features))

        t = np.arange(1024) / 256
        h = 100 * np.tanh((t - 1.0) * 30) - 100 * np.tanh((t - 2.0) * 30)
        v = np.zeros_like(h)
        classifier = FixedClassifier()
        result = predict_eye_events(h, v, sampling_rate=256,
                                    velocity_trigger_threshold=1.0,
                                    resting_threshold=0.5,
                                    min_trigger_samples=3,
                                    classifier=classifier)
        self.assertEqual(classifier.shape[1], 16)
        self.assertEqual(len(result["classification"]), 1)
        self.assertEqual(result["classification"][0]["predicted_direction"], "LEFT")
        self.assertEqual(result["commands"], [])
        excluded_result = predict_eye_events(
            h, v, sampling_rate=256, velocity_trigger_threshold=1.0,
            resting_threshold=0.5, min_trigger_samples=3, classifier=classifier,
            classification_exclude_intervals=[(0, 400)],
        )
        self.assertEqual(excluded_result["classification"], [])

    def test_inference_selects_extended_features_from_classifier_dimension(self):
        class ExtendedClassifier:
            n_features_in_ = 24

            def predict(self, features):
                self.shape = features.shape
                return np.array(["LEFT"] * len(features))

        t = np.arange(1024) / 256
        h = 100 * np.tanh((t - 1.0) * 30) - 100 * np.tanh((t - 2.0) * 30)
        classifier = ExtendedClassifier()
        result = predict_eye_events(h, np.zeros_like(h), sampling_rate=256,
                                    velocity_trigger_threshold=1.0,
                                    resting_threshold=0.5,
                                    min_trigger_samples=3,
                                    classifier=classifier)
        self.assertEqual(classifier.shape[1], 24)
        self.assertEqual(len(result["classification"]), 1)

    def test_peak_phase_matching_is_one_to_one(self):
        events = [{"start_sample": 10, "end_sample": 20},
                  {"start_sample": 11, "end_sample": 19},
                  {"start_sample": 22, "end_sample": 32}]
        references = [{"start_sample": 10, "end_sample": 20},
                      {"start_sample": 22, "end_sample": 32}]
        velocity = np.zeros(40)
        velocity[15] = 10
        velocity[27] = 9
        matches = peak_phase_matches(events, references, velocity)
        self.assertEqual(len(matches), 2)
        self.assertEqual(set(matches.values()), {0, 1})

    def test_prompted_calibration_returns_sample_units_and_intervals(self):
        t = np.arange(4096) / 256
        h = 100 * np.tanh((t - 2.0) * 20) - 100 * np.tanh((t - 6.0) * 20)
        v = 80 * np.tanh((t - 4.0) * 20)
        calibration = calibrate_velocity_threshold(
            h, v, [(400, 700), (900, 1200), (1400, 1700)], sampling_rate=256
        )
        self.assertGreater(calibration["threshold"], 0)
        self.assertEqual(calibration["threshold_units"], "signal units/sample")
        self.assertEqual(calibration["calibration_samples"], 900)
        self.assertEqual(len(calibration["per_interval_percentiles"]), 3)

    def test_prompted_calibration_rejects_invalid_windows(self):
        with self.assertRaises(ValueError):
            calibrate_velocity_threshold(np.zeros(100), np.zeros(100), [(90, 110)])

    def test_minimum_consecutive_trigger_duration(self):
        data = synthetic_velocity_data([(30, 34)])
        events = detect_velocity_events(data, high_threshold=5, resting_threshold=1,
                                        smoothing_samples=1, min_trigger_samples=5,
                                        blink_amplitude_threshold=400)
        self.assertEqual(events, [])
        self.assertEqual(data["velocity_detection_report"]["n_qualified_trigger_runs"], 0)

    def test_hysteresis_boundaries_expand_to_resting_level(self):
        data = synthetic_velocity_data([(20, 40)])
        data["velocity_magnitude"][18:20] = 2
        data["velocity_magnitude"][40:43] = 2
        events = detect_velocity_events(data, high_threshold=5, resting_threshold=1,
                                        smoothing_samples=1, min_trigger_samples=5,
                                        blink_amplitude_threshold=400)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["start_sample"], events[0]["end_sample"]), (18, 43))

    def test_close_events_merge_within_50ms(self):
        data = synthetic_velocity_data([(20, 27), (35, 42)])
        events = detect_velocity_events(data, high_threshold=5, resting_threshold=1,
                                        smoothing_samples=1, min_trigger_samples=5,
                                        merge_gap_seconds=0.05,
                                        blink_amplitude_threshold=400)
        self.assertEqual(len(events), 1)
        self.assertEqual(data["velocity_detection_report"]["n_events_merged"], 1)

    def test_blink_rejects_entire_detected_window(self):
        data = synthetic_velocity_data([(30, 45)], vertical_peak=401)
        events = detect_velocity_events(data, high_threshold=5, resting_threshold=1,
                                        smoothing_samples=1, min_trigger_samples=5,
                                        blink_amplitude_threshold=400)
        self.assertEqual(events, [])
        self.assertEqual(len(data["rejected_blink_events"]), 1)

    def test_recording_edges_and_duration_units(self):
        data = synthetic_velocity_data([(0, 8), (232, 240)])
        events = detect_velocity_events(data, fs=256, high_threshold=5,
                                        resting_threshold=1, smoothing_samples=1,
                                        min_trigger_samples=5,
                                        blink_amplitude_threshold=400)
        self.assertEqual(events[0]["start_sample"], 0)
        self.assertEqual(events[-1]["end_sample"], 240)
        self.assertAlmostEqual(events[0]["duration_s"], events[0]["n_samples"] / 256)

    def test_inference_detector_accepts_only_eog_arrays(self):
        t = np.arange(2048) / 256
        h = 100 * np.tanh((t - 2.0) * 20)
        v = np.zeros_like(h)
        result = detect_eog_events(h, v, fs=256, strategy="separate")
        self.assertIn("events", result)
        self.assertNotIn("ControlSignal", result)
        self.assertNotIn("TargetGA", result)

    def test_inference_runs_when_ground_truth_mat_loader_is_unavailable(self):
        h = np.zeros(2048, dtype=float)
        v = np.zeros(2048, dtype=float)
        with patch("scipy.io.loadmat", side_effect=AssertionError("MAT load is forbidden")):
            result = predict_eye_events(h, v, sampling_rate=256,
                                        velocity_trigger_threshold=8.0)
        self.assertEqual(result["events"], [])
        self.assertIsNone(result["classification"])
        self.assertEqual(result["commands"], [])

    def test_v3_rejects_missing_or_mismatched_channel(self):
        with self.assertRaises(ValueError):
            detect_eog_events(np.zeros(100), np.zeros(99), fs=256)


class PairingAndModelTests(unittest.TestCase):
    def test_demo_displays_only_classifier_directions_and_detected_blinks(self):
        self.assertEqual(direction_output("LEFT"), "⬅️ SIMULATED COMMAND: MOVE LEFT")
        self.assertEqual(direction_output("OTHER"), "UNKNOWN MOVEMENT")
        result = {
            "events": [
                {"start_sample": 10, "end_sample": 20, "event_type": "FORWARD", "pair_id": 1},
                {"start_sample": 30, "end_sample": 40, "event_type": "RETURN", "pair_id": 1},
                {"start_sample": 50, "end_sample": 55},
            ],
            "rejected_blinks": [
                {"start_sample": 60, "end_sample": 80, "event_type": "BLINK_REJECTED"},
            ],
            "classification": [{"pair_id": 1, "predicted_direction": "RIGHT",
                                "uncalibrated_class_probability": 0.877}],
        }
        rows = build_event_rows(result)
        self.assertEqual([row[1] for row in rows], [
            "EYE MOVEMENT", "RETURN MOVEMENT", "UNPAIRED MOVEMENT", "BLINK",
        ])
        self.assertEqual(rows[0][2], "➡️ SIMULATED COMMAND: MOVE RIGHT")
        self.assertAlmostEqual(rows[0][3], 0.877)
        self.assertEqual(rows[-1][2], "👁️ BLINK DETECTED")
        self.assertIsNone(rows[-1][3])
        self.assertEqual(build_event_rows({"events": [], "rejected_blinks": [], "classification": None}), [])

    def test_forward_return_pair_uses_opposite_waveform_and_gap(self):
        forward = {"start_sample": 10, "h": np.r_[np.zeros(8), np.ones(8) * 10],
                   "v": np.zeros(16)}
        return_event = {"start_sample": 266, "h": np.r_[np.ones(8) * 10, np.zeros(8)],
                        "v": np.zeros(16)}
        paired = pair_forward_returns([forward, return_event], require_opposite=True)
        self.assertEqual(len(paired["pairs"]), 1)
        self.assertEqual(paired["pairs"][0]["forward"]["event_type"], "FORWARD")
        self.assertEqual(paired["pairs"][0]["return"]["event_type"], "RETURN")

    def test_incomplete_pair_remains_unmatched(self):
        event = {"start_sample": 10, "h": np.arange(8), "v": np.zeros(8)}
        result = pair_forward_returns([event])
        self.assertEqual(result["pairs"], [])
        self.assertEqual(result["unmatched"], [event])

    def test_feature_dimensions_and_classifier_input(self):
        features = extract_signal_features(np.array([0.0, 1.0, 0.0]), fs=256)
        self.assertEqual(len(FEATURE_COLUMNS), 16)
        self.assertEqual(len(features), 8)
        x = np.tile(np.arange(16, dtype=float), (8, 1))
        y = np.array(["LEFT", "RIGHT", "UP", "DOWN"] * 2)
        model = build_random_forest().fit(x, y)
        pred = model.predict(x[:3])
        self.assertEqual(pred.shape, (3,))
        self.assertTrue(set(pred).issubset(set(y)))

    def test_temporal_feature_set_preserves_baseline_and_adds_eight_features(self):
        h = np.r_[np.zeros(20), np.ones(20) * 100]
        v = np.zeros_like(h)
        baseline = extract_event_feature_vector(h, v, feature_set="baseline16")
        extended = extract_event_feature_vector(h, v, feature_set="extended24")
        self.assertEqual(len(FEATURE_SETS["baseline16"]), 16)
        self.assertEqual(len(FEATURE_SETS["extended24"]), 24)
        np.testing.assert_allclose(extended[:16], baseline)
        self.assertAlmostEqual(extended[16], len(h) / 256)
        self.assertGreater(extended[17], 0)

    def test_temporal_features_reject_empty_or_mismatched_channels(self):
        with self.assertRaises(ValueError):
            extract_event_feature_vector([], [])
        with self.assertRaises(ValueError):
            extract_event_feature_vector([0, 1], [0])


if __name__ == "__main__":
    unittest.main()
