"""Configurable dry-run mapping from direction labels to intended actions.

This module records action intents only. It never sends keyboard, mouse, or OS
commands. The confidence supplied by Extra Trees is not calibrated.
"""
import math


SIMULATED_GESTURE_OUTPUTS = {
    "LEFT": "SIMULATED COMMAND: MOVE LEFT",
    "RIGHT": "SIMULATED COMMAND: MOVE RIGHT",
    "UP": "SIMULATED COMMAND: MOVE UP",
    "DOWN": "SIMULATED COMMAND: MOVE DOWN",
    "BLINK": "BLINK DETECTED",
    "CENTER": "NO MOVEMENT DETECTED",
    "CENTRE": "NO MOVEMENT DETECTED",
}


def map_gesture_to_command(gesture, execute=False, verbose=False):
    """Legacy display-only mapping used by ``main.py``.

    Physical command execution is intentionally unsupported. The compatibility
    function returns text for the offline demo and refuses execution requests.
    """
    if execute:
        raise RuntimeError("Computer command execution is disabled; use display-only simulation.")
    label = str(gesture).strip().upper()
    output = SIMULATED_GESTURE_OUTPUTS.get(label, "UNKNOWN MOVEMENT")
    if verbose:
        print(output)
    return output


def build_dry_run_actions(classification, command_map, min_probability,
                          sampling_rate=256, refractory_seconds=0.5):
    if not 0 <= min_probability <= 1:
        raise ValueError("min_probability must be in [0, 1].")
    if sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive.")
    if refractory_seconds < 0:
        raise ValueError("refractory_seconds cannot be negative.")
    refractory_samples = int(round(refractory_seconds * sampling_rate))
    actions, rejected = [], []
    last_action_sample = {}

    for event in classification or []:
        direction = event.get("predicted_direction")
        probability = event.get("uncalibrated_class_probability")
        start_sample = int(event.get("start_sample", -1))
        if direction is None:
            rejected.append({"start_sample": start_sample, "reason": "no_direction"})
            continue
        if probability is None or not math.isfinite(float(probability)):
            rejected.append({"start_sample": start_sample, "reason": "missing_probability"})
            continue
        if float(probability) < min_probability:
            rejected.append({"start_sample": start_sample, "reason": "below_probability_threshold"})
            continue
        mapped = command_map.get(direction)
        if mapped is None:
            rejected.append({"start_sample": start_sample, "reason": "unmapped_direction"})
            continue
        action = mapped.get("action") if isinstance(mapped, dict) else str(mapped)
        if not action:
            rejected.append({"start_sample": start_sample, "reason": "empty_action_mapping"})
            continue
        previous = last_action_sample.get(action)
        if previous is not None and start_sample - previous < refractory_samples:
            rejected.append({"start_sample": start_sample, "reason": "refractory_repeat",
                             "action": action})
            continue
        last_action_sample[action] = start_sample
        actions.append({
            "mode": "DRY_RUN_ONLY",
            "start_sample": start_sample,
            "pair_id": event.get("pair_id"),
            "direction": direction,
            "uncalibrated_class_probability": float(probability),
            "configured_action": action,
            "description": mapped.get("description") if isinstance(mapped, dict) else None,
            "executed": False,
        })
    return {"actions": actions, "rejected": rejected,
            "execution_enabled": False,
            "confidence_warning": "Probability is uncalibrated; dry-run actions are logged only."}
