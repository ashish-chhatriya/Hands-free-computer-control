"""Map an inference JSON's directions to configurable dry-run intents only."""
import argparse
import json
import os

from src.command_mapping import build_dry_run_actions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-json", required=True)
    parser.add_argument("--command-map-json", required=True)
    parser.add_argument("--min-probability", type=float, required=True,
                        help="explicit threshold for uncalibrated Extra Trees probabilities")
    parser.add_argument("--fs", type=float, default=256.0)
    parser.add_argument("--refractory-seconds", type=float, default=0.5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    with open(args.inference_json, "r", encoding="utf-8") as stream:
        inference = json.load(stream)
    with open(args.command_map_json, "r", encoding="utf-8") as stream:
        command_map = json.load(stream)
    result = build_dry_run_actions(
        inference.get("classification"), command_map,
        min_probability=args.min_probability,
        sampling_rate=args.fs,
        refractory_seconds=args.refractory_seconds,
    )
    result["threshold"] = args.min_probability
    result["refractory_seconds"] = args.refractory_seconds
    result["input_inference"] = os.path.abspath(args.inference_json)
    result["command_map"] = os.path.abspath(args.command_map_json)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"[DRY RUN] recorded {len(result['actions'])} intended actions; executed none")
    print(f"[SAVED] {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
