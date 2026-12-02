"""Run reset manager → served VLA → verifier with a timestamped output folder.

Run with Isaac Lab's Python after starting the batched OpenPI server. Each
reset option is one value shared by all environments; seeds vary by env ID.

Example: 
david_chen@whimsy:~/yamlab$ OMNI_KIT_ACCEPT_EULA=YES   ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy/eval_vla.py 
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

POLICY_DIR = Path(__file__).resolve().parent
VLA_DIR = POLICY_DIR / "vla"
VLA_SCRIPTS_DIR = VLA_DIR / "scripts"
SRC = POLICY_DIR.parents[1]
OUTPUT_ROOT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/vla")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(VLA_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_SCRIPTS_DIR))

from mvp_dish.real2sim.reset_manager.core import (  # noqa: E402
    DEFAULT_BACKGROUND_REGISTRY, DEFAULT_CATALOG, OBJECT_TYPE_CHOICES,
)
from run_reset_policy_verifier import run, validate_args  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    evaluation = parser.add_argument_group("evaluation and VLA")
    evaluation.add_argument("--num-envs", type=int, default=32,
                            help="Number of simulation environments evaluated together")
    evaluation.add_argument("--render-mode", choices=("sparse", "dense"), default="dense",
                            help="Sparse renders at chunk boundaries; dense renders during actions")
    evaluation.add_argument("--adaptive-time-limit", action=argparse.BooleanOptionalAction,
                            default=True,
                            help="Set each episode limit from its object count (default on)")
    evaluation.add_argument("--time-limit-per-object", type=float, default=40,
                            metavar="SECONDS",
                            help="Seconds allowed per object in adaptive mode; default 20")
    evaluation.add_argument("--time-limit", "--seconds", dest="seconds", type=float,
                                default=30, metavar="SECONDS",
                                help="Fixed episode limit when adaptive timing is off; default 30 seconds")
    evaluation.add_argument("--chunk-steps", type=int, default=50,
                            help="Policy actions per inference request (1–50)")
    evaluation.add_argument("--vla-host", "--host", dest="host", default="127.0.0.1",
                            help="Host of the running batched OpenPI server")
    evaluation.add_argument("--vla-port", "--port", dest="port", type=int, default=8111,
                            help="Port of the running batched OpenPI server")
    evaluation.add_argument("--microbatch-size", type=int, default=0,
                            help="Cap each request to the existing server; 0 uses the full request. "
                                 "The server may apply a smaller cap of its own.")
    evaluation.add_argument("--device", default="cuda:0",
                            help="Isaac simulation device")
    evaluation.add_argument("--env-spacing", type=float, default=2.5,
                            help="Distance between environment origins in metres")

    reset = parser.add_argument_group("reset manager (shared across environments)")
    reset.add_argument("--number-of-objects", type=int, default=1,
                       metavar="MAX", help="Maximum object count; default 4")
    reset.add_argument("--varying-object-number", action=argparse.BooleanOptionalAction,
                       default=True, help="Sample 1..maximum; use --no-varying-object-number for an exact count")
    reset.add_argument("--object-type", choices=OBJECT_TYPE_CHOICES, metavar="TYPE",
                       help="Restrict object class; omit for a random mix. Choices: %(choices)s")
    reset.add_argument("--base-seed", "--seed", dest="base_seed", type=int, default=888,
                       help="First reset seed; each environment adds its ID")
    reset.add_argument("--randomize-background", action=argparse.BooleanOptionalAction,
                       default=True, help="Sample a source background for each environment")
    reset.add_argument("--background-episode", metavar="EPISODE",
                       help="Pin a source episode ID from the background registry; empty uses random")
    reset.add_argument("--catalog-path", type=Path, default=DEFAULT_CATALOG,
                       help="Object and bin asset catalog JSON")
    reset.add_argument("--background-registry-path", type=Path,
                       default=DEFAULT_BACKGROUND_REGISTRY,
                       help="JSON pool of source background episodes")
    reset.add_argument("--max-layout-attempts", type=int, default=100,
                       help="Maximum placement attempts for each reset")
    reset.add_argument("--object-mass-scale", type=float, default=0.65,
                       metavar="SCALE", help="Object mass multiplier (0.5–1.0)")
    reset.add_argument("--object-static-friction-scale", type=float,
                       default=1.20, metavar="SCALE",
                       help="Object static friction multiplier (1.0–2.5)")
    reset.add_argument("--object-dynamic-friction-scale", type=float,
                       default=1.2, metavar="SCALE",
                       help="Object dynamic friction multiplier (1.0–2.5)")
    return parser


_RANGES = {
    "num_envs": (1, None), "seconds": (0, None),
    "time_limit_per_object": (0, None), "chunk_steps": (1, 50),
    "microbatch_size": (0, None), "port": (1, 65535), "env_spacing": (0, None),
    "number_of_objects": (1, None), "max_layout_attempts": (1, None),
    "object_mass_scale": (0.5, 1.0),
    "object_static_friction_scale": (1.0, 2.5),
    "object_dynamic_friction_scale": (1.0, 2.5),
}


def _interactive_value(action: argparse.Action, answer: str):
    if isinstance(action, argparse.BooleanOptionalAction):
        if answer in ("1", "y", "yes", "true"):
            return True
        if answer in ("2", "n", "no", "false"):
            return False
        raise ValueError("Choose 1/yes or 2/no")
    if action.choices:
        options = ([None] if action.default is None else []) + list(action.choices)
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if answer in action.choices:
            return answer
        raise ValueError("Choose a listed number or value")
    if action.default is None and answer.lower() in ("none", "random"):
        return None
    value = action.type(answer) if action.type else answer
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Enter a finite number")
    if action.dest in _RANGES:
        minimum, maximum = _RANGES[action.dest]
        if value < minimum or (minimum == 0 and value == 0 and action.dest != "microbatch_size") or (
                maximum is not None and value > maximum):
            if maximum is None:
                raise ValueError("Enter a positive value" if minimum == 0
                                 else f"Enter a value of at least {minimum}")
            raise ValueError(f"Enter a value from {minimum} to {maximum}")
    return value


def prompt_for_args(parser: argparse.ArgumentParser, args: argparse.Namespace,
                    input_fn=input) -> argparse.Namespace:
    """Walk through every evaluation and reset setting before a no-arg run."""
    print("\nVLA evaluation setup. Enter keeps the shown value.")
    print("At any question: F skips this group; A starts with all remaining values.\n")
    for group in parser._action_groups:
        if group.title not in ("evaluation and VLA", "reset manager (shared across environments)"):
            continue
        print(f"== {group.title} ==")
        for action in group._group_actions:
            current = getattr(args, action.dest)
            shown = "random mix" if action.dest == "object_type" and current is None else (
                "random episode" if action.dest == "background_episode" and current is None
                else str(current))
            explanation = action.help
            if "%(choices)s" in explanation:
                explanation = explanation.replace("%(choices)s", ", ".join(action.choices))
            print(f"\n{action.option_strings[0]} — {explanation}")
            print(f"Current: {shown}")
            if isinstance(action, argparse.BooleanOptionalAction):
                print("  1) yes    2) no")
            elif action.choices:
                options = ([None] if action.default is None else []) + list(action.choices)
                for index, option in enumerate(options, 1):
                    print(f"  {index}) {'random mix' if option is None else option}")
            else:
                print("  Enter a new value to change it")
            while True:
                try:
                    answer = input_fn("[Enter=keep, F=next group, A=start] > ").strip()
                except (EOFError, KeyboardInterrupt):
                    raise SystemExit("\nEvaluation setup cancelled") from None
                if not answer:
                    break
                if answer.lower() == "f":
                    print("Keeping remaining values in this group.\n")
                    break
                if answer.lower() == "a":
                    print("Starting with remaining values as shown.\n")
                    return args
                try:
                    setattr(args, action.dest, _interactive_value(action, answer))
                    break
                except (ValueError, argparse.ArgumentTypeError) as exc:
                    print(f"Invalid value: {exc}")
            if answer.lower() == "f":
                break
        print()
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    supplied = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(supplied)
    if argv is None and not supplied:
        if not sys.stdin.isatty():
            parser.error("interactive setup needs a terminal; pass CLI arguments for noninteractive use")
        args = prompt_for_args(parser, args)
    args.seeds = None  # reset manager derives base_seed + environment ID
    validate_args(parser, args)
    return args


def main() -> None:
    args = parse_args()
    started_at = datetime.now().astimezone()
    args.output_dir = (OUTPUT_ROOT / started_at.strftime("%Y%m%d") /
                       started_at.strftime("%H%M%S"))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "eval_config.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}, indent=2) + "\n")
    print(f"VLA evaluation output: {args.output_dir}", flush=True)
    run(args)


if __name__ == "__main__":
    main()
