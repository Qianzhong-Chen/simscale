"""Run Isaac reset checks until one fixed asset selection gets a valid layout.

Only poses change between attempts. If the chosen assets cannot be validated
within the attempt budget, the run fails with that selection recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from .core import (DEFAULT_BACKGROUND_REGISTRY, OUTPUT_ROOT, ResetPlacementError,
                                generate_reset, resample_reset)
except ImportError:  # direct CLI execution
    from reset_manager.core import (DEFAULT_BACKGROUND_REGISTRY, OUTPUT_ROOT, ResetPlacementError,
                                        generate_reset, resample_reset)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def selection_signature(scene: dict) -> tuple:
    """Freeze all selected USD identities while allowing corrected bounds and poses."""
    return ((scene["bin"]["asset_id"], scene["bin"]["usd"]),
            tuple((row["asset_id"], row["usd"],
                   json.dumps(row.get("physics"), sort_keys=True)) for row in scene["objects"]),
            ((scene.get("background") or {}).get("episode_id"),
             (scene.get("background") or {}).get("usd")))


def run_locked_selection(number_of_objects: int = 3, object_type: str | None = None,
                         seed: int = 42, max_sim_attempts: int = 20,
                         output_dir: Path | None = None,
                         isaac_python: Path | None = None,
                         randomize_background: bool = True,
                         background_episode: str | None = None,
                         background_registry_path: Path = DEFAULT_BACKGROUND_REGISTRY,
                         object_mass_scale: float = 1.0,
                         object_static_friction_scale: float = 1.0,
                         object_dynamic_friction_scale: float = 1.0,
                         varying_object_number: bool = True) -> dict:
    """Never redraw the bin or objects in response to a failed reset check."""
    if max_sim_attempts < 1:
        raise ValueError("max_sim_attempts must be positive")
    output = output_dir or OUTPUT_ROOT / "verifier_reset" / f"seed_{seed}"
    output = output.resolve()
    if (output / "reset_run.json").exists():
        raise FileExistsError(f"reset run already exists; choose a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    try:
        scene = generate_reset(number_of_objects, object_type, seed,
                               randomize_background=randomize_background,
                               background_episode=background_episode,
                               background_registry_path=background_registry_path,
                               object_mass_scale=object_mass_scale,
                               object_static_friction_scale=object_static_friction_scale,
                               object_dynamic_friction_scale=object_dynamic_friction_scale,
                               varying_object_number=varying_object_number)
    except ResetPlacementError as exc:
        write_json(output / "locked_selection_without_layout.json", exc.selection_scene)
        report = {"seed": seed,
                  "requested_number_of_objects": exc.selection_scene["requested_number_of_objects"],
                  "max_number_of_objects": number_of_objects,
                  "varying_object_number": varying_object_number,
                  "requested_object_type": object_type,
                  "asset_selection": exc.selection_scene["asset_selection"],
                  "status": "not_validated", "attempts": [],
                  "reasons": [str(exc)]}
        write_json(output / "reset_run.json", report)
        return report
    selection = scene["asset_selection"]
    signature = selection_signature(scene)
    write_json(output / "locked_selection.json", scene)
    history = []
    for attempt in range(max_sim_attempts):
        attempt_dir = output / f"attempt_{attempt:02d}"
        input_path = attempt_dir / "input_reset_scene.json"
        write_json(input_path, scene)
        command = [str(isaac_python or sys.executable),
                   str(Path(__file__).with_name("reset_isaac.py")),
                   "--scene", str(input_path), "--output-dir", str(attempt_dir),
                   "--headless", "--enable_cameras", "--batch-exit"]
        environment = os.environ.copy()
        environment.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        with (attempt_dir / "isaac.log").open("w") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=environment, check=False)
        result_path = attempt_dir / "reset_validation.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        passed = bool(completed.returncode == 0 and result and result["status"] == "pass")
        history.append({"attempt": attempt, "layout_attempt": scene["layout_attempt"],
                        "validator_exit_code": completed.returncode,
                        "status": "pass" if passed else result["status"] if result else "error",
                        "reasons": result.get("reasons", []) if result else ["validator produced no result"],
                        "directory": str(attempt_dir)})
        run_report = {"seed": seed,
                      "requested_number_of_objects": scene["requested_number_of_objects"],
                      "max_number_of_objects": number_of_objects,
                      "varying_object_number": varying_object_number,
                      "requested_object_type": object_type, "asset_selection": selection,
                      "status": "pass" if passed else "in_progress", "attempts": history}
        write_json(output / "reset_run.json", run_report)
        if passed:
            corrected_path = attempt_dir / "reset_scene.json"
            accepted = (json.loads(corrected_path.read_text()) if corrected_path.exists()
                        else scene)
            if accepted["asset_selection"] != selection or selection_signature(accepted) != signature:
                raise RuntimeError("accepted reset changed its locked bin/object selection")
            write_json(output / "accepted_reset_scene.json", accepted)
            return run_report
        if attempt == max_sim_attempts - 1:
            break
        retry_path = attempt_dir / "next_reset_scene.json"
        if retry_path.exists():
            scene = json.loads(retry_path.read_text())
        else:
            corrected_path = attempt_dir / "reset_scene.json"
            corrected_scene = (json.loads(corrected_path.read_text()) if corrected_path.exists()
                               else scene)
            try:
                scene = resample_reset(corrected_scene)
            except ResetPlacementError as exc:
                history[-1]["reasons"].append(str(exc))
                break
        if scene["asset_selection"] != selection or selection_signature(scene) != signature:
            raise RuntimeError("reset retry changed its locked bin/object selection")
    run_report["status"] = "not_validated"
    run_report["reasons"] = ["attempt limit reached with the same selected assets"]
    write_json(output / "reset_run.json", run_report)
    return run_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--number-of-objects", type=int, default=3)
    parser.add_argument("--fixed-object-number", action="store_true")
    parser.add_argument("--object-type")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-sim-attempts", type=int, default=20)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--isaac-python", type=Path)
    parser.add_argument("--no-background-randomization", action="store_true")
    parser.add_argument("--background-episode")
    parser.add_argument("--background-registry", type=Path, default=DEFAULT_BACKGROUND_REGISTRY)
    parser.add_argument("--object-mass-scale", type=float, default=1.0)
    parser.add_argument("--object-static-friction-scale", type=float, default=1.0)
    parser.add_argument("--object-dynamic-friction-scale", type=float, default=1.0)
    args = parser.parse_args()
    report = run_locked_selection(args.number_of_objects, args.object_type, args.seed,
                                  args.max_sim_attempts, args.output_dir, args.isaac_python,
                                  not args.no_background_randomization,
                                  args.background_episode, args.background_registry,
                                  args.object_mass_scale, args.object_static_friction_scale,
                                  args.object_dynamic_friction_scale,
                                  not args.fixed_object_number)
    print(json.dumps({"status": report["status"],
                      "asset_selection": report["asset_selection"],
                      "attempt_count": len(report["attempts"])}, indent=2))
    if report["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
