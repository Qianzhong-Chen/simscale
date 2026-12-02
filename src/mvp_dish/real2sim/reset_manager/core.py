"""Seeded, non-stacked initial scenes for the dish-to-bin task.

Reset validity is separate from task outcome. Conservative transformed bounds
provide a certificate of object/object and object/bin separation before Isaac
spawns anything; the companion Isaac runner checks the actual spawned scene.
"""

from __future__ import annotations

import argparse
import copy
from functools import lru_cache
import json
import math
import random
from pathlib import Path

try:  # package import via PYTHONPATH=src
    from .geometry import aabb_gap_xy, rotated_bounds_xy
    from .physics import ObjectPhysicsTuning, physics_for_asset
except ImportError:  # direct CLI execution
    from reset_manager.geometry import aabb_gap_xy, rotated_bounds_xy
    from reset_manager.physics import ObjectPhysicsTuning, physics_for_asset


try:
    from mvp_dish import paths
except ModuleNotFoundError:  # script use with only src/mvp_dish/real2sim on sys.path
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[3]))
    from mvp_dish import paths

ASSET_ROOT = paths.assets("mvp_dish/real2sim")
OUTPUT_ROOT = paths.output("mvp_dish/real2sim")
DEFAULT_CATALOG = ASSET_ROOT / "objects/real2sim/catalog.json"
DEFAULT_BACKGROUND_REGISTRY = ASSET_ROOT / "backgrounds/video_derived/registry.json"
TABLE_Z_M = 0.7517
# Intersect the YAM table_surface collider (x=[.3025,.8975], y=±.65)
# with its visible tan tabletop (x=[.2975,.9975], y=±.552). Keep a margin.
WORKSPACE_XY_M = ((0.325, 0.875), (-0.53, 0.53))
MIN_PAIR_GAP_M = 0.015
BIN_EDGE_CLEARANCE_M = 0.02
_TYPE_ALIASES = {
    "bowl": "bowls", "bowls": "bowls",
    "dish": "dishes", "dishes": "dishes", "plate": "dishes", "plates": "dishes",
    "cup": "cups", "cups": "cups",
    "mug": "mugs", "mugs": "mugs",
    "tumbler": "tumblers", "tumblers": "tumblers",
}
OBJECT_TYPE_CHOICES = tuple(sorted(_TYPE_ALIASES))


class ResetPlacementError(RuntimeError):
    """No valid pose found for a selection that must remain available for review."""

    def __init__(self, scene: dict):
        super().__init__("could not place the locked bin and objects without overlap")
        self.selection_scene = scene


@lru_cache(maxsize=16)
def _read_json_at_mtime(path: str, mtime_ns: int) -> dict:
    """Parse immutable asset registries once per version for large reset batches."""
    return json.loads(Path(path).read_text())


def _read_registry(path: Path) -> dict:
    resolved = Path(path).resolve()
    return _read_json_at_mtime(str(resolved), resolved.stat().st_mtime_ns)


def _aabb_xy(bounds: list[list[float]], xyz: list[float], yaw_rad: float) -> list[list[float]]:
    quat = [math.cos(yaw_rad/2), 0, 0, math.sin(yaw_rad/2)]
    return rotated_bounds_xy(xyz, quat, bounds)


def _inside_workspace(box: list[list[float]], workspace: tuple | list) -> bool:
    return all(workspace[axis][0] <= box[0][axis] and
               box[1][axis] <= workspace[axis][1] for axis in (0, 1))


def verify_reset_scene(scene: dict) -> dict:
    """Certify separation of all asset bounds and their tabletop clearance."""
    reasons = []
    if len(scene["objects"]) != scene["requested_number_of_objects"]:
        reasons.append("object count does not match reset request")
    identities = [row["instance_id"] for row in [scene["bin"], *scene["objects"]]]
    if len(set(identities)) != len(identities):
        reasons.append("reset instance IDs are not unique")
    selection = scene.get("asset_selection")
    if selection is not None:
        if (selection.get("bin_asset_id") != scene["bin"]["asset_id"] or
                selection.get("object_asset_ids") !=
                [row["asset_id"] for row in scene["objects"]]):
            reasons.append("selected bin or objects changed during pose retry")
        background = scene.get("background")
        if (selection.get("background_episode_id") !=
                (background.get("episode_id") if background else None) or
                selection.get("background_usd") !=
                (background.get("usd") if background else None)):
            reasons.append("selected background changed during pose retry")
    for entry in scene["objects"]:
        physics = entry.get("physics")
        if physics is None:
            reasons.append(f"{entry['instance_id']} has no resolved physics")
            continue
        for key in ("mass_kg", "static_friction", "dynamic_friction"):
            value = physics.get(key)
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                reasons.append(f"{entry['instance_id']} has invalid {key}")
        if (physics.get("static_friction") is not None and
                physics.get("dynamic_friction") is not None and
                float(physics["dynamic_friction"]) > float(physics["static_friction"])):
            reasons.append(f"{entry['instance_id']} dynamic friction exceeds static friction")
    boxes = []
    workspace = scene["workspace_xy_m"]
    for entry in [scene["bin"], *scene["objects"]]:
        if not all(math.isfinite(float(value)) for value in [*entry["position_m"], entry["yaw_rad"]]):
            reasons.append(f"{entry['instance_id']} has non-finite pose")
            continue
        box = _aabb_xy(entry["local_bounds_m"], entry["position_m"], entry["yaw_rad"])
        boxes.append((entry["instance_id"], box))
        if not _inside_workspace(box, workspace):
            reasons.append(f"{entry['instance_id']} outside reset workspace")
        bottom = entry["position_m"][2] + entry["local_bounds_m"][0][2]
        if bottom < scene["table_z_m"] + 0.001:
            reasons.append(f"{entry['instance_id']} penetrates or touches table at reset")
    pairs = []
    for index, (first_id, first_box) in enumerate(boxes):
        for second_id, second_box in boxes[index + 1:]:
            gap = aabb_gap_xy(first_box, second_box)
            pairs.append({"first": first_id, "second": second_id, "aabb_gap_m": gap})
            if gap < scene["min_pair_gap_m"] - 1e-9:
                reasons.append(f"{first_id} and {second_id} have only {gap:.4f} m bound gap")
    return {"status": "pass" if not reasons else "fail",
            "reasons": reasons, "pair_gaps": pairs,
            "method": "conservative rotated asset AABBs; Isaac validation remains required"}


def _select_objects(assets: list[dict], count: int, object_type: str | None,
                    rng: random.Random) -> list[dict]:
    by_type: dict[str, list[dict]] = {}
    for row in assets:
        by_type.setdefault(row["class"], []).append(row)
    for group in by_type.values():
        rng.shuffle(group)
    if object_type is not None:
        requested = _TYPE_ALIASES.get(object_type.lower())
        if requested is None or requested not in by_type:
            raise ValueError(f"unknown object type {object_type!r}; choose from {sorted(by_type)}")
        selected = by_type[requested][:count]
        if len(selected) < count:
            remaining = [row for kind, group in by_type.items() if kind != requested for row in group]
            rng.shuffle(remaining)
            selected.extend(remaining[:count-len(selected)])
        return selected
    types = list(by_type)
    rng.shuffle(types)
    selected = []
    while len(selected) < count and any(by_type.values()):
        for kind in types:
            if by_type[kind] and len(selected) < count:
                selected.append(by_type[kind].pop())
        rng.shuffle(types)
    return selected


def _place_locked_selection(scene: dict, first_attempt: int,
                            max_layout_attempts: int) -> dict:
    """Change poses only; selected assets and background remain fixed."""
    for attempt in range(first_attempt, first_attempt + max_layout_attempts):
        candidate = copy.deepcopy(scene)
        candidate["layout_attempt"] = attempt
        rng = random.Random(candidate["seed"] + 1_000_003 * (attempt + 1))
        table_z = candidate["table_z_m"]
        workspace = candidate["workspace_xy_m"]
        min_gap = candidate["min_pair_gap_m"]
        bin_entry = candidate["bin"]
        bounds = bin_entry["local_bounds_m"]
        # Sample every center that leaves the bin inside the reset workspace.
        # Its asymmetric local bounds matter: a fixed center interval would
        # waste edge placements or let a wide bin cross the boundary.
        center_ranges = [
            (workspace[axis][0] - bounds[0][axis] + BIN_EDGE_CLEARANCE_M,
             workspace[axis][1] - bounds[1][axis] - BIN_EDGE_CLEARANCE_M)
            for axis in (0, 1)
        ]
        if any(low > high for low, high in center_ranges):
            raise ResetPlacementError(scene)
        bin_xy = [rng.uniform(low, high) for low, high in center_ranges]
        bin_entry["position_m"] = [*bin_xy, table_z + .005 - bin_entry["local_bounds_m"][0][2]]
        bin_entry["yaw_rad"] = 0.0
        bin_box = _aabb_xy(bin_entry["local_bounds_m"], bin_entry["position_m"], 0.0)
        if not _inside_workspace(bin_box, workspace):
            continue
        placed = [bin_entry]
        for entry in candidate["objects"]:
            bounds = entry["local_bounds_m"]
            for _ in range(300):
                yaw = rng.uniform(-math.pi, math.pi)
                xy = [rng.uniform(*workspace[0]), rng.uniform(*workspace[1])]
                position = [*xy, table_z + .005 - bounds[0][2]]
                box = _aabb_xy(bounds, position, yaw)
                if _inside_workspace(box, workspace) and all(
                    aabb_gap_xy(box, _aabb_xy(other["local_bounds_m"],
                                                other["position_m"], other["yaw_rad"]))
                    >= min_gap for other in placed):
                    entry["position_m"] = position
                    entry["yaw_rad"] = yaw
                    placed.append(entry)
                    break
            else:
                break
        if len(placed) == len(candidate["objects"]) + 1:
            candidate["reset_validation"] = verify_reset_scene(candidate)
            if candidate["reset_validation"]["status"] != "pass":
                raise AssertionError(candidate["reset_validation"])
            return candidate
    raise ResetPlacementError(scene)


def resample_reset(scene: dict, max_layout_attempts: int = 100) -> dict:
    """Retry poses without redrawing assets, bin, or background."""
    if max_layout_attempts < 1:
        raise ValueError("max_layout_attempts must be positive")
    locked = copy.deepcopy(scene)
    locked.setdefault("asset_selection", {
        "bin_asset_id": locked["bin"]["asset_id"],
        "object_asset_ids": [row["asset_id"] for row in locked["objects"]],
        "background_episode_id": (locked.get("background") or {}).get("episode_id"),
        "background_usd": (locked.get("background") or {}).get("usd"),
    })
    return _place_locked_selection(locked, locked.get("layout_attempt", 0) + 1,
                                   max_layout_attempts)


def generate_reset(number_of_objects: int = 3, object_type: str | None = None,
                   seed: int = 42, catalog_path: Path = DEFAULT_CATALOG,
                   max_layout_attempts: int = 100,
                   randomize_background: bool = True,
                   background_episode: str | None = None,
                   background_registry_path: Path = DEFAULT_BACKGROUND_REGISTRY,
                   object_mass_scale: float = 1.0,
                   object_static_friction_scale: float = 1.0,
                   object_dynamic_friction_scale: float = 1.0,
                   varying_object_number: bool = True) -> dict:
    """Choose one bin and distinct assets; rejection-sample separated poses.

    A requested type fills as many slots as its distinct catalog assets allow;
    remaining slots use other types. With no type, the first five slots use
    different types. A failed packing raises instead of emitting an invalid reset.
    """
    if number_of_objects < 1:
        raise ValueError("number_of_objects must be positive")
    max_number_of_objects = number_of_objects
    # A separate stream keeps the asset/layout RNG deterministic for the
    # sampled count and avoids redrawing the count during layout retries.
    if varying_object_number:
        number_of_objects = random.Random(seed ^ 0x5A17).randint(1, max_number_of_objects)
    tuning = ObjectPhysicsTuning(object_mass_scale, object_static_friction_scale,
                                 object_dynamic_friction_scale)
    catalog = _read_registry(catalog_path)["assets"]
    objects = [row for row in catalog if row.get("kind") == "object" and row.get("bounds_m")]
    bins = [row for row in catalog if row.get("kind") == "bin" and row.get("bounds_m")]
    if not bins or max_number_of_objects > len(objects):
        raise ValueError("catalog has no bin or insufficient distinct objects")
    rng = random.Random(seed)
    selected = _select_objects(objects, number_of_objects, object_type, rng)
    if len(selected) != number_of_objects:
        raise ValueError("insufficient catalog objects for requested count")
    bin_asset = rng.choice(bins)
    background = None
    if randomize_background or background_episode is not None:
        records = _read_registry(background_registry_path)["backgrounds"]
        available = [row for row in records if (ASSET_ROOT / row["usd"]).is_file() and
                     (ASSET_ROOT / row["table_texture"]).is_file()]
        if background_episode is not None:
            background = next((row for row in available
                               if row["episode_id"] == background_episode), None)
            if background is None:
                raise ValueError(f"background episode unavailable: {background_episode}")
        else:
            if not available:
                raise ValueError("background registry has no complete visual assets")
            background = rng.choice(available)
        background = {"episode_id": background["episode_id"],
                      "usd": str(ASSET_ROOT / background["usd"]),
                      "table_texture": str(ASSET_ROOT / background["table_texture"]),
                      "tabletop_metadata": background["tabletop_metadata"],
                      "walls_metadata": background["walls_metadata"]}
    bin_entry = {"instance_id": "bin_0", "asset_id": bin_asset["id"],
                 "asset_class": "bins", "usd": bin_asset["usd"],
                 "local_bounds_m": bin_asset["bounds_m"],
                 "position_m": [0, 0, 0], "yaw_rad": 0.0}
    entries = [{"instance_id": f"object_{index}", "asset_id": asset["id"],
                "asset_class": asset["class"], "usd": asset["usd"],
                "local_bounds_m": asset["bounds_m"],
                "physics": physics_for_asset(asset["id"], tuning, asset_usd=asset["usd"]),
                "position_m": [0, 0, 0], "yaw_rad": 0.0}
               for index, asset in enumerate(selected)]
    scene = {"schema_version": 1, "seed": seed, "layout_attempt": 0,
             "requested_number_of_objects": number_of_objects,
             "max_number_of_objects": max_number_of_objects,
             "varying_object_number": varying_object_number,
             "requested_object_type": object_type,
             "randomize_background": randomize_background,
             "object_physics_tuning": tuning.as_dict(),
             "background": background,
             "table_z_m": TABLE_Z_M, "workspace_xy_m": WORKSPACE_XY_M,
             "min_pair_gap_m": MIN_PAIR_GAP_M,
             "asset_selection": {"bin_asset_id": bin_asset["id"],
                                 "object_asset_ids": [row["id"] for row in selected],
                                 "background_episode_id": (background or {}).get("episode_id"),
                                 "background_usd": (background or {}).get("usd")},
             "bin": bin_entry, "objects": entries}
    return _place_locked_selection(scene, 0, max_layout_attempts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--number-of-objects", type=int, default=3,
                        help="Maximum number of objects when varying is enabled")
    parser.add_argument("--fixed-object-number", action="store_true")
    parser.add_argument("--object-type")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--background-registry", type=Path, default=DEFAULT_BACKGROUND_REGISTRY)
    parser.add_argument("--no-background-randomization", action="store_true")
    parser.add_argument("--background-episode")
    parser.add_argument("--object-mass-scale", type=float, default=1.0)
    parser.add_argument("--object-static-friction-scale", type=float, default=1.0)
    parser.add_argument("--object-dynamic-friction-scale", type=float, default=1.0)
    parser.add_argument("--retry-scene", type=Path,
                        help="Resample poses from this scene without changing its assets or bin")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scene = (resample_reset(json.loads(args.retry_scene.read_text())) if args.retry_scene else
             generate_reset(args.number_of_objects, args.object_type, args.seed, args.catalog,
                            randomize_background=not args.no_background_randomization,
                            background_episode=args.background_episode,
                            background_registry_path=args.background_registry,
                            object_mass_scale=args.object_mass_scale,
                            object_static_friction_scale=args.object_static_friction_scale,
                            object_dynamic_friction_scale=args.object_dynamic_friction_scale,
                            varying_object_number=not args.fixed_object_number))
    payload = json.dumps(scene, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
