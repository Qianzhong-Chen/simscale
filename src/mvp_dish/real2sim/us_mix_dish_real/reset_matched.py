"""Reset manager that reproduces each real jam episode's first frame in simulation.

Unlike the random reset manager (reset_manager/core.py), every scene here is determined by a real
episode: the same bin and objects (us_mix_dish_real catalog; duplicates allowed), each placed at its
measured first-frame table pose.

Heuristic pipeline (no manual pose entry):
  1. first-frame boxes per instance (metadata/first_frame_labels.json; hand-labelled identities),
  2. SAM2 masks in the calibrated top camera and both wrist cameras (measure_assets.py),
  3. joint multi-view silhouette fit: shared metric shape per identity + per-instance table pose,
  4. left_arm -> sim env-local frame, z from the table height, physics from the catalog prior,
  5. exact footprint check (circles / rotated bin rectangle); overlaps > 3 mm are separated minimally.
An LLM/human review step compares rendered first frames against the real ones; corrections go in
metadata/reset_overrides.json ({episode: {"<instance index>": {"dx": m, "dy": m, "yaw": rad}}})
and are applied last, so every adjustment is explicit and versioned.

The output schema is the reset-manager scene dict consumed by run_reset_policy_verifier.py.

    ~/miniforge3/envs/yam_lab/bin/python reset_matched.py            # write scenes + report
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
MEASUREMENTS = OUT / "measure/measurements.json"
SCENES_DIR = ASSETS / "reset_scenes"
BACKGROUND_USD = ASSETS / "background/jam_station.usd"
REAL_TO_SIM = np.array([0.2525, 0.305])  # left_arm base -> sim env-local (yamlab/configs/robot/yam.yaml)
TABLE_Z_M = 0.7517
DROP_M = 0.005
# Jam table between the walls (sim frame); the arms' front rail bounds x from below.
WORKSPACE_XY_M = [[0.27, 1.03], [-0.60, 0.60]]
# Same tuning as eval_vla.py defaults, applied to the new catalog priors.
PHYSICS_TUNING = {"mass_scale": 0.65, "static_scale": 1.60, "dynamic_scale": 1.45}
MAX_OVERLAP_M = 0.003


def tuned_physics(prior: dict, tuning: dict | None = None) -> dict:
    """Same bounded rule as reset_manager/physics.py::physics_for_asset (identity tuning = raw prior)."""
    m, s, d = prior["mass_kg"], prior["static_friction"], prior["dynamic_friction"]
    t = tuning or PHYSICS_TUNING
    if t == {"mass_scale": 1.0, "static_scale": 1.0, "dynamic_scale": 1.0}:
        return {"mass_kg": m, "static_friction": s, "dynamic_friction": d, "source_mass_kg": m,
                "source_static_friction": s, "source_dynamic_friction": d, "tuning": dict(t),
                "source": "us_mix_dish_real catalog prior"}
    mass = max(m * .5, min(max(.03, m * t["mass_scale"]), m))
    static = min(1.2, s * t["static_scale"])
    dynamic = min(1.0, static * .95, d * t["dynamic_scale"])
    return {"mass_kg": mass, "static_friction": static, "dynamic_friction": dynamic,
            "source_mass_kg": m, "source_static_friction": s, "source_dynamic_friction": d,
            "tuning": dict(t), "source": "us_mix_dish_real catalog prior"}


def footprint(entry: dict, catalog: dict) -> dict:
    a = catalog[entry["asset_id"]]
    x, y = entry["position_m"][:2]
    if a["kind"] == "bin":
        return {"kind": "rect", "c": np.array([x, y]), "half": np.array([a["bounds_m"][1][0], a["bounds_m"][1][1]]),
                "yaw": entry["yaw_rad"]}
    return {"kind": "circle", "c": np.array([x, y]), "r": a["bounds_m"][1][0]}


def penetration(a: dict, b: dict) -> tuple[float, np.ndarray]:
    """Overlap depth (>0 means overlapping) and the unit direction pushing b away from a."""
    if a["kind"] == "rect" and b["kind"] == "circle":
        rot = np.array([[math.cos(a["yaw"]), -math.sin(a["yaw"])], [math.sin(a["yaw"]), math.cos(a["yaw"])]])
        local = rot.T @ (b["c"] - a["c"])
        closest = np.clip(local, -a["half"], a["half"])
        diff = local - closest
        dist = np.linalg.norm(diff)
        if dist == 0:  # centre inside the rectangle
            k = int(np.argmin(a["half"] - np.abs(local)))
            n = np.zeros(2)
            n[k] = np.sign(local[k]) or 1.0
            return b["r"] + a["half"][k] - abs(local[k]), rot @ n
        return b["r"] - dist, rot @ (diff / dist)
    if a["kind"] == "circle" and b["kind"] == "rect":
        depth, n = penetration(b, a)
        return depth, -n
    d = b["c"] - a["c"]
    dist = np.linalg.norm(d)
    return a["r"] + b["r"] - dist, (d / dist if dist > 0 else np.array([1.0, 0.0]))


def separate(entries: list[dict], catalog: dict, log: list) -> None:
    """Push overlapping footprints apart (objects move, the bin stays), minimally and iteratively."""
    for _ in range(50):
        moved = False
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                a, b = footprint(entries[i], catalog), footprint(entries[j], catalog)
                depth, n = penetration(a, b)
                if depth <= MAX_OVERLAP_M:
                    continue
                step = depth - MAX_OVERLAP_M + 1e-4
                if entries[i]["instance_id"].startswith("bin"):
                    entries[j]["position_m"][0] += n[0] * step
                    entries[j]["position_m"][1] += n[1] * step
                else:
                    for e, sgn in ((entries[i], -0.5), (entries[j], 0.5)):
                        e["position_m"][0] += sgn * n[0] * step
                        e["position_m"][1] += sgn * n[1] * step
                log.append({"pair": [entries[i]["instance_id"], entries[j]["instance_id"]], "overlap_m": round(float(depth), 4)})
                moved = True
        if not moved:
            return


def bin_opening(asset: dict) -> dict:
    """Inner opening of a bin in its own frame (origin at the bottom centre), for the verifier's opening rule."""
    g = asset["geometry"]
    hi = asset["bounds_m"][1]
    if "inner" in g:  # SAM 3D bin: inner walls ray-measured on the mesh (sam3d_bins.py)
        inner = {side: [w["at_floor_m"], w["at_rim_m"]] for side, w in g["inner"]["walls"].items()}
        floor_z, rim_z, source = g["inner"]["floor_top_m"], g["inner"]["rim_top_m"], "sam3d_mesh_inner_profile"
    else:  # box frustum: outer rectangle inset by bottom_inset at the base, constant wall thickness
        L, W, H = g["length_m"], g["width_m"], g["height_m"]
        taper, wall, floor_z, rim_z = g.get("bottom_inset_m", 0.0), g["wall_m"], g["floor_m"], g["height_m"]
        f = 1 - floor_z / H
        inner = {"+x": [L / 2 - taper * f - wall, L / 2 - wall], "-x": [L / 2 - taper * f - wall, L / 2 - wall],
                 "+y": [W / 2 - taper * f - wall, W / 2 - wall], "-y": [W / 2 - taper * f - wall, W / 2 - wall]}
        source = "box_frustum_walls"
    return {"rim_z_m": rim_z, "floor_z_m": floor_z, "outer_half_xy_m": [hi[0], hi[1]], "inner_half_m": inner,
            "source": source}


def scene_for_episode(sid: str, labels: dict, measurements: dict, catalog: dict, manifest: dict,
                      overrides: dict, tuning: dict | None = None, bin_suffix: str = "",
                      with_opening: bool = False) -> dict:
    items = labels["episodes"][sid]
    by_index = {}
    for ident, meas in measurements.items():
        for inst in meas["instances"]:
            if inst["episode"] == sid:
                by_index[inst["index"]] = (ident, inst)
    bin_entry, objects = None, []
    fit_report = []
    for idx, item in enumerate(items):
        ident, inst = by_index[idx]
        assert ident == item[0], (sid, idx, ident, item[0])
        asset = catalog[ident]
        if bin_suffix == "_sam3d" and asset["kind"] == "bin":
            asset = catalog[ident + "_sam3d"]  # SAM 3D bin: own USD and bounds (sam3d_bins.py)
        pose = inst["pose"]
        xy = (np.array(pose[:2]) + REAL_TO_SIM).tolist()
        yaw = float(pose[2]) if asset["kind"] == "bin" else 0.0
        ov = overrides.get(sid, {}).get(str(idx), {})
        xy[0] += ov.get("dx", 0.0)
        xy[1] += ov.get("dy", 0.0)
        yaw += ov.get("yaw", 0.0)
        z = TABLE_Z_M + (0.001 if asset["kind"] == "bin" else DROP_M) - asset["bounds_m"][0][2]
        usd = str(ASSETS / asset["usd"])
        if asset["kind"] == "bin" and bin_suffix and bin_suffix != "_sam3d":
            usd = usd.replace(".usd", f"{bin_suffix}.usd")
        entry = {"asset_id": ident, "asset_class": asset["class"], "usd": usd,
                 "local_bounds_m": asset["bounds_m"], "position_m": [xy[0], xy[1], z], "yaw_rad": yaw}
        fit_report.append({"index": idx, "identity": ident, "iou": inst["iou"], "active_views": inst["active_views"],
                           "flags": item[2:], "override": ov or None})
        if asset["kind"] == "bin":
            bin_entry = {"instance_id": "bin_0", **entry}
            if with_opening:
                bin_entry["opening"] = bin_opening(asset)
        else:
            # All 13 objects are surfaces of revolution: containment uses the yaw-free round footprint.
            objects.append({"instance_id": f"object_{len(objects)}", **entry, "footprint": "round",
                            "physics": tuned_physics(asset["physics"], tuning)})
            if with_opening:  # outer profile [[radius, z], ...] for the verifier's opening rule
                objects[-1]["outer_profile_m"] = asset["geometry"]["outer_profile"]
    separation_log: list = []
    separate([bin_entry] + objects, catalog, separation_log)
    ep = manifest[sid]
    return {
        "schema_version": 1, "seed": 0, "layout_attempt": 0,
        "requested_number_of_objects": len(objects), "max_number_of_objects": len(objects),
        "varying_object_number": False, "requested_object_type": None, "randomize_background": False,
        "object_physics_tuning": dict(tuning or PHYSICS_TUNING),
        "background": {"episode_id": "jam_station_20261116", "usd": str(BACKGROUND_USD), "table_texture": None,
                       "tabletop_metadata": "jam station white table (us_mix_dish_real background)",
                       "walls_metadata": "jam station lavender walls with aluminium posts"},
        "table_z_m": TABLE_Z_M, "workspace_xy_m": WORKSPACE_XY_M,
        # Real layouts can have bounding boxes of round objects closer than the random reset's 15 mm
        # AABB gap; exact footprints are checked here instead (separation_log).
        "min_pair_gap_m": -1.0,
        "bin": bin_entry, "objects": objects,
        "source": {"episode_id": ep["episode_id"], "group": ep["group"], "real_outcome": ep["real_outcome"],
                   "real_duration_s": ep["duration_s"], "method": "reset_matched.py measured first-frame poses",
                   "fit": fit_report, "separation_log": separation_log},
    }


def load_inputs() -> tuple[dict, dict, dict, dict, dict]:
    labels = json.loads((ASSETS / "metadata/first_frame_labels.json").read_text())
    measurements = json.loads(MEASUREMENTS.read_text())
    catalog = {a["id"]: a for a in json.loads((ASSETS / "catalog.json").read_text())["assets"]}
    manifest = {e["episode_id"].removeprefix("episode_20261116_"): e for e in
                json.loads((ASSETS / "metadata/source_manifest.json").read_text())["episodes"]}
    ov_path = ASSETS / "metadata/reset_overrides.json"
    overrides = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    return labels, measurements, catalog, manifest, overrides


def build_all(tuning: dict | None = None, bin_suffix: str = "", with_opening: bool = False) -> dict[str, dict]:
    labels, measurements, catalog, manifest, overrides = load_inputs()
    return {sid: scene_for_episode(sid, labels, measurements, catalog, manifest, overrides, tuning, bin_suffix,
                                   with_opening)
            for sid in labels["episodes"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-physics", action="store_true",
                        help="Contact-physics revision: catalog priors without the eval_vla tuning and the v2 bins "
                             "(15 mm thicker colliders); writes reset_scenes_raw_physics/")
    parser.add_argument("--sam3d-bins", action="store_true",
                        help="SAM 3D bins (gray_bin_sam3d / blue_crate_sam3d) with default physics; "
                             "writes reset_scenes_sam3d_bins/")
    args = parser.parse_args()
    if args.raw_physics and args.sam3d_bins:
        parser.error("--raw-physics and --sam3d-bins are separate scene sets")
    tuning = {"mass_scale": 1.0, "static_scale": 1.0, "dynamic_scale": 1.0} if args.raw_physics else None
    bin_suffix = "_v2" if args.raw_physics else ("_sam3d" if args.sam3d_bins else "")
    out_dir = SCENES_DIR
    if args.raw_physics:
        out_dir = SCENES_DIR.with_name("reset_scenes_raw_physics")
    elif args.sam3d_bins:
        out_dir = SCENES_DIR.with_name("reset_scenes_sam3d_bins")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from mvp_dish.real2sim.reset_manager.core import verify_reset_scene
    # Only the SAM 3D scene set carries the bin opening (verifier opening rule); the older sets stay as they were run.
    scenes = build_all(tuning, bin_suffix, with_opening=args.sam3d_bins)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for sid, scene in scenes.items():
        check = verify_reset_scene(scene)
        (out_dir / f"{sid}.json").write_text(json.dumps(scene, indent=1))
        report[sid] = {"group": scene["source"]["group"], "objects": [o["asset_id"] for o in scene["objects"]],
                       "bin": scene["bin"]["asset_id"], "preflight": check["status"], "reasons": check["reasons"],
                       "separations": scene["source"]["separation_log"]}
        print(f'{sid} {scene["source"]["group"]:7s} {check["status"]} bin={scene["bin"]["asset_id"]:10s} '
              f'{[o["asset_id"] for o in scene["objects"]]} sep={len(scene["source"]["separation_log"])} {check["reasons"]}')
    (out_dir / "index.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
