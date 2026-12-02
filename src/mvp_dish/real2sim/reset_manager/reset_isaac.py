"""Check one generated reset against the actual Isaac collision scene."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--scene", type=Path, help="Existing reset JSON; otherwise generate from the options below")
parser.add_argument("--number-of-objects", type=int, default=3)
parser.add_argument("--fixed-object-number", action="store_true")
parser.add_argument("--object-type")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--object-mass-scale", type=float, default=1.0)
parser.add_argument("--object-static-friction-scale", type=float, default=1.0)
parser.add_argument("--object-dynamic-friction-scale", type=float, default=1.0)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sensors.contact_sensor import ContactSensor, ContactSensorCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.sim.utils import get_current_stage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reset_manager.core import generate_reset, resample_reset, verify_reset_scene  # noqa: E402
from reset_manager.physics import apply_scene_physics  # noqa: E402

DT = 1 / 120


def bounds_enclose(actual: list[list[float]], declared: list[list[float]]) -> bool:
    return all(declared[0][axis] - .001 <= actual[0][axis] and
               actual[1][axis] <= declared[1][axis] + .001 for axis in range(3))


def audit_usd_bounds(entry: dict) -> dict:
    """Ensure catalog bounds enclose the actual authored USD geometry."""
    stage = Usd.Stage.Open(entry["usd"])
    if stage is None or not stage.GetDefaultPrim():
        raise ValueError(f"cannot open USD geometry for {entry['asset_id']}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                             useExtentsHint=False)
    bounds = cache.ComputeLocalBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    actual = [list(bounds.GetMin()), list(bounds.GetMax())]
    declared = entry["local_bounds_m"]
    return {"instance_id": entry["instance_id"], "asset_id": entry["asset_id"],
            "actual_local_bounds_m": actual, "catalog_bounds_m": declared,
            "catalog_encloses_usd": bounds_enclose(actual, declared)}


def save_failed_reset(output: Path, scene: dict, result: dict) -> None:
    """Keep selection fixed and materialize the next pose candidate on failure."""
    try:
        retry = resample_reset(scene)
    except RuntimeError as exc:
        result["next_candidate_error"] = str(exc)
    else:
        next_path = output / "next_reset_scene.json"
        next_path.write_text(json.dumps(retry, indent=2) + "\n")
        result["next_candidate"] = str(next_path)
        result["selection_preserved"] = (
            retry["asset_selection"] == scene["asset_selection"])
    (output / "reset_validation.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = json.loads(args.scene.read_text()) if args.scene else generate_reset(
        args.number_of_objects, args.object_type, args.seed,
        object_mass_scale=args.object_mass_scale,
        object_static_friction_scale=args.object_static_friction_scale,
        object_dynamic_friction_scale=args.object_dynamic_friction_scale,
        varying_object_number=not args.fixed_object_number)
    scene.setdefault("asset_selection", {
        "bin_asset_id": scene["bin"]["asset_id"],
        "object_asset_ids": [row["asset_id"] for row in scene["objects"]],
    })
    initial_bounds_audit = [audit_usd_bounds(entry) for entry in [scene["bin"], *scene["objects"]]]
    bounds_corrections = []
    for entry, audit in zip([scene["bin"], *scene["objects"]], initial_bounds_audit):
        if not audit["catalog_encloses_usd"]:
            original = entry["local_bounds_m"]
            actual = audit["actual_local_bounds_m"]
            entry["local_bounds_m"] = [
                [min(original[0][axis], actual[0][axis] - .001) for axis in range(3)],
                [max(original[1][axis], actual[1][axis] + .001) for axis in range(3)],
            ]
            bounds_corrections.append({"instance_id": entry["instance_id"],
                                       "old_bounds_m": original,
                                       "conservative_bounds_m": entry["local_bounds_m"]})
    bounds_audit = [
        {**audit, "catalog_bounds_m": entry["local_bounds_m"],
         "catalog_encloses_usd": bounds_enclose(audit["actual_local_bounds_m"],
                                                entry["local_bounds_m"])}
        for entry, audit in zip([scene["bin"], *scene["objects"]], initial_bounds_audit)
    ]
    if not all(row["catalog_encloses_usd"] for row in bounds_audit):
        raise RuntimeError("corrected reset bounds still do not enclose USD geometry")
    static = verify_reset_scene(scene)
    scene["reset_validation"] = static
    (output / "reset_scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    if static["status"] != "pass":
        result = {"status": "fail", "phase": "corrected_bounds_preflight",
                  "static": static, "source_bounds_audit": initial_bounds_audit,
                  "usd_bounds_audit": bounds_audit,
                  "bounds_corrections": bounds_corrections,
                  "reasons": static["reasons"]}
        save_failed_reset(output, scene, result)
        print(json.dumps(result), flush=True)
        if args.batch_exit: os._exit(2)
        app.close()
        raise SystemExit(2)
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    light = sim_utils.DomeLightCfg(intensity=1800, color=(1, .98, .95))
    light.func("/World/Light", light)
    table = sim_utils.CuboidCfg(
        size=(1.5, 1.0, .04), collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.46, .44, .41), roughness=.8),
    )
    table.func("/World/Table", table, translation=(.675, 0, scene["table_z_m"]-.02))
    if scene.get("background"):
        visual = sim_utils.UsdFileCfg(usd_path=scene["background"]["usd"])
        visual.func("/World/VideoDerivedBackground", visual)
    bin_entry = scene["bin"]
    bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_entry["usd"])
    bin_cfg.func("/World/ResetBin", bin_cfg, translation=bin_entry["position_m"])
    objects = {}
    sensors = {}
    paths = {row["instance_id"]: f"/World/ResetObject_{row['instance_id']}"
             for row in scene["objects"]}
    for row in scene["objects"]:
        name = row["instance_id"]
        yaw = row["yaw_rad"]
        objects[name] = RigidObject(RigidObjectCfg(
            prim_path=paths[name],
            spawn=sim_utils.UsdFileCfg(usd_path=row["usd"], activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(row["position_m"]),
                rot=(math.cos(yaw/2), 0, 0, math.sin(yaw/2))),
        ))
        filters = ["/World/ResetBin", *(path for other, path in paths.items() if other != name)]
        sensors[name] = ContactSensor(ContactSensorCfg(
            prim_path=paths[name], update_period=0.0,
            filter_prim_paths_expr=filters,
        ))
    physics_applied = apply_scene_physics(get_current_stage(), scene, paths)
    camera = Camera(CameraCfg(
        prim_path="/World/ResetCamera", update_period=0,
        height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=22, horizontal_aperture=20.955),
    ))
    sim.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[1.23, -.84, 1.48]], device=sim.device),
        torch.tensor([[.69, 0, scene["table_z_m"]]], device=sim.device),
    )
    max_filtered_contact = {name: 0.0 for name in objects}
    saw_contact_matrix = {name: False for name in objects}
    initial_positions = {row["instance_id"]: np.array(row["position_m"])
                         for row in scene["objects"]}
    first_frame = output / "reset_first_frame.png"
    for tick in range(180):
        for obj in objects.values():
            obj.write_data_to_sim()
        sim.step()
        if tick == 0:
            camera.update(DT)
            rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            if not cv2.imwrite(str(first_frame), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"could not save first reset frame: {first_frame}")
        for name, obj in objects.items():
            obj.update(DT)
            sensors[name].update(DT)
            forces = sensors[name].data.force_matrix_w
            if forces is not None:
                saw_contact_matrix[name] = True
                max_filtered_contact[name] = max(
                    max_filtered_contact[name],
                    float(torch.linalg.norm(forces[0, 0], dim=-1).max().item()))
    rows = []
    for source in scene["objects"]:
        name = source["instance_id"]
        obj = objects[name]
        pos = obj.data.root_pos_w[0].cpu().numpy()
        displacement_xy = float(np.linalg.norm(pos[:2] - initial_positions[name][:2]))
        z_change = float(pos[2] - initial_positions[name][2])
        bottom_z = float(pos[2] + source["local_bounds_m"][0][2])
        speed = float(torch.linalg.norm(obj.data.root_lin_vel_w[0]).item())
        rows.append({"instance_id": name, "asset_id": source["asset_id"],
                     "final_position_m": pos.tolist(),
                     "max_non_table_contact_force_n": max_filtered_contact[name],
                     "contact_matrix_available": saw_contact_matrix[name],
                     "xy_drift_m": displacement_xy,
                     "z_change_m": z_change,
                     "final_bottom_z_m": bottom_z,
                     "final_speed_m_s": speed})
    reasons = []
    for row in rows:
        if not row["contact_matrix_available"]:
            reasons.append(f"{row['instance_id']} contact filter produced no telemetry")
        if row["max_non_table_contact_force_n"] > .05:
            reasons.append(f"{row['instance_id']} contacted bin or another object")
        if row["xy_drift_m"] > .01:
            reasons.append(f"{row['instance_id']} drifted in XY")
        if row["z_change_m"] > .002:
            reasons.append(f"{row['instance_id']} rose after reset, suggesting initial penetration")
        if row["final_bottom_z_m"] < scene["table_z_m"] - .005:
            reasons.append(f"{row['instance_id']} penetrated below table top")
        if row["final_speed_m_s"] > .05:
            reasons.append(f"{row['instance_id']} did not settle")
    result = {"status": "pass" if not reasons else "fail", "static": static,
              "physics_applied": physics_applied,
              "source_bounds_audit": initial_bounds_audit,
              "usd_bounds_audit": bounds_audit,
              "bounds_corrections": bounds_corrections,
              "simulation_duration_s": 180*DT, "first_frame": str(first_frame),
              "objects": rows, "reasons": reasons,
              "scope": "actual USDs on isolated Isaac tabletop; station/robot contacts not included"}
    if reasons:
        save_failed_reset(output, scene, result)
    else:
        (output / "reset_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if args.batch_exit: os._exit(0 if not reasons else 2)
    app.close()
    if reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
