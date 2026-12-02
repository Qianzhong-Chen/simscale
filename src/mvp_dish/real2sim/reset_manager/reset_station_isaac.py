"""Validate a reset inside the actual YAM workstation with both arms at home."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import carb  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.sim.utils import get_current_stage  # noqa: E402
from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg  # noqa: E402
from yamlab.robot.yam import YAM_STATION_ONLY_DIR  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reset_manager.geometry import rotated_bounds_xy  # noqa: E402
from reset_manager.core import ASSET_ROOT, verify_reset_scene  # noqa: E402
from reset_manager.physics import apply_scene_physics  # noqa: E402

CRANKSHAFT = ASSET_ROOT / "robots/crankshaft/yam_xdof_crankshaft_preview.usd"
DT = 1 / 120


def workstation_collision_boxes() -> dict[str, list[list[float]]]:
    """Read actual collision and visible-table cubes, not their stale extents."""
    stage = Usd.Stage.Open(str(Path(YAM_STATION_ONLY_DIR) / "workstation.usd"))
    cache = UsdGeom.XformCache()
    boxes = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if ("/collisions/" not in path and not path.endswith("/visuals/table_visual")) or not prim.IsA(UsdGeom.Cube):
            continue
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        matrix = cache.GetLocalToWorldTransform(prim)
        corners = [matrix.Transform(Gf.Vec3d(x*half, y*half, z*half))
                   for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        name = "visible_tabletop" if path.endswith("/visuals/table_visual") else prim.GetName()
        boxes[name] = [[min(v[axis] for v in corners) for axis in range(3)],
                       [max(v[axis] for v in corners) for axis in range(3)]]
    if "table_surface" not in boxes or "visible_tabletop" not in boxes:
        raise RuntimeError("YAM workstation collision/visual tabletop was not found")
    return boxes


def asset_box(entry: dict) -> list[list[float]]:
    yaw = entry["yaw_rad"]
    xy = rotated_bounds_xy(entry["position_m"],
                           [math.cos(yaw/2), 0, 0, math.sin(yaw/2)],
                           entry["local_bounds_m"])
    pos = entry["position_m"]
    bounds = entry["local_bounds_m"]
    return [[*xy[0], pos[2] + bounds[0][2]],
            [*xy[1], pos[2] + bounds[1][2]]]


def station_preflight(scene: dict, boxes: dict) -> list[str]:
    reasons = []
    if verify_reset_scene(scene)["status"] != "pass":
        reasons.append("reset scene fails its own workspace/separation check")
    for entry in [scene["bin"], *scene["objects"]]:
        bounds = asset_box(entry)
        for table_name in ("table_surface", "visible_tabletop"):
            table = boxes[table_name]
            if any(bounds[0][axis] < table[0][axis] + .005 or
                   bounds[1][axis] > table[1][axis] - .005 for axis in (0, 1)):
                reasons.append(f"{entry['instance_id']} footprint extends beyond YAM {table_name}")
        for name, obstacle in boxes.items():
            if name in {"table_surface", "visible_tabletop"}:
                continue
            if all(bounds[0][axis] < obstacle[1][axis] - .001 and
                   obstacle[0][axis] + .001 < bounds[1][axis] for axis in range(3)):
                reasons.append(f"{entry['instance_id']} overlaps workstation {name} bounds")
    return reasons


def robot_overlap_hits(entry: dict) -> list[str]:
    """Conservatively flag any YAM collider inside the asset's 3-D bounds."""
    bounds = asset_box(entry)
    center = [(bounds[0][i] + bounds[1][i]) / 2 for i in range(3)]
    half = [(bounds[1][i] - bounds[0][i]) / 2 for i in range(3)]
    hits = set()

    def on_hit(hit):
        path = str(hit.rigid_body)
        if "/LeftArm/" in path or "/RightArm/" in path:
            hits.add(path)
        return True

    get_physx_scene_query_interface().overlap_box(
        carb.Float3(*half), carb.Float3(*center), carb.Float4(0, 0, 0, 1),
        on_hit, False)
    return sorted(hits)


def main() -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene_spec = json.loads(args.scene.read_text())
    boxes = workstation_collision_boxes()
    reasons = station_preflight(scene_spec, boxes)
    if reasons:
        result = {"status": "fail", "phase": "station_geometry_preflight",
                  "reasons": reasons, "workstation_collision_boxes_m": boxes,
                  "scene": str(args.scene.resolve())}
        (output / "station_validation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if args.batch_exit:
            os._exit(2)
        app.close()
        raise SystemExit(2)

    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4,
                                                     device=args.device))
    cfg = YamBimanualSceneCfg(num_envs=1, env_spacing=2.0)
    for side in ("left_arm", "right_arm"):
        getattr(cfg, side).spawn.usd_path = str(CRANKSHAFT)
    cfg.top_camera.width, cfg.top_camera.height = 480, 360
    for side in ("left_wrist_camera", "right_wrist_camera"):
        getattr(cfg, side).width = 160
        getattr(cfg, side).height = 120
    yam_scene = InteractiveScene(cfg)
    if scene_spec.get("background"):
        visual = sim_utils.UsdFileCfg(usd_path=scene_spec["background"]["usd"])
        visual.func("/World/VideoDerivedBackground", visual)
    bin_entry = scene_spec["bin"]
    bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_entry["usd"])
    bin_cfg.func("/World/ResetBin", bin_cfg, translation=bin_entry["position_m"])
    objects = {}
    for entry in scene_spec["objects"]:
        yaw = entry["yaw_rad"]
        objects[entry["instance_id"]] = RigidObject(RigidObjectCfg(
            prim_path=f"/World/ResetObject_{entry['instance_id']}",
            spawn=sim_utils.UsdFileCfg(usd_path=entry["usd"]),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(entry["position_m"]),
                rot=(math.cos(yaw/2), 0, 0, math.sin(yaw/2))),
        ))
    physics_applied = apply_scene_physics(get_current_stage(), scene_spec, {
        entry["instance_id"]: f"/World/ResetObject_{entry['instance_id']}"
        for entry in scene_spec["objects"]})
    sim.reset()
    yam_scene.reset()
    for side in ("left_arm", "right_arm"):
        robot = yam_scene[side]
        q = robot.data.default_joint_pos.clone()
        for finger in ("left_finger", "right_finger"):
            q[:, robot.joint_names.index(finger)] = -.0475
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)

    first_frame = output / "station_first_frame.png"
    overlap = {}
    for tick in range(180):
        yam_scene.write_data_to_sim()
        for obj in objects.values():
            obj.write_data_to_sim()
        sim.step()
        yam_scene.update(DT)
        for obj in objects.values():
            obj.update(DT)
        if tick == 0:
            for entry in [bin_entry, *scene_spec["objects"]]:
                overlap[entry["instance_id"]] = robot_overlap_hits(entry)
            rgb = yam_scene["top_camera"].data.output["rgb"][0].cpu().numpy()[:, :, :3]
            if not cv2.imwrite(str(first_frame), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError("failed to save YAM station first frame")
    rows = []
    for entry in scene_spec["objects"]:
        name = entry["instance_id"]
        obj = objects[name]
        pos = obj.data.root_pos_w[0].cpu().numpy()
        initial = np.array(entry["position_m"])
        bottom = float(pos[2] + entry["local_bounds_m"][0][2])
        row = {"instance_id": name, "asset_id": entry["asset_id"],
               "xy_drift_m": float(np.linalg.norm(pos[:2] - initial[:2])),
               "z_change_m": float(pos[2] - initial[2]),
               "final_bottom_z_m": bottom,
               "final_speed_m_s": float(torch.linalg.norm(obj.data.root_lin_vel_w[0]).item())}
        rows.append(row)
        if row["xy_drift_m"] > .01 or row["z_change_m"] > .002:
            reasons.append(f"{name} moved unexpectedly after reset")
        if bottom < boxes["table_surface"][1][2] - .005:
            reasons.append(f"{name} fell below YAM tabletop")
        if row["final_speed_m_s"] > .05:
            reasons.append(f"{name} did not settle")
    for name, hits in overlap.items():
        if hits:
            reasons.append(f"{name} bounds overlap YAM arm collider(s)")
    result = {"status": "pass" if not reasons else "fail",
              "physics_applied": physics_applied,
              "scene": str(args.scene.resolve()), "first_frame": str(first_frame),
              "background_episode_id": (scene_spec.get("background") or {}).get("episode_id"),
              "tabletop_metadata": (scene_spec.get("background") or {}).get("tabletop_metadata"),
              "simulation_duration_s": 180*DT,
              "workstation_collision_boxes_m": boxes,
              "robot_overlap_hits": overlap, "objects": rows, "reasons": reasons,
              "scope": "full YAM workstation and home-pose arms; robot query is conservative 3-D bounds"}
    (output / "station_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if args.batch_exit:
        os._exit(0 if not reasons else 2)
    app.close()
    if reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
