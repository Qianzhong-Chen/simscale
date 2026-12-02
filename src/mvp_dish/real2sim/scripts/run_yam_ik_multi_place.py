"""Sequential contact-only YAM IK placement of 1–5 video-derived objects.

All objects remain dynamic throughout. Static geometry preflight and a settled
Isaac preflight both reject overlapping or disturbed initial arrangements.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from ik_policy_validation import (bin_clearance, gripper_separated,
                                  inside_bin, projected_bounds_containment,
                                  release_geometry, rim_bracket, success_checks)
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--recipe", type=Path, required=True)
parser.add_argument("--variants-manifest", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, default=None)
parser.add_argument("--asset-registry", type=Path, default=None)
parser.add_argument("--bin-registry", type=Path, default=None)
parser.add_argument("--disable-background", action="store_true")
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.sim.utils import bind_physics_material  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg  # noqa: E402
from yamlab.robot.yam import ROBOT  # noqa: E402
from yamlab.utils.jparse_ik import jparse_pseudo_inverse  # noqa: E402
from bin_appearance import apply_bin_appearance  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim")
OUTPUT = OUTPUT_ROOT / "reset_2026_10_13/ik_demos"
ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
CRANKSHAFT = ASSET_ROOT / "robots/crankshaft/yam_xdof_crankshaft_preview.usd"
BACKGROUND_REGISTRY = ASSET_ROOT / "backgrounds/video_derived/registry.json"
TABLE_Z = .7517
OPEN, CLOSED = -.0475, 0.0
DT = 1 / 120


def pad_centers(arm, device):
    points = []
    for spec in ROBOT.fingers.values():
        pose = arm.data.body_pose_w[0, arm.body_names.index(spec["link"])]
        kp = torch.tensor(spec["keypoints"], device=device, dtype=torch.float32)
        world = pose[:3] + quat_apply(pose[3:].expand(3, 4), kp)
        points.append(.5 * world[0] + .25 * world[1] + .25 * world[2])
    return torch.stack(points)


def ik_step(arm, target, finger, device):
    eef_idx = arm.body_names.index("link_6")
    jac_idx = eef_idx - 1 if arm.is_fixed_base else eef_idx
    eef = arm.data.body_pose_w[0, eef_idx]
    pads = pad_centers(arm, device)
    center = pads.mean(0)
    jac = arm.root_physx_view.get_jacobians()[0, jac_idx, :, :6]
    offset = center - eef[:3]
    jac_pad = jac[:3] + torch.linalg.cross(jac[3:].T, offset.expand(6, 3)).T
    target_w = torch.tensor(target, device=device, dtype=torch.float32)
    delta = jparse_pseudo_inverse(jac_pad) @ (target_w - center).double()
    current = arm.data.joint_pos[0:1, :6]
    limits = arm.data.joint_pos_limits[0, :6]
    q_arm = torch.clamp(current + torch.clamp(delta.to(current.dtype).unsqueeze(0), -.025, .025),
                        min=limits[:, 0], max=limits[:, 1])
    q = arm.data.joint_pos.clone()
    q[:, :6] = q_arm
    for name in ("left_finger", "right_finger"):
        q[:, arm.joint_names.index(name)] = finger
    arm.set_joint_position_target(q)
    return float(torch.linalg.norm(target_w - center).item())


def preflight(recipe, variants, registry):
    items = recipe["objects"]
    if not 1 <= len(items) <= 5:
        raise ValueError("IK demo requires 1 to 5 objects")
    if len({item["asset"] for item in items}) != len(items):
        raise ValueError("duplicate asset identity in demo")
    arms = {item.get("arm", recipe.get("arm", "left")) for item in items}
    if not arms <= {"left", "right"}:
        raise ValueError(f"invalid arm assignment: {arms}")
    if recipe.get("require_both_arms", False) and arms != {"left", "right"}:
        raise ValueError("bimanual episode must assign objects to both arms")
    rows = []
    for item in items:
        entry = registry[item["asset"]]
        variant = variants[(item["asset"], item.get("variant_index", 0))]
        radius = max(abs(v) for corner in entry["bounds_m"] for v in corner[:2]) * variant["diameter_scale"]
        height = (entry["bounds_m"][1][2] - entry["bounds_m"][0][2]) * variant["height_scale"]
        functional_axis = entry.get("functional_up_axis_local", [0.0, 0.0, 1.0])
        if len(functional_axis) != 3 or np.linalg.norm(functional_axis) < 1e-8:
            raise ValueError(f"invalid functional axis for {item['asset']}: {functional_axis}")
        initial = np.array(item["object_xy_m"], float)
        target = np.array(item["target_xy_m"], float)
        init_gap = bin_clearance(initial, radius, recipe["bin_xy_m"], recipe["bin_dimensions_m"])
        if init_gap < .03:
            raise ValueError(f"{item['asset']} starts too near/inside bin: {init_gap:.3f} m")
        half = np.array(recipe["bin_dimensions_m"][:2]) / 2
        target_margin = float(np.min(half - abs(target - recipe["bin_xy_m"]) - radius))
        minimum_margin = float(recipe.get("min_target_wall_margin_m", .015))
        if minimum_margin < 0 or target_margin < minimum_margin:
            raise ValueError(f"{item['asset']} target wall margin {target_margin:.3f} m < {minimum_margin:.3f} m")
        rows.append({"asset": item["asset"], "radius_m": radius, "height_m": height,
                     "functional_up_axis_local": functional_axis,
                     "local_bounds_m": [[corner[0] * variant["diameter_scale"],
                                         corner[1] * variant["diameter_scale"],
                                         corner[2] * variant["height_scale"]]
                                        for corner in entry["bounds_m"]],
                     "initial_bin_clearance_m": init_gap, "target_wall_margin_m": target_margin,
                     "variant": variant, "spec": item})
    pair_gaps = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            first, second = rows[i], rows[j]
            for key, minimum in (("object_xy_m", .02),):
                gap = float(np.linalg.norm(np.array(first["spec"][key]) - second["spec"][key])
                            - first["radius_m"] - second["radius_m"])
                pair_gaps.append({"objects": [first["asset"], second["asset"]],
                                  "stage": key, "footprint_gap_m": gap})
                if gap < minimum:
                    raise ValueError(f"{key} overlap or inadequate clearance: {pair_gaps[-1]}")
    return rows, pair_gaps


def main():
    recipe = json.loads(args.recipe.read_text())
    asset_registry_path = args.asset_registry or ASSET_ROOT / "objects/real2sim/registry.json"
    bin_registry_path = args.bin_registry or ASSET_ROOT / "objects/real2sim/legacy_bins_registry.json"
    registry = {x["name"]: x for x in json.loads(asset_registry_path.read_text())["assets"]}
    manifest = json.loads(args.variants_manifest.read_text())
    variants = {(v["asset"], v["variant_index"]): v for v in manifest["variants"]}
    items, pair_gaps = preflight(recipe, variants, registry)
    bin_record = next(x for x in json.loads(bin_registry_path.read_text())["assets"]
                      if x["id"] == recipe["bin_asset"])
    background_episode = recipe.get("background_episode", recipe.get("source_episode",
                                     bin_record["episode_id"]))
    if (background_episode not in bin_record.get("episode_ids", [bin_record["episode_id"]])
            and "background_episode" not in recipe):
        raise ValueError("recipe source episode does not match its source bin")
    if not np.allclose(recipe["bin_dimensions_m"], bin_record["outer_dimensions_m"], atol=.001):
        raise ValueError("recipe bin dimensions do not match USD")
    output = args.output_dir or OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
    cfg = YamBimanualSceneCfg(num_envs=1, env_spacing=2.0)
    for name in ("left_arm", "right_arm"):
        getattr(cfg, name).spawn.usd_path = str(CRANKSHAFT)
    cfg.top_camera.width, cfg.top_camera.height = 480, 360
    for wrist_name in ("left_wrist_camera", "right_wrist_camera"):
        getattr(cfg, wrist_name).width = 320
        getattr(cfg, wrist_name).height = 240
    scene = InteractiveScene(cfg)
    background = None
    if not args.disable_background:
        if not BACKGROUND_REGISTRY.is_file():
            raise FileNotFoundError(f"missing episode backgrounds: {BACKGROUND_REGISTRY}")
        backgrounds = {entry["episode_id"]: entry for entry in
                       json.loads(BACKGROUND_REGISTRY.read_text())["backgrounds"]}
        background = backgrounds.get(background_episode)
        if background is None:
            raise ValueError(f"no video-derived background for {background_episode}")
        visual = sim_utils.UsdFileCfg(usd_path=str(ASSET_ROOT / background["usd"]))
        visual.func("/World/VideoDerivedBackground", visual)
    pad_friction = recipe.get("gripper_pad_friction")
    if pad_friction is not None:
        if not .1 <= float(pad_friction) <= 3.0:
            raise ValueError("gripper pad friction must be in [0.1, 3.0]")
        used_arms = {item["spec"].get("arm", recipe.get("arm", "left")) for item in items}
        for side in used_arms:
            arm_prim = "LeftArm" if side == "left" else "RightArm"
            for finger_name in ("left_finger", "right_finger"):
                link_path = f"/World/envs/env_0/{arm_prim}/arm/{finger_name}"
                material_path = link_path + "/physicsMaterial"
                material = sim_utils.RigidBodyMaterialCfg(
                    static_friction=float(pad_friction), dynamic_friction=float(pad_friction),
                    restitution=0.0, friction_combine_mode="average",
                    restitution_combine_mode="average")
                material.func(material_path, material)
                bind_physics_material(link_path, material_path)
    bin_usd = Path(bin_record["usd"])
    if not bin_usd.is_absolute():
        bin_usd = ROOT / bin_usd
    bin_cfg = sim_utils.UsdFileCfg(usd_path=str(bin_usd))
    bin_cfg.func("/World/PolicyBin", bin_cfg,
                 translation=(*recipe["bin_xy_m"], TABLE_Z))
    if args.bin_registry is None:
        apply_bin_appearance(recipe["bin_asset"], "/World/PolicyBin")
    objects = {}
    for item in items:
        x, y = item["spec"]["object_xy_m"]
        name = item["asset"]
        objects[name] = RigidObject(RigidObjectCfg(
            prim_path=f"/World/PolicyObject_{name}",
            spawn=sim_utils.UsdFileCfg(usd_path=item["variant"]["variant_usd"]),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, TABLE_Z + .002)),
        ))
    camera = Camera(CameraCfg(
        prim_path="/World/PolicyObliqueCamera", update_period=0.0,
        height=360, width=480, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
    ))
    sim.reset()
    scene.reset()
    camera.set_world_poses_from_view(
        torch.tensor([[.58, -.50, 1.40]], device=sim.device),
        torch.tensor([[.67, .14, .78]], device=sim.device))
    for arm_name in ("left_arm", "right_arm"):
        robot = scene[arm_name]
        q = robot.data.default_joint_pos.clone()
        for finger in ("left_finger", "right_finger"):
            q[:, robot.joint_names.index(finger)] = OPEN
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)

    def step():
        scene.write_data_to_sim()
        for obj in objects.values():
            obj.write_data_to_sim()
        sim.step()
        scene.update(DT)
        for obj in objects.values():
            obj.update(DT)

    for _ in range(60):
        step()
    settled = {name: obj.data.root_pos_w[0].cpu().numpy().copy()
               for name, obj in objects.items()}
    initial_quaternions = {name: obj.data.root_quat_w[0].cpu().tolist()
                           for name, obj in objects.items()}
    settled_gaps = []
    for i, first in enumerate(items):
        name = first["asset"]
        displacement = float(np.linalg.norm(settled[name][:2] - first["spec"]["object_xy_m"]))
        if displacement > .012 or abs(settled[name][2] - TABLE_Z) > .015:
            raise RuntimeError(f"invalid settled initial pose for {name}: drift={displacement:.3f}, z={settled[name][2]:.3f}")
        if bin_clearance(settled[name][:2], first["radius_m"],
                         recipe["bin_xy_m"], recipe["bin_dimensions_m"]) < .025:
            raise RuntimeError(f"settled {name} overlaps bin")
        for second in items[i + 1:]:
            gap = float(np.linalg.norm(settled[name][:2] - settled[second["asset"]][:2])
                        - first["radius_m"] - second["radius_m"])
            settled_gaps.append({"objects": [name, second["asset"]], "footprint_gap_m": gap})
            if gap < .015:
                raise RuntimeError(f"settled initial object overlap: {settled_gaps[-1]}")
    print("initial preflight passed", json.dumps(settled_gaps), flush=True)

    active_arm = recipe.get("arm", "left")
    stem = recipe["name"] + f"_seed_{manifest['seed']}"
    raw = output / (stem + ".raw.mp4")
    pending = output / (stem + ".pending.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1600, 510))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {raw}")
    total_step = 0

    def frame(label):
        camera.update(DT)
        camera_rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
        top_rgb = scene["top_camera"].data.output["rgb"][0].cpu().numpy()[:, :, :3]
        left_rgb = scene["left_wrist_camera"].data.output["rgb"][0].cpu().numpy()[:, :, :3]
        right_rgb = scene["right_wrist_camera"].data.output["rgb"][0].cpu().numpy()[:, :, :3]
        canvas = np.full((510, 1600, 3), 24, np.uint8)
        canvas[30:, :640] = cv2.resize(cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR), (640, 480))
        canvas[30:, 640:1280] = cv2.resize(cv2.cvtColor(camera_rgb, cv2.COLOR_RGB2BGR), (640, 480))
        canvas[30:270, 1280:] = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
        canvas[270:, 1280:] = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, f"YAM IK {active_arm} arm | {label} | t={total_step / 120:.1f}s",
                    (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
        writer.write(canvas)

    for _ in range(30):
        step()
        total_step += 1
        if total_step % 3 == 0:
            frame("verified initial layout: no overlap")

    outcomes = []
    final_dwell_samples = {name: [] for name in objects}
    for number, item in enumerate(items, 1):
        name, spec = item["asset"], item["spec"]
        active_arm = spec.get("arm", recipe.get("arm", "left"))
        arm = scene[f"{active_arm}_arm"]
        obj = objects[name]
        initial = obj.data.root_pos_w[0].cpu().numpy().copy()
        untouched_drift = float(np.linalg.norm(initial[:2] - settled[name][:2]))
        if untouched_drift > .02:
            raise RuntimeError(f"{name} was disturbed before grasp: drift {untouched_drift:.3f} m")
        offset = np.array(spec["grasp_offset_xy_m"], float)
        grasp_z = (TABLE_Z + item["height_m"] * spec["grasp_height_fraction"]
                   + float(spec.get("grasp_pad_z_offset_m", 0.0)))
        pick = [float(initial[0] + offset[0]), float(initial[1] + offset[1]), grasp_z]
        target_xy = np.array(spec["target_xy_m"], float)
        above = [float(target_xy[0] + offset[0]), float(target_xy[1] + offset[1]),
                 TABLE_Z + recipe["bin_dimensions_m"][2] + .16]
        lift_extra = float(spec.get("lift_height_extra_m", .18))
        if not .15 <= lift_extra <= .32:
            raise ValueError(f"invalid lift clearance for {name}: {lift_extra}")
        phases = [("approach", 120, [*pick[:2], grasp_z + .13], OPEN),
                  ("descend", 130, pick, OPEN),
                  ("close", 100, pick, CLOSED),
                  ("lift", 150, [*pick[:2], grasp_z + lift_extra], CLOSED),
                  ("hold", int(spec.get("hold_steps", 80)), [*pick[:2], grasp_z + lift_extra], CLOSED),
                  ("carry", int(spec.get("carry_steps", 300)), above, CLOSED),
                  ("align", 100, None, CLOSED),
                  ("lower", 120, None, CLOSED),
                  ("release", 90, None, OPEN),
                  ("retreat", 90, [*recipe["bin_xy_m"], TABLE_Z + recipe["bin_dimensions_m"][2] + .27], OPEN),
                  ("settle", 300 if number == len(items) else 120, None, OPEN)]
        checkpoints = {}
        held_q = None
        aligned_xy = None
        lowered_target = None
        lost = False
        for phase, duration, target, finger in phases:
            smooth_phase = ((phase == "lift" and spec.get("smooth_lift", False)) or
                            (phase == "carry" and spec.get("smooth_carry", False)) or
                            phase == "lower")
            motion_start = (pad_centers(arm, sim.device).mean(0).cpu().numpy().copy()
                            if smooth_phase else None)
            if phase == "lower":
                xyz = obj.data.root_pos_w[0].cpu().numpy()
                pad = pad_centers(arm, sim.device).mean(0).cpu().numpy()
                support_z = TABLE_Z + .006
                for prior in items[:number - 1]:
                    other = objects[prior["asset"]].data.root_pos_w[0].cpu().numpy()
                    if (np.linalg.norm(other[:2] - xyz[:2]) <
                            .80 * (item["radius_m"] + prior["radius_m"])):
                        support_z = max(support_z, float(other[2] + prior["height_m"]))
                # Lower the dynamic object to a short, physical drop above its
                # likely support. The arm moves by IK; no object pose is written.
                lowered_z = float(np.clip(support_z + .025 + pad[2] - xyz[2],
                                          TABLE_Z + .055, above[2] - .01))
                lowered_target = [float(pad[0]), float(pad[1]), lowered_z]
                if lost:
                    lowered_target = pad.tolist()
            release_start_fingers = None
            if phase == "release":
                release_start_fingers = {joint: float(arm.data.joint_pos[0, arm.joint_names.index(joint)])
                                         for joint in ("left_finger", "right_finger")}
            for local_step in range(duration):
                if phase == "settle":
                    error = None
                elif phase == "close":
                    if held_q is None:
                        held_q = arm.data.joint_pos[0, :6].clone()
                    q = arm.data.joint_pos.clone()
                    q[:, :6] = held_q
                    gradual = OPEN + (CLOSED - OPEN) * (local_step + 1) / duration
                    for joint in ("left_finger", "right_finger"):
                        q[:, arm.joint_names.index(joint)] = gradual
                    arm.set_joint_position_target(q)
                    error = float(np.linalg.norm(np.array(target) - pad_centers(arm, sim.device).mean(0).cpu().numpy()))
                elif phase == "release":
                    q = arm.data.joint_pos.clone()
                    for joint in ("left_finger", "right_finger"):
                        start = release_start_fingers[joint]
                        q[:, arm.joint_names.index(joint)] = start + (OPEN - start) * (local_step + 1) / duration
                    arm.set_joint_position_target(q)
                    error = float(np.linalg.norm(np.array(lowered_target) - pad_centers(arm, sim.device).mean(0).cpu().numpy()))
                else:
                    command = target
                    if motion_start is not None and target is not None:
                        fraction = (local_step + 1) / duration
                        smooth = fraction * fraction * (3 - 2 * fraction)
                        command = (motion_start + smooth * (np.array(target) - motion_start)).tolist()
                    if phase == "align":
                        pads_xy = pad_centers(arm, sim.device).mean(0).cpu().numpy()
                        xyz = obj.data.root_pos_w[0].cpu().numpy()
                        if xyz[2] < TABLE_Z + recipe["bin_dimensions_m"][2] + .005:
                            lost = True
                            command = pads_xy.tolist()
                        else:
                            correction = np.clip(target_xy - xyz[:2], -.12, .12)
                            command = [float(pads_xy[0] + correction[0]),
                                       float(pads_xy[1] + correction[1]), above[2]]
                    elif phase == "lower":
                        command = lowered_target
                        if motion_start is not None:
                            fraction = (local_step + 1) / duration
                            smooth = fraction * fraction * (3 - 2 * fraction)
                            command = (motion_start + smooth * (np.array(lowered_target) - motion_start)).tolist()
                    error = ik_step(arm, command, finger, sim.device)
                step()
                total_step += 1
                if (phase == "settle" and number == len(items) and local_step >= 59 and
                        (local_step in (59, duration - 1) or local_step % 12 == 0)):
                    for tracked_name, tracked_obj in objects.items():
                        final_dwell_samples[tracked_name].append({
                            "elapsed_s": local_step * DT,
                            "position_m": tracked_obj.data.root_pos_w[0].cpu().tolist(),
                            "speed_m_s": float(torch.linalg.norm(tracked_obj.data.root_lin_vel_w[0]).item()),
                            "quaternion_wxyz": tracked_obj.data.root_quat_w[0].cpu().tolist(),
                            "angular_speed_rad_s": float(torch.linalg.norm(tracked_obj.data.root_ang_vel_w[0]).item()),
                        })
                if total_step % 12 == 0:
                    frame(f"{number}/{len(items)} {name} | {phase}")
            xyz = obj.data.root_pos_w[0].cpu().numpy().copy()
            pads = pad_centers(arm, sim.device).cpu().numpy()
            checkpoints[phase] = {"object_xyz_m": xyz.tolist(),
                                  "pad_centers_m": pads.tolist(),
                                  "pad_target_error_m": error,
                                  "finger_joint_pos_m": [float(arm.data.joint_pos[0, arm.joint_names.index(j)])
                                                         for j in ("left_finger", "right_finger")]}
            if phase == "align":
                aligned_xy = pads.mean(axis=0)[:2].tolist()
            print(number, name, phase, np.round(xyz, 3).tolist(), flush=True)
        close = checkpoints["close"]
        release = release_geometry(checkpoints["align"]["object_xyz_m"],
                                   checkpoints["align"]["pad_centers_m"], item["radius_m"],
                                   recipe["bin_xy_m"], recipe["bin_dimensions_m"], TABLE_Z)
        separated = gripper_separated(checkpoints["settle"]["object_xyz_m"],
                                      checkpoints["settle"]["pad_centers_m"], item["radius_m"])
        held = (not lost and checkpoints["align"]["object_xyz_m"][2] >
                TABLE_Z + recipe["bin_dimensions_m"][2] + .005)
        lift_rim_clearance = (checkpoints["lift"]["object_xyz_m"][2]
                              - TABLE_Z - recipe["bin_dimensions_m"][2])
        bracket = (rim_bracket(close["object_xyz_m"], close["pad_centers_m"], item["radius_m"])
                   if spec.get("grasp_style", "inner_outer_rim") == "inner_outer_rim" else None)
        speed = float(torch.linalg.norm(obj.data.root_lin_vel_w[0]).item())
        checks = success_checks(initial, checkpoints["descend"]["object_xyz_m"],
                                close["object_xyz_m"], checkpoints["lift"]["object_xyz_m"],
                                checkpoints["settle"]["object_xyz_m"],
                                checkpoints["lift"]["finger_joint_pos_m"],
                                speed, item["radius_m"], recipe["bin_xy_m"],
                                recipe["bin_dimensions_m"], TABLE_Z,
                                bracket, held, release["release_geometry_ready"], separated)
        if spec.get("require_rim_clearance_before_carry", False):
            checks["success"] = checks["success"] and lift_rim_clearance > .01
        outcomes.append({"asset": name, "arm": active_arm,
                         "class_id": registry[name]["class_id"],
                         "functional_up_axis_local": item["functional_up_axis_local"],
                         "variant": item["variant"], "pre_grasp_drift_m": untouched_drift,
                         "lift_rim_clearance_m": lift_rim_clearance,
                         **release, **checks, "checkpoints": checkpoints})
        if number < len(items):
            # Return the active arm to its calibrated start pose before another
            # object is approached. Only articulation targets are commanded.
            home = arm.data.default_joint_pos.clone()
            for joint in ("left_finger", "right_finger"):
                home[:, arm.joint_names.index(joint)] = OPEN
            arm.set_joint_position_target(home)
            for _ in range(150):
                step()
                total_step += 1
                if total_step % 12 == 0:
                    frame(f"{number}/{len(items)} {name} | return home")
    writer.release()
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(pending)], check=True)
    raw.unlink()
    video = output / (stem + ".mp4")
    pending.replace(video)
    final_poses = {name: obj.data.root_pos_w[0].cpu().tolist() for name, obj in objects.items()}
    final_quaternions = {name: obj.data.root_quat_w[0].cpu().tolist()
                         for name, obj in objects.items()}
    final_checks = {}
    for item in items:
        name = item["asset"]
        xyz = final_poses[name]
        speed = float(torch.linalg.norm(objects[name].data.root_lin_vel_w[0]).item())
        dwell = final_dwell_samples[name]
        dwell_motion = (max(float(np.linalg.norm(np.array(sample["position_m"]) -
                                               np.array(dwell[0]["position_m"]))) for sample in dwell)
                        if dwell else None)
        dwell_max_speed = max((sample["speed_m_s"] for sample in dwell), default=None)
        dwell_max_angular_speed = max((sample["angular_speed_rad_s"] for sample in dwell), default=None)
        dwell_rotation = (max(2 * np.arccos(np.clip(abs(np.dot(
            np.array(sample["quaternion_wxyz"]), np.array(dwell[0]["quaternion_wxyz"]))), 0, 1))
                              for sample in dwell) if dwell else None)
        dwell_observed_s = (dwell[-1]["elapsed_s"] - dwell[0]["elapsed_s"]) if len(dwell) >= 2 else 0.0
        final_checks[name] = {
            "inside_bin": inside_bin(xyz, item["radius_m"], recipe["bin_xy_m"],
                                     recipe["bin_dimensions_m"], TABLE_Z),
            "projected_bounds_containment": projected_bounds_containment(
                xyz, final_quaternions[name], item["local_bounds_m"],
                recipe["bin_xy_m"], recipe["bin_dimensions_m"]),
            "speed_m_s": speed, "settled": speed < .1,
            "dwell_2s_max_displacement_m": dwell_motion,
            "dwell_2s_max_speed_m_s": dwell_max_speed,
            "dwell_2s_max_angular_speed_rad_s": dwell_max_angular_speed,
            "dwell_2s_max_rotation_rad": dwell_rotation,
            "dwell_2s_observed_s": dwell_observed_s,
            "dwell_2s_stable": (dwell_motion < .02 and dwell_max_speed < .1 and
                                dwell_rotation < .15 and dwell_max_angular_speed < .5)
            if dwell_observed_s >= 2.0 - 1e-9 else None,
        }
    strict_success = all(x["success"] for x in outcomes) and all(
        x["inside_bin"] and x["settled"] for x in final_checks.values())
    physical_sequence_completed = all(
        x["lifted_by_contact"] and x["held_through_alignment"] and
        x["release_geometry_ready"] and x["gripper_clear_after_release"]
        for x in outcomes) and all(
            x["inside_bin"] and x["settled"] for x in final_checks.values())
    review_flags = [{"asset": x["asset"], "check": key,
                     "severity": "warning" if key == "preclose_object_stable" else "failure"}
                    for x in outcomes
                    for key in ("preclose_object_stable", "finger_closure_blocked_during_lift",
                                "rim_bracket_at_close", "lifted_by_contact",
                                "held_through_alignment", "release_geometry_ready",
                                "gripper_clear_after_release", "settled_inside_bin")
                    if x.get(key) is False]
    status = ("contact_only_multi_object_success" if strict_success else
              "provisional_physical_sequence" if physical_sequence_completed else
              "failed_attempt")
    report = {"status": status, "video": str(video), "recipe": str(args.recipe),
              "requested_assets": [item["asset"] for item in items],
              "variants_manifest": str(args.variants_manifest),
              "background_episode": background_episode if background else None,
              "background_usd": str(ASSET_ROOT / background["usd"]) if background else None,
              "tabletop_metadata": background["tabletop_metadata"] if background else None,
              "walls_metadata": background["walls_metadata"] if background else None,
              "initial_layout_validated": True,
              "physical_sequence_completed": physical_sequence_completed,
              "strict_validation_passed": strict_success,
              "review_flags": review_flags,
              "initial_analytic_pair_gaps": pair_gaps,
              "initial_settled_pair_gaps": settled_gaps,
              "initial_settled_poses_m": {k: v.tolist() for k, v in settled.items()},
              "initial_object_quaternions_wxyz": initial_quaternions,
              "objects": outcomes, "final_object_poses_m": final_poses,
              "final_object_quaternions_wxyz": final_quaternions,
              "final_checks": final_checks,
              "limitations": "geometric pad checks are proxies; no measured real masses or contact coefficients"}
    destination = output / (stem + ".json")
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "video": str(video),
                      "report": str(destination),
                      "per_object_success": {x["asset"]: x["success"] for x in outcomes}}), flush=True)
    if args.batch_exit:
        os._exit(0)
    app.close()


if __name__ == "__main__":
    main()
