"""Glue default reset-manager scenes, batched OpenPI, and the outcome verifier.

This runner owns policy observations/actions and artifact writing; reset
selection, object physics, and task decisions stay in their packages.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import traceback
import time

HERE = Path(__file__).resolve().parent
VLA_DIR = HERE.parent
SRC = VLA_DIR.parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
CLIENT_SRC = Path.home() / "openpi/packages/openpi-client/src"
if CLIENT_SRC.is_dir():
    sys.path.insert(0, str(CLIENT_SRC))

from mvp_dish import paths as yamlab_paths  # noqa: E402  (YAMLAB_ASSETS etc.; unset = NFS; run() has a local `paths`)
from mvp_dish.real2sim.reset_manager import (  # noqa: E402
    apply_scene_physics, generate_reset_batch, pack_reset_batch, verify_reset_batch,
)
from mvp_dish.real2sim.reset_manager.core import (  # noqa: E402
    DEFAULT_BACKGROUND_REGISTRY, DEFAULT_CATALOG, OBJECT_TYPE_CHOICES,
)
from mvp_dish.real2sim.reset_manager.geometry import (  # noqa: E402
    bin_opening_containment, projected_bin_containment, rotated_bounds_xy, round_bounds_xy, to_bin_frame,
)
from mvp_dish.real2sim.verifier import verify_episode, verify_episode_batch  # noqa: E402
from mvp_dish.real2sim.verifier.vectorized import DEFAULT_CONTRACT  # noqa: E402
from run_openpi_sim import (  # noqa: E402
    DT, OPEN, PINNED_TOP_POS_W, PINNED_TOP_ROT_OPENGL,
    PINNED_WRIST_POS_LINK6, PINNED_WRIST_ROT_OPENGL, PROMPT, SERRATED_USD,
    DATASET, OUTPUT_ROOT, make_browser_video, to_finger,
)


def write_json(path: Path, value: dict) -> None:
    def native(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        if hasattr(item, "item"):
            return item.item()
        raise TypeError(f"cannot serialize {type(item).__name__}")

    path.write_text(json.dumps(value, indent=2, default=native) + "\n")


def episode_time_limits_s(scenes: dict[int, dict], args: argparse.Namespace) -> list[float]:
    """Return each environment's fixed or object-count-scaled time limit."""
    return [(len(scenes[i]["objects"]) * args.time_limit_per_object
             if args.adaptive_time_limit else args.seconds)
            for i in range(args.num_envs)]


def run(args: argparse.Namespace) -> None:
    task_contract = json.loads(DEFAULT_CONTRACT.read_text())
    containment_rule = next(rule for rule in task_contract["required_outcomes"]
                            if rule["id"] == "inside_bin")
    overhang_tolerance_m = float(containment_rule["projected_bounds_overhang_tolerance_m"])
    opening_rule = containment_rule.get("bin_opening_rule", {})
    penetration_tolerance_m = float(opening_rule.get("penetration_tolerance_m", 0.010))
    rim_band_m = float(opening_rule.get("rim_band_m", 0.005))
    from isaaclab.app import AppLauncher

    launcher = argparse.Namespace(headless=True, enable_cameras=True, device=args.device,
                                  experience="", kit_args="", livestream=0,
                                  xr=False, verbose=False, info=False)
    app = AppLauncher(launcher).app
    import cv2
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sensors.contact_sensor import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.sim import schemas
    from isaaclab.sim.utils import bind_physics_material, get_current_stage
    from openpi_client import msgpack_numpy
    from websockets.sync.client import connect
    from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg
    from yamlab.robot.yam import ROBOT
    from yamlab.utils.perception import intrinsics_to_matrix

    n = args.num_envs
    wall_start = time.perf_counter()
    timings = {key: 0.0 for key in ("reset_generation_s", "reset_scene_s", "verifier_s",
                                     "policy_roundtrip_s", "policy_inference_s", "sim_s",
                                     "sim_render_step_s", "sim_physics_only_step_s",
                                     "video_write_s", "video_finalize_s")}
    sim_step_counts = {"rendered": 0, "physics_only": 0}
    def timed(key, fn, *params, **kwargs):
        start = time.perf_counter()
        result = fn(*params, **kwargs)
        timings[key] += time.perf_counter() - start
        return result
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reset_kwargs = {
        "number_of_objects": args.number_of_objects,
        "varying_object_number": args.varying_object_number,
        "object_type": args.object_type,
        "base_seed": args.base_seed,
        "seeds": args.seeds,
        "randomize_background": args.randomize_background,
        "background_episode": args.background_episode,
        "object_mass_scale": args.object_mass_scale,
        "object_static_friction_scale": args.object_static_friction_scale,
        "object_dynamic_friction_scale": args.object_dynamic_friction_scale,
        "catalog_path": args.catalog_path,
        "background_registry_path": args.background_registry_path,
        "max_layout_attempts": args.max_layout_attempts,
    }
    reset_started = time.perf_counter()
    if args.scenes_file is not None:
        # Prepared scenes (e.g. matched to real first frames) replace reset generation.
        loaded = json.loads(args.scenes_file.read_text())["scenes"]
        for scene in loaded:  # USD paths on this host (stored as NFS absolute or asset-root-relative)
            for entry in (scene.get("background"), scene.get("bin"), *scene.get("objects", ())):
                if entry and entry.get("usd"):
                    entry["usd"] = yamlab_paths.resolve_str(entry["usd"])
        if len(loaded) != n:
            raise RuntimeError(f"{args.scenes_file} has {len(loaded)} scenes for {n} environments")
        scenes = {i: scene for i, scene in enumerate(loaded)}
        reset_kwargs = {"scenes_file": str(args.scenes_file)}
    else:
        batch = generate_reset_batch(n, **reset_kwargs)
        if batch.unplaced or batch.errors or len(batch.scenes) != n:
            raise RuntimeError(f"reset generation failed: {batch.unplaced}; {batch.errors}")
        scenes = batch.scenes
    timings["reset_generation_s"] += time.perf_counter() - reset_started
    camera_config = json.loads(args.camera_config.read_text()) if args.camera_config else None
    initial_joints = json.loads(args.initial_joints.read_text()) if args.initial_joints else None
    time_limits_s = episode_time_limits_s(scenes, args)
    step_limits = [max(1, round(seconds * 30)) for seconds in time_limits_s]
    reset_check = timed("verifier_s", verify_reset_batch, scenes)
    if any(result["status"] != "pass" for result in reset_check.results.values()):
        raise RuntimeError(f"reset preflight failed: {reset_check.results}")
    for i in range(n):
        folder = output / f"episode_{i:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "asset.json", scenes[i])
        write_json(folder / "reset_check.json", reset_check.results[i])
    write_json(output / "summary_init.json", {
        "num_envs": n, "time_limit_mode": "per_object" if args.adaptive_time_limit else "fixed",
        "fixed_time_limit_s": args.seconds,
        "time_limit_per_object_s": args.time_limit_per_object,
        "episode_time_limits_s": time_limits_s,
        "render_mode": args.render_mode,
        "video_fps": 30 / args.chunk_steps if args.render_mode == "sparse" else 10,
        "reset_options": {key: str(value) if isinstance(value, Path) else value
                          for key, value in reset_kwargs.items()},
        "object_counts": [len(scenes[i]["objects"]) for i in range(n)],
        "reset_status_codes": reset_check.status_codes.tolist(),
    })

    writers = []
    try:
        sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4,
                                                         device=args.device))
        cfg = YamBimanualSceneCfg(num_envs=n, env_spacing=args.env_spacing,
                                  replicate_physics=False)
        for side in ("left_arm", "right_arm"):
            getattr(cfg, side).spawn.usd_path = str(SERRATED_USD)
        cfg.top_camera.offset.pos = PINNED_TOP_POS_W
        cfg.top_camera.offset.rot = PINNED_TOP_ROT_OPENGL
        for side in ("left_wrist_camera", "right_wrist_camera"):
            camera = getattr(cfg, side)
            camera.offset.pos = PINNED_WRIST_POS_LINK6
            camera.offset.rot = PINNED_WRIST_ROT_OPENGL
        if camera_config is not None:
            # Station-specific cameras: top pose in the env frame, wrist pose in link_6, fixed K.
            top = camera_config["top"]
            cfg.top_camera.offset.pos = tuple(top["pos"])
            cfg.top_camera.offset.rot = tuple(top["rot_wxyz"])
            cfg.top_camera.offset.convention = top["convention"]
            wrist = camera_config["wrist"]
            for side in ("left_wrist_camera", "right_wrist_camera"):
                camera = getattr(cfg, side)
                camera.offset.pos = tuple(wrist["pos_link6"])
                camera.offset.rot = tuple(wrist["rot_wxyz"])
                camera.offset.convention = wrist["convention"]

        source_names = {"top_camera": "top_camera", "left_wrist_camera": "left_camera",
                        "right_wrist_camera": "right_camera"}
        intrinsics = {name: [] for name in source_names}
        for i in range(n):
            background = scenes[i].get("background")
            if camera_config is not None:
                for sensor in source_names:
                    key = "top" if sensor == "top_camera" else "wrist"
                    intrinsics[sensor].append(np.asarray(camera_config[key]["K"], dtype=np.float32).reshape(3, 3))
                continue
            meta = (json.loads((DATASET / background["episode_id"] / "metadata.json").read_text())
                    if background else None)
            for sensor, source in source_names.items():
                matrix = (meta["camera_info"][source]["intrinsics"]["rgb"]["intrinsics_matrix"]
                          if meta else intrinsics_to_matrix(
                              ROBOT.camera_intrinsics(sensor.removesuffix("_camera"))))
                intrinsics[sensor].append(np.asarray(matrix, dtype=np.float32).reshape(3, 3))
        warps = {}
        for sensor, matrices in intrinsics.items():
            reference = min(matrices, key=lambda k: float(k[0, 0]))
            cfg_sensor = getattr(cfg, sensor)
            cfg_sensor.spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=reference.reshape(-1).tolist(), width=640, height=480,
                f_stop=0.0, projection_type="pinhole", lock_camera=False)
            common_f = float(reference[0, 0])
            warps[sensor] = []
            for matrix in matrices:
                scale = common_f / float(matrix[0, 0])
                warps[sensor].append(np.asarray(
                    [[scale, 0, 320 * (1 - scale)],
                     [0, scale, 240 * (1 - scale)]], dtype=np.float32))

        reset_scene_start = time.perf_counter()
        sim_before_reset = timings["sim_s"]
        robot = InteractiveScene(cfg)
        origins = robot.env_origins.cpu().numpy()
        packed = pack_reset_batch(scenes, env_origins_m={i: origins[i] for i in range(n)})
        if packed.env_ids != tuple(range(n)) or packed.object_mask.shape[0] != n:
            raise RuntimeError("reset batch does not match the vector scene")

        objects = [[] for _ in range(n)]
        sensors = [[] for _ in range(n)]
        for i in range(n):
            spec = scenes[i]
            env_path = f"/World/envs/env_{i}"
            for arm_name in ("LeftArm", "RightArm"):
                for finger in ("left_finger", "right_finger"):
                    link = f"{env_path}/{arm_name}/arm/{finger}"
                    material_path = link + "/serratedPadMaterial"
                    pad = sim_utils.RigidBodyMaterialCfg(
                        static_friction=args.pad_friction[0], dynamic_friction=args.pad_friction[1],
                        restitution=0.0, friction_combine_mode="max",
                        restitution_combine_mode="average")
                    pad.func(material_path, pad)
                    bind_physics_material(link, material_path)
            if spec["background"] is not None:
                background_cfg = sim_utils.UsdFileCfg(usd_path=spec["background"]["usd"])
                background_cfg.func(f"{env_path}/VideoDerivedBackground", background_cfg)
            bin_entry = spec["bin"]
            # GPU filtered contacts require a rigid body target. Keep the bin
            # immobile with a kinematic body so object/bin support is measured.
            bin_cfg = sim_utils.UsdFileCfg(usd_path=bin_entry["usd"])
            bin_yaw = float(bin_entry.get("yaw_rad", 0.0))
            bin_cfg.func(f"{env_path}/PolicyBin", bin_cfg,
                         translation=tuple(bin_entry["position_m"]),
                         orientation=(math.cos(bin_yaw/2), 0.0, 0.0, math.sin(bin_yaw/2)))
            schemas.define_rigid_body_properties(
                f"{env_path}/PolicyBin",
                sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,
                                                 disable_gravity=True))
            paths = {entry["instance_id"]: f"{env_path}/PolicyObject_{entry['instance_id']}"
                     for entry in spec["objects"]}
            for entry in spec["objects"]:
                yaw = float(entry["yaw_rad"])
                path = paths[entry["instance_id"]]
                objects[i].append(RigidObject(RigidObjectCfg(
                    prim_path=path,
                    spawn=sim_utils.UsdFileCfg(usd_path=entry["usd"],
                                               activate_contact_sensors=True),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=tuple(entry["position_m"]),
                        rot=(math.cos(yaw/2), 0, 0, math.sin(yaw/2))))))
                filters = [f"{env_path}/PolicyBin",
                           *(other for name, other in paths.items() if name != entry["instance_id"])]
                sensors[i].append(ContactSensor(ContactSensorCfg(
                    prim_path=path, update_period=0.0,
                    filter_prim_paths_expr=filters)))
            applied = apply_scene_physics(get_current_stage(), spec, paths)
            write_json(output / f"episode_{i:02d}" / "physics_applied.json", applied)
            if camera_config is not None and camera_config["wrist"].get("bracket_stl"):
                replace_wrist_camera_body(get_current_stage(), env_path, camera_config["wrist"])

        sim.reset()
        robot.reset()
        for side in ("left", "right"):
            arm = robot[f"{side}_arm"]
            q = arm.data.default_joint_pos.clone()
            for finger in ("left_finger", "right_finger"):
                q[:, arm.joint_names.index(finger)] = OPEN
            if initial_joints is not None:
                for joint, value in enumerate(initial_joints[side]):
                    q[:, arm.joint_names.index(f"joint{joint+1}")] = float(value)
                for finger in ("left_finger", "right_finger"):
                    q[:, arm.joint_names.index(finger)] = to_finger(initial_joints[f"{side}_gripper"])
            arm.write_joint_state_to_sim(q, torch.zeros_like(q))
            arm.set_joint_position_target(q)
        def step(*, render: bool = False) -> None:
            start = time.perf_counter()
            robot.write_data_to_sim()
            for obj in all_objects:
                obj.write_data_to_sim()
            sim.step(render=render)
            robot.update(DT)
            for obj in all_objects:
                obj.update(DT)
            for sensor in all_sensors:
                sensor.update(DT)
            elapsed = time.perf_counter() - start
            timings["sim_s"] += elapsed
            sim_step_counts["rendered" if render else "physics_only"] += 1
            timings["sim_render_step_s" if render else "sim_physics_only_step_s"] += elapsed

        all_objects = [obj for group in objects for obj in group]
        all_sensors = [sensor for group in sensors for sensor in group]

        for settle_step in range(60):
            step(render=settle_step == 59)
        starts = [[obj.data.root_pos_w[0].cpu().numpy().copy() for obj in group]
                  for group in objects]
        settle_drift = {}
        for i in range(n):
            for j, entry in enumerate(scenes[i]["objects"]):
                expected = np.asarray(entry["position_m"]) + origins[i]
                drift = float(np.linalg.norm(starts[i][j][:2] - expected[:2]))
                if drift > 0.025:
                    if args.settle_drift_action == "raise":
                        raise RuntimeError(f"reset object {i}/{j} moved during settling")
                    settle_drift.setdefault(i, {})[entry["instance_id"]] = drift
        if settle_drift:
            write_json(output / "settle_drift.json", settle_drift)
        timings["reset_scene_s"] = time.perf_counter() - reset_scene_start
        reset_sim_overlap_s = timings["sim_s"] - sim_before_reset

        def calibrated_rgb(rgb, sensor: str, i: int):
            warp = warps[sensor][i]
            if abs(float(warp[0, 0]) - 1.0) < 1e-4:
                return np.ascontiguousarray(rgb)
            return cv2.warpAffine(rgb, warp, (640, 480),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)

        def observations() -> list[dict]:
            state = np.zeros((n, 14), dtype=np.float32)
            for side, offset in (("left", 0), ("right", 7)):
                arm = robot[f"{side}_arm"]
                q = arm.data.joint_pos.cpu().numpy()
                for joint in range(6):
                    state[:, offset+joint] = q[:, arm.joint_names.index(f"joint{joint+1}")]
                state[:, offset+6] = np.clip(
                    q[:, arm.joint_names.index("left_finger")] / OPEN, 0, 1)
            images = {sensor: robot[sensor].data.output["rgb"].cpu().numpy()[:, :, :, :3]
                      for sensor in source_names}
            return [{"state": state[i].copy(), "prompt": PROMPT,
                     "top_camera-images-rgb": calibrated_rgb(images["top_camera"][i], "top_camera", i),
                     "left_camera-images-rgb": calibrated_rgb(images["left_wrist_camera"][i], "left_wrist_camera", i),
                     "right_camera-images-rgb": calibrated_rgb(images["right_wrist_camera"][i], "right_wrist_camera", i)}
                    for i in range(n)]

        running = [True] * n
        def apply(actions) -> None:
            for side, offset in (("left", 0), ("right", 7)):
                arm = robot[f"{side}_arm"]
                target = arm.data.joint_pos.clone()
                limits = arm.data.joint_pos_limits
                for i in range(n):
                    if not running[i]:
                        continue
                    for joint in range(6):
                        index = arm.joint_names.index(f"joint{joint+1}")
                        desired = float(np.clip(actions[i, offset+joint],
                                                float(limits[i, index, 0]),
                                                float(limits[i, index, 1])))
                        current = float(target[i, index])
                        target[i, index] = float(np.clip(desired, current-.08, current+.08))
                    for finger in ("left_finger", "right_finger"):
                        index = arm.joint_names.index(finger)
                        current = float(target[i, index])
                        target[i, index] = float(np.clip(to_finger(actions[i, offset+6]),
                                                         current-.005, current+.005))
                arm.set_joint_position_target(target)

        def containment(i: int, j: int, poses: list) -> tuple[str, bool, float, dict]:
            """poses: (position, quat) of every object in env i (world frame)."""
            spec = scenes[i]
            bin_entry = spec["bin"]
            bin_yaw = float(bin_entry.get("yaw_rad", 0.0))
            local_pos = poses[j][0] - origins[i]
            height_ok = (local_pos[2] > spec["table_z_m"] + .002 and
                         local_pos[2] < spec["table_z_m"] + .4)
            if "opening" in bin_entry:
                # Inner-opening rule (task contract `bin_opening_rule`): needs the bin's measured opening.
                objs = [{"xyz": (pos - origins[i]).tolist(), "quat_wxyz": q.tolist(),
                         "rings": entry.get("outer_profile_m"), "local_bounds_m": entry["local_bounds_m"]}
                        for (pos, q), entry in zip(poses, spec["objects"])]
                status, flags, metrics = bin_opening_containment(
                    objs, j, bin_entry["position_m"], bin_yaw, bin_entry["opening"],
                    penetration_tolerance_m=penetration_tolerance_m, rim_band_m=rim_band_m)
                if status == "pass" and not height_ok:
                    status = "unknown"
                return status, status == "pass", max(metrics["over_rim_m"], 0.0), {
                    "containment_rule": "sim_bin_opening_rule", "containment_flags": flags, **metrics}
            # Outer-rectangle rule, evaluated in the bin's own frame so a yawed bin is handled.
            pos_b, quat_b = to_bin_frame(local_pos, poses[j][1], bin_entry["position_m"], bin_yaw)
            # Scenes may declare rotationally symmetric objects; their footprint ignores yaw.
            bounds_fn = (round_bounds_xy if spec["objects"][j].get("footprint") == "round"
                         else rotated_bounds_xy)
            bounds = bounds_fn(pos_b, quat_b, spec["objects"][j]["local_bounds_m"])
            low = np.asarray(bin_entry["local_bounds_m"][0][:2])
            high = np.asarray(bin_entry["local_bounds_m"][1][:2])
            footprint, overhang = projected_bin_containment(
                bounds, pos_b[:2], low, high,
                overhang_tolerance_m=overhang_tolerance_m)
            status = footprint if footprint == "fail" or height_ok else "unknown"
            return status, status == "pass", overhang, {
                "containment_rule": "sim_rotated_local_bounds_vs_nominal_bin_rectangle"}

        def grippers_clear(i: int, position) -> bool:
            for side in ("left", "right"):
                arm = robot[f"{side}_arm"]
                wrist = arm.data.body_pose_w[i, arm.body_names.index("link_6"), :3]
                if float(torch.linalg.vector_norm(wrist - wrist.new_tensor(position))) <= .10:
                    return False
            return True

        def write_frame(i: int, elapsed: float) -> None:
            started = time.perf_counter()
            canvas = np.zeros((720, 640, 3), dtype=np.uint8)
            for sensor, (x, y, width, height) in (
                ("left_wrist_camera", (0, 0, 320, 240)),
                ("right_wrist_camera", (320, 0, 320, 240)),
                ("top_camera", (0, 240, 640, 480)),
            ):
                rgb = calibrated_rgb(robot[sensor].data.output["rgb"][i].cpu().numpy()[:, :, :3],
                                     sensor, i)
                canvas[y:y+height, x:x+width] = cv2.resize(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (width, height))
            for label, xy in (("left wrist", (12, 27)), ("right wrist", (332, 27)),
                              ("policy top", (12, 272)),
                              (f"env {i:02d} | {elapsed:.1f}s", (12, 298))):
                cv2.putText(canvas, label, xy, cv2.FONT_HERSHEY_SIMPLEX, .6,
                            (255, 255, 255), 2)
            writers[i].write(canvas)
            timings["video_write_s"] += time.perf_counter() - started

        for i in range(n):
            video = output / f"episode_{i:02d}" / "video.mp4"
            video_fps = 30 / args.chunk_steps if args.render_mode == "sparse" else 10
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     video_fps, (640, 720))
            if not writer.isOpened():
                raise RuntimeError(f"cannot open {video}")
            writers.append(writer)

        histories = [[deque(maxlen=21) for _ in group] for group in objects]
        stop_reasons = [None] * n
        policy_steps = [0] * n
        inferences = [0] * n
        video_frames = [0] * n
        latest_evidence = [{} for _ in range(n)]
        latest_verdicts = [None] * n

        def evidence_for(i: int) -> dict:
            measured = {}
            poses = [(obj.data.root_pos_w[0].cpu().numpy().copy(), obj.data.root_quat_w[0].cpu().numpy().copy())
                     for obj in objects[i]]
            for j, entry in enumerate(scenes[i]["objects"]):
                obj = objects[i][j]
                pos, quat = poses[j]
                status, inside, overhang, rule_evidence = containment(i, j, poses)
                clear = grippers_clear(i, pos)
                speed = float(torch.linalg.vector_norm(obj.data.root_lin_vel_w[0]))
                matrix = sensors[i][j].data.force_matrix_w
                # The sensor filters out the table and robot; only bin and
                # other requested objects contribute to this support force.
                support_force = (float(torch.clamp(matrix[0, 0, :, 2], min=0).sum())
                                 if matrix is not None else None)
                supported = support_force is not None and support_force > .05
                histories[i][j].append((pos, speed, inside, clear, supported))
                history = histories[i][j]
                stable = (len(history) == history.maxlen and
                          all(row[1] < .10 for row in history) and
                          max(np.linalg.norm(row[0] - history[-1][0]) for row in history) < .012)
                measured[entry["instance_id"]] = {
                    "inside_bin": inside,
                    "projected_bounds_containment": status,
                    "bounding_box_overhang_m": overhang,
                    "released": clear,
                    "dwell_2s_stable": bool(stable),
                    "supported_by_bin_or_object": (None if support_force is None else bool(supported)),
                    "support_contact_upward_n": support_force,
                    "final_quaternion_wxyz": quat.tolist(),
                    **rule_evidence,
                    # Reset assets are authored and placed with local +Z as
                    # the functional upright axis (only yaw is sampled).
                    "functional_up_axis_local": [0, 0, 1],
                }
            return measured

        packer = msgpack_numpy.Packer()
        steps = max(step_limits)
        policy_batch_plan = None
        with connect(f"ws://{args.host}:{args.port}", compression=None,
                     max_size=None, open_timeout=10) as ws:
            metadata = msgpack_numpy.unpackb(ws.recv())
            if metadata.get("batched_vla_protocol") != 1:
                raise RuntimeError("serve_batched_policy.py is required")
            if metadata.get("batch_plan_protocol") != 1:
                raise RuntimeError("Restart the updated serve_batched_policy.py for adaptive batching")
            chunk = None
            for tick in range(steps):
                if not any(running):
                    break
                if chunk is None or tick % args.chunk_steps == 0:
                    policy_started = time.perf_counter()
                    batch_obs = observations()
                    if tick == 0 and args.save_first_frames:
                        for i in range(n):
                            for key in ("top_camera", "left_camera", "right_camera"):
                                cv2.imwrite(str(output / f"episode_{i:02d}" / f"first_{key}.png"),
                                            cv2.cvtColor(batch_obs[i][f"{key}-images-rgb"], cv2.COLOR_RGB2BGR))
                    ws.send(packer.pack({"batch": batch_obs}))
                    response = ws.recv()
                    timings["policy_roundtrip_s"] += time.perf_counter() - policy_started
                    if isinstance(response, str):
                        raise RuntimeError(f"OpenPI server: {response}")
                    payload = msgpack_numpy.unpackb(response)
                    policy_timing = payload.get("policy_timing", {})
                    plan = {key: policy_timing.get(key) for key in
                            ("batch_size", "microbatches", "model_batch_sizes")}
                    if (plan["batch_size"] != n or
                            not isinstance(plan["microbatches"], list) or
                            not isinstance(plan["model_batch_sizes"], list) or
                            sum(plan["microbatches"]) != n or
                            len(plan["microbatches"]) != len(plan["model_batch_sizes"]) or
                            any(actual > model for actual, model in zip(
                                plan["microbatches"], plan["model_batch_sizes"]))):
                        raise ValueError(f"invalid VLA batch plan: {plan}")
                    if policy_batch_plan is not None and plan != policy_batch_plan:
                        raise ValueError(f"VLA batch plan changed: {policy_batch_plan} -> {plan}")
                    policy_batch_plan = plan
                    timings["policy_inference_s"] += float(policy_timing.get("infer_ms", 0)) / 1000
                    chunk = np.asarray(payload["actions"], dtype=np.float32)
                    if (chunk.ndim != 3 or chunk.shape[0] != n or chunk.shape[2] != 14 or
                            chunk.shape[1] < args.chunk_steps or not np.isfinite(chunk).all()):
                        raise ValueError(f"invalid VLA action chunk {chunk.shape}")
                    for i in range(n):
                        if running[i]:
                            inferences[i] += 1
                apply(chunk[:, tick % args.chunk_steps, :])
                active_before = running.copy()
                deadline_now = any(active_before[i] and tick + 1 == step_limits[i]
                                   for i in range(n))
                chunk_end = ((tick + 1) % args.chunk_steps == 0 or
                             tick == steps - 1 or deadline_now)
                video_now = chunk_end if args.render_mode == "sparse" else tick % 3 == 0
                for physics_step in range(4):
                    step(render=(args.render_mode == "dense" or
                                 (chunk_end and physics_step == 3)))
                for i in range(n):
                    if not active_before[i]:
                        continue
                    policy_steps[i] += 1
                    reached_limit = policy_steps[i] >= step_limits[i]
                    if tick % 3 == 0 or reached_limit:
                        latest_evidence[i] = evidence_for(i)
                        latest_verdicts[i] = timed("verifier_s", verify_episode,
                                                  scenes[i], latest_evidence[i],
                                                  contract=task_contract)
                        if latest_verdicts[i]["status"] == "pass":
                            running[i] = False
                            stop_reasons[i] = "verifier_pass"
                    if reached_limit and running[i]:
                        running[i] = False
                        stop_reasons[i] = "time_limit"
                    if video_now or reached_limit:
                        write_frame(i, policy_steps[i]/30)
                        video_frames[i] += 1
                if tick % 30 == 0:
                    print(json.dumps({"sim_s": round((tick+1)/30, 2),
                                      "active": sum(running)}), flush=True)

        evidence = {}
        reports = {}
        for i in range(n):
            evidence[i] = latest_evidence[i]
            write_json(output / f"episode_{i:02d}" / "evidence.json", evidence[i])
            reports[i] = {"episode": i,
                          "assets": [entry["asset_id"] for entry in scenes[i]["objects"]],
                          "policy_steps": policy_steps[i], "inferences": inferences[i],
                          "video_frames": video_frames[i],
                          "elapsed_sim_s": policy_steps[i]/30,
                          "time_limit_s": time_limits_s[i],
                          "finish_reason": stop_reasons[i] or "time_limit",
                          "initial_xyz_w_m": [row.tolist() for row in starts[i]],
                          "final_xyz_w_m": [obj.data.root_pos_w[0].cpu().tolist()
                                            for obj in objects[i]],
                          "policy_server": {str(k): str(v) for k, v in metadata.items()},
                          "video": str(output / f"episode_{i:02d}" / "video.mp4")}

        verified = timed("verifier_s", verify_episode_batch, scenes, evidence,
                         contract=task_contract)
        evaluation_wall_s = time.perf_counter() - wall_start
        for i in range(n):
            reports[i]["verifier"] = verified.results[i]
            finalize_started = time.perf_counter()
            writers[i].release()
            writers[i] = None
            make_browser_video(output / f"episode_{i:02d}" / "video.mp4")
            timings["video_finalize_s"] += time.perf_counter() - finalize_started
            write_json(output / f"episode_{i:02d}" / "result.json", reports[i])
            print(json.dumps({"episode": i, "verifier": verified.results[i]["status"],
                              "reason": reports[i]["finish_reason"]}), flush=True)
        exclusive = (timings["reset_generation_s"] + timings["reset_scene_s"] +
                     timings["verifier_s"] + timings["policy_roundtrip_s"] +
                     timings["sim_s"] - reset_sim_overlap_s +
                     timings["video_write_s"])
        write_json(output / "summary_result.json", {
            "verifier_counts": {status: sum(r["status"] == status for r in verified.results.values())
                                for status in ("pass", "fail", "unknown", "error")},
            "policy_batch_plan": policy_batch_plan,
            "sim_step_counts": sim_step_counts,
            "timings_s": {**timings, "reset_sim_overlap_s": reset_sim_overlap_s,
                          "policy_overhead_s": timings["policy_roundtrip_s"] - timings["policy_inference_s"],
                          "evaluation_wall_s": evaluation_wall_s,
                          "other_s": evaluation_wall_s - exclusive},
            "verifier_status_codes": verified.status_codes.tolist(),
            "videos": [str(output / f"episode_{i:02d}" / "video.mp4") for i in range(n)],
        })
        os._exit(0)
    except BaseException as exc:
        traceback.print_exc()
        write_json(output / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        for writer in writers:
            if writer is not None:
                writer.release()
        os._exit(1)


def build_parser(*, include_output_dir: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--time-limit", "--seconds", dest="seconds", type=float,
                        default=30, metavar="SECONDS",
                        help="Fixed episode limit when adaptive timing is off; default 30 seconds")
    parser.add_argument("--adaptive-time-limit", action=argparse.BooleanOptionalAction,
                        default=True, help="Scale each episode's time limit by its object count")
    parser.add_argument("--time-limit-per-object", type=float, default=20,
                        metavar="SECONDS", help="Seconds per object; default 20")
    parser.add_argument("--chunk-steps", type=int, default=50)
    parser.add_argument("--host", "--vla-host", default="127.0.0.1")
    parser.add_argument("--port", "--vla-port", type=int, default=8111)
    parser.add_argument("--render-mode", choices=("sparse", "dense"), default="dense")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--env-spacing", type=float, default=2.5)
    reset = parser.add_argument_group("reset manager")
    reset.add_argument("--number-of-objects", type=int, default=4,
                       help="Maximum count when varying is enabled")
    reset.add_argument("--varying-object-number", action=argparse.BooleanOptionalAction,
                       default=True, help="Sample 1..maximum; use --no-varying-object-number for an exact count")
    reset.add_argument("--object-type", choices=OBJECT_TYPE_CHOICES, metavar="TYPE",
                       help="Restrict object class; choices: %(choices)s")
    reset.add_argument("--base-seed", "--seed", type=int, default=42)
    reset.add_argument("--seeds", nargs="+", type=int,
                       help="One explicit seed per environment; overrides --base-seed")
    reset.add_argument("--randomize-background", action=argparse.BooleanOptionalAction,
                       default=True)
    reset.add_argument("--background-episode")
    reset.add_argument("--catalog-path", type=Path, default=DEFAULT_CATALOG)
    reset.add_argument("--background-registry-path", type=Path,
                       default=DEFAULT_BACKGROUND_REGISTRY)
    reset.add_argument("--max-layout-attempts", type=int, default=100)
    reset.add_argument("--object-mass-scale", type=float, default=0.65)
    reset.add_argument("--object-static-friction-scale", type=float, default=1.60)
    reset.add_argument("--object-dynamic-friction-scale", type=float, default=1.45)
    matched = parser.add_argument_group("prepared scenes and station overrides (optional)")
    matched.add_argument("--scenes-file", type=Path,
                         help="JSON {'scenes': [...]} with one prepared scene per environment; "
                              "replaces reset generation")
    matched.add_argument("--camera-config", type=Path,
                         help="JSON with top/wrist camera poses, conventions and K; replaces the pinned "
                              "cameras and per-background intrinsics")
    matched.add_argument("--initial-joints", type=Path,
                         help="JSON {'left': [6], 'right': [6], 'left_gripper': g, 'right_gripper': g}")
    matched.add_argument("--settle-drift-action", choices=("raise", "warn"), default="raise",
                         help="On >2.5 cm reset settling drift: abort (default) or record settle_drift.json")
    matched.add_argument("--save-first-frames", action="store_true",
                         help="Write each environment's first policy observation images")
    matched.add_argument("--pad-friction", type=float, nargs=2, default=(1.6, 1.3),
                         metavar=("STATIC", "DYNAMIC"),
                         help="Gripper finger pad friction (combine mode max); default 1.6 1.3")
    if include_output_dir:
        parser.add_argument("--output-dir", type=Path,
                            default=OUTPUT_ROOT / "reset_policy_verifier_32_dense_render")
    return parser


def replace_wrist_camera_body(stage, env_path: str, wrist: dict) -> None:
    """Visual-only: hide the stock D405 body and add the real D405 + bracket mesh at the camera pose.

    The stock body sits where the real crank_4310 bracket places the lens and can block the wrist
    view; no collision, mass or contact is added.
    """
    import numpy as np
    from pxr import Gf, UsdGeom, UsdShade, Vt, Sdf

    data = yamlab_paths.resolve(wrist["bracket_stl"]).read_bytes()
    count = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    corners = np.frombuffer(data, record, count, 84)["corners"].reshape(-1, 3)
    vertices, triangles = np.unique(corners, axis=0, return_inverse=True)
    for arm in ("LeftArm", "RightArm"):
        base = f"{env_path}/{arm}/arm"
        for body in ("camera_d405", "camera_mount"):
            visuals = stage.GetPrimAtPath(f"{base}/{body}/visuals")
            if visuals:
                UsdGeom.Imageable(visuals).MakeInvisible()
        mesh = UsdGeom.Mesh.Define(stage, f"{base}/link_6/wrist_d405_bracket")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles) // 3, 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.reshape(-1).astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.AddTransformOp().Set(Gf.Matrix4d(np.asarray(wrist["link6_T_bracket"], float).T.tolist()))
        material = UsdShade.Material.Define(stage, f"{base}/link_6/wrist_d405_bracket_material")
        shader = UsdShade.Shader.Define(stage, f"{base}/link_6/wrist_d405_bracket_material/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*wrist.get("bracket_rgb", (0.85, 0.85, 0.85))))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if (args.num_envs < 1 or args.seconds <= 0 or args.time_limit_per_object <= 0 or
            not 1 <= args.chunk_steps <= 50):
        parser.error("num-envs and time limits must be positive; chunk-steps must be 1..50")
    counts = (args.number_of_objects if isinstance(args.number_of_objects, list)
              else [args.number_of_objects])
    if any(count < 1 for count in counts) or args.max_layout_attempts < 1:
        parser.error("number-of-objects and max-layout-attempts must be positive")
    if args.seeds is not None and len(args.seeds) != args.num_envs:
        parser.error(f"--seeds requires exactly {args.num_envs} values")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    run(args)


if __name__ == "__main__":
    main()
