"""Run multiple mixed-dish VLA evaluations in one Isaac Lab scene.

Robots, physics, and the three TiledCamera outputs share one SimulationContext.
All active episodes advance on the same 120 Hz simulation clock. OpenPI receives
one fixed-size observation batch per action chunk to avoid JAX recompilation.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import os
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from object_physics import ObjectPhysicsTuning, apply_physics_override

from run_openpi_sim import (
    CASE_NAMES, DATASET, DEFAULT_MANIFEST, DT, EVAL_VERSION, OUTPUT_ROOT, OPEN,
    PINNED_TOP_POS_W, PINNED_TOP_ROT_OPENGL, PINNED_WRIST_POS_LINK6,
    PINNED_WRIST_ROT_OPENGL, PROMPT, REAL2SIM_ASSETS, SERRATED_USD,
    cases, episode_dir, make_browser_video, pitch_camera_quaternion,
    to_finger, write_asset_info,
)

VECTOR_EVAL_VERSION = EVAL_VERSION + 1
OPENPI_CLIENT_SRC = Path.home() / "openpi/packages/openpi-client/src"
if OPENPI_CLIENT_SRC.is_dir():
    sys.path.insert(0, str(OPENPI_CLIENT_SRC))


def run(args):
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
    from isaaclab.sim import SimulationContext
    from isaaclab.sim.utils import bind_physics_material
    from openpi_client import msgpack_numpy
    from websockets.sync.client import connect
    from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg

    tuning = ObjectPhysicsTuning(args.object_mass_scale,
                                 args.object_static_friction_scale,
                                 args.object_dynamic_friction_scale)
    all_cases = cases(args.variants_manifest, tuning)
    if args.stress_envs is not None:
        # Repeat real source configurations while giving each clone its own
        # output slot. This measures camera/robot/VLA capacity beyond the
        # twenty distinct dishes without changing the evaluation case list.
        source_cases = [case for case in all_cases
                        if case["index"] not in args.skip_episode_index]
        if not source_cases:
            raise ValueError("no stress source cases selected")
        selected = []
        for i in range(args.stress_envs):
            case = copy.deepcopy(source_cases[i % len(source_cases)])
            case["source_case_index"] = case["index"]
            case["index"] = i
            selected.append(case)
    else:
        indices = ([int(x) for x in args.episode_indices.split(",")]
                   if args.episode_indices else list(range(args.episodes)))
        if len(indices) != len(set(indices)) or any(i < 0 or i >= len(all_cases) for i in indices):
            raise ValueError("episode indices must be distinct and between 0 and 19")
        selected = [all_cases[i] for i in indices if i not in args.skip_episode_index]
    if not selected:
        raise ValueError("no episodes selected")
    if args.num_envs is not None and len(selected) != args.num_envs:
        raise ValueError("num-envs must equal the number of selected episodes")
    # A fixed batch size avoids recompiling the JAX VLA as episodes finish.
    n = len(selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case in selected:
        folder = episode_dir(args.output_dir, case)
        folder.mkdir(parents=True, exist_ok=True)
        write_asset_info(folder, case, args.variants_manifest)
    writers = []
    reports = []
    completed = set()

    def save_summary():
        finished = [reports[i] for i in range(n) if i in completed]
        summary = {"episodes": finished,
                   "successes": sum(bool(r.get("success")) for r in finished),
                   "attempted": len(finished), "requested": n,
                   "num_envs": n, "policy_batch_size": n,
                   "rendered_cameras": ["top_camera", "left_wrist_camera", "right_wrist_camera"],
                   "video_size": [640, 720] if args.record_video else None,
                   "time_limit_s": args.seconds,
                   "manifest": str(args.variants_manifest),
                   "physics_tuning": tuning.as_dict() if tuning.enabled else None}
        temp = args.output_dir / "summary.tmp.json"
        temp.write_text(json.dumps(summary, indent=2) + "\n")
        temp.replace(args.output_dir / "summary.json")

    def finish(i, status="completed", error=None):
        if i in completed:
            return
        case = selected[i]
        folder = episode_dir(args.output_dir, case)
        if writers[i] is not None:
            writers[i].release()
            writers[i] = None
            if status == "completed":
                try:
                    make_browser_video(folder / "video.mp4")
                except Exception as exc:
                    status, error = "error", f"video conversion failed: {exc}"
        reports[i]["status"] = status
        if error:
            reports[i]["error"] = str(error)
            reports[i]["success"] = False
        (folder / "result.json").write_text(json.dumps(reports[i], indent=2) + "\n")
        completed.add(i)
        save_summary()
        print(json.dumps({"episode": case["index"], "status": status,
                          "success": reports[i].get("success", False)}), flush=True)

    for case in selected:
        video = episode_dir(args.output_dir, case) / "video.mp4"
        writer = None
        if args.record_video:
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 720))
            if not writer.isOpened():
                raise RuntimeError(f"cannot open video writer: {video}")
        writers.append(writer)
        reports.append({"episode": case["index"], "asset": case["asset"],
                        "eval_version": VECTOR_EVAL_VERSION, "status": "running",
                        "success": False, "time_limit_s": args.seconds,
                        "variants_manifest": str(args.variants_manifest),
                        "wrist_pitch_deg": args.wrist_pitch_deg,
                        "camera_calibration": args.camera_calibration,
                        "wrist_camera_z_offset_m": args.wrist_camera_z_offset_m,
                        "serrated_gripper": args.serrated_gripper,
                        "pad_static_friction": args.pad_static_friction if args.serrated_gripper else None,
                        "pad_dynamic_friction": args.pad_dynamic_friction if args.serrated_gripper else None,
                        "physics_tuning": tuning.as_dict() if tuning.enabled else None,
                        "video": str(video) if args.record_video else None,
                        "source_case_index": case.get("source_case_index", case["index"])})

    try:
        sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
        cfg = YamBimanualSceneCfg(num_envs=n, env_spacing=args.env_spacing,
                                  replicate_physics=False)
        crankshaft = (SERRATED_USD if args.serrated_gripper else
                      REAL2SIM_ASSETS / "robots/crankshaft/yam_xdof_crankshaft_preview.usd")
        if not crankshaft.is_file():
            raise FileNotFoundError(crankshaft)
        for side in ("left_arm", "right_arm"):
            getattr(cfg, side).spawn.usd_path = str(crankshaft)
        if args.camera_calibration == "pinned":
            cfg.top_camera.offset.pos = PINNED_TOP_POS_W
            cfg.top_camera.offset.rot = PINNED_TOP_ROT_OPENGL
        for side in ("left_wrist_camera", "right_wrist_camera"):
            wrist = getattr(cfg, side)
            if args.camera_calibration == "pinned":
                wrist.offset.pos = (PINNED_WRIST_POS_LINK6[0], PINNED_WRIST_POS_LINK6[1],
                                    PINNED_WRIST_POS_LINK6[2] + args.wrist_camera_z_offset_m)
                wrist.offset.rot = PINNED_WRIST_ROT_OPENGL
            wrist.offset.rot = pitch_camera_quaternion(wrist.offset.rot, args.wrist_pitch_deg)
        sensor_names = {"top_camera": "top_camera", "left_wrist_camera": "left_camera",
                        "right_wrist_camera": "right_camera"}
        intrinsic_matrices = {name: [] for name in sensor_names}
        for case in selected:
            metadata = json.loads((DATASET / case["object"]["episode_id"] / "metadata.json").read_text())
            for sensor, source_name in sensor_names.items():
                intrinsic_matrices[sensor].append(np.asarray(
                    metadata["camera_info"][source_name]["intrinsics"]["rgb"]["intrinsics_matrix"],
                    dtype=np.float32))
        image_warps = {}
        for sensor, matrices in intrinsic_matrices.items():
            # The tiled render product uses one effective focal length for all
            # its camera instances. Render at the widest source FOV, then crop
            # each RGB image to its episode's narrower focal length. Isaac's
            # renderer ignores USD aperture offsets, so both old and new
            # cameras have an effective principal point at image center.
            reference = min(matrices, key=lambda k: float(k[0, 0]))
            cfg_sensor = getattr(cfg, sensor)
            cfg_sensor.spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=reference.reshape(-1).tolist(), width=640, height=480,
                f_stop=0.0, projection_type="pinhole", lock_camera=False)
            common_f = float(reference[0, 0])
            image_warps[sensor] = []
            for matrix in matrices:
                scale = common_f / float(matrix[0, 0])
                image_warps[sensor].append(np.asarray(
                    [[scale, 0, 320 * (1 - scale)],
                     [0, scale, 240 * (1 - scale)]], dtype=np.float32))
        scene = InteractiveScene(cfg)
        origins = scene.env_origins.cpu().numpy()
        backgrounds = json.loads((REAL2SIM_ASSETS / "backgrounds/video_derived/registry.json").read_text())["backgrounds"]
        objects = []
        for i, case in enumerate(selected):
            env_path = f"/World/envs/env_{i}"
            episode_id = case["object"]["episode_id"]
            if args.serrated_gripper:
                for arm_name in ("LeftArm", "RightArm"):
                    for finger in ("left_finger", "right_finger"):
                        link = f"{env_path}/{arm_name}/arm/{finger}"
                        material_path = link + "/serratedPadMaterial"
                        material = sim_utils.RigidBodyMaterialCfg(
                            static_friction=args.pad_static_friction,
                            dynamic_friction=args.pad_dynamic_friction, restitution=0.0,
                            friction_combine_mode="max", restitution_combine_mode="average")
                        material.func(material_path, material)
                        bind_physics_material(link, material_path)
            bg = next(x for x in backgrounds if x["episode_id"] == episode_id)
            bg_cfg = sim_utils.UsdFileCfg(usd_path=str(REAL2SIM_ASSETS / bg["usd"]))
            bg_cfg.func(f"{env_path}/VideoDerivedBackground", bg_cfg)
            bin_cfg = sim_utils.UsdFileCfg(usd_path=str(case["bin"]["usd"]))
            bin_cfg.func(f"{env_path}/PolicyBin", bin_cfg,
                         translation=(*case["bin_xy_m"], .7517))
            objects.append(RigidObject(RigidObjectCfg(
                prim_path=f"{env_path}/PolicyObject",
                spawn=sim_utils.UsdFileCfg(usd_path=str(case["variant"]["variant_usd"])),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(*case["object_xy_m"], .7537)))))
            if tuning.enabled:
                from isaaclab.sim.utils import get_current_stage
                apply_physics_override(get_current_stage(), f"{env_path}/PolicyObject",
                                       case["variant"])
        sim.reset()
        scene.reset()
        for side in ("left", "right"):
            arm = scene[f"{side}_arm"]
            q = arm.data.default_joint_pos.clone()
            for i, case in enumerate(selected):
                source = DATASET / case["object"]["episode_id"]
                joints = np.load(source / f"{side}-joint_pos.npy", mmap_mode="r")[0]
                gripper = float(np.load(source / f"{side}-gripper_pos.npy", mmap_mode="r")[0, 0])
                for j in range(6):
                    q[i, arm.joint_names.index(f"joint{j+1}")] = float(joints[j])
                for finger in ("left_finger", "right_finger"):
                    q[i, arm.joint_names.index(finger)] = to_finger(gripper)
            arm.write_joint_state_to_sim(q, torch.zeros_like(q))
            arm.set_joint_position_target(q)
        inactive_targets = {side: scene[f"{side}_arm"].data.joint_pos.clone()
                            for side in ("left", "right")}

        def step():
            scene.write_data_to_sim()
            for obj in objects:
                obj.write_data_to_sim()
            sim.step()
            scene.update(DT)
            for obj in objects:
                obj.update(DT)

        for _ in range(60):
            step()
        starts = []
        for i, case in enumerate(selected):
            pos = objects[i].data.root_pos_w[0].cpu().numpy().copy()
            starts.append(pos)
            expected = np.asarray(case["object_xy_m"]) + origins[i, :2]
            if np.linalg.norm(pos[:2] - expected) > .02:
                raise RuntimeError(f"episode {case['index']} object moved during reset: {pos.tolist()}")

        def calibrated_rgb(rgb, sensor, i):
            warp = image_warps[sensor][i]
            if abs(float(warp[0, 0]) - 1.0) < 1e-4:
                return np.ascontiguousarray(rgb)
            return cv2.warpAffine(rgb, warp, (640, 480),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)

        def observations():
            state = np.zeros((n, 14), dtype=np.float32)
            for side, offset in (("left", 0), ("right", 7)):
                arm = scene[f"{side}_arm"]
                q = arm.data.joint_pos.cpu().numpy()
                for j in range(6):
                    state[:, offset+j] = q[:, arm.joint_names.index(f"joint{j+1}")]
                state[:, offset+6] = np.clip(q[:, arm.joint_names.index("left_finger")] / OPEN, 0, 1)
            images = {}
            for key, sensor in (("top_camera-images-rgb", "top_camera"),
                                ("left_camera-images-rgb", "left_wrist_camera"),
                                ("right_camera-images-rgb", "right_wrist_camera")):
                images[key] = scene[sensor].data.output["rgb"].cpu().numpy()[:, :, :, :3]
            return [{"state": state[i].copy(), "prompt": PROMPT,
                     **{key: calibrated_rgb(rgb[i], sensor, i)
                        for key, sensor, rgb in (
                            ("top_camera-images-rgb", "top_camera", images["top_camera-images-rgb"]),
                            ("left_camera-images-rgb", "left_wrist_camera", images["left_camera-images-rgb"]),
                            ("right_camera-images-rgb", "right_wrist_camera", images["right_camera-images-rgb"]))}}
                    for i in range(n)]

        def apply(actions, modes):
            for side, offset in (("left", 0), ("right", 7)):
                arm = scene[f"{side}_arm"]
                target = arm.data.joint_pos.clone()
                limits = arm.data.joint_pos_limits
                for i, case in enumerate(selected):
                    if modes[i] != "running" or side != case["active_arm"]:
                        target[i] = inactive_targets[side][i] if side != case["active_arm"] else target[i]
                        continue
                    action = actions[i]
                    for j in range(6):
                        index = arm.joint_names.index(f"joint{j+1}")
                        desired = float(np.clip(action[offset+j], float(limits[i, index, 0]),
                                                float(limits[i, index, 1])))
                        current = float(target[i, index])
                        target[i, index] = float(np.clip(desired, current - .08, current + .08))
                    for finger in ("left_finger", "right_finger"):
                        index = arm.joint_names.index(finger)
                        current = float(target[i, index])
                        target[i, index] = float(np.clip(to_finger(float(action[offset+6])),
                                                         current - .005, current + .005))
                arm.set_joint_position_target(target)

        def safety(i):
            case = selected[i]
            active = scene[f"{case['active_arm']}_arm"]
            wrist = active.data.body_pose_w[i, active.body_names.index("link_6"), :3]
            local_y = float(wrist[1]) - float(origins[i, 1])
            if case["active_arm"] == "left" and local_y < -.05:
                return "active wrist crossed into right arm workspace"
            if case["active_arm"] == "right" and local_y > .05:
                return "active wrist crossed into left arm workspace"
            left, right = scene["left_arm"], scene["right_arm"]
            names = ("link_4", "link_5", "link_6")
            a = left.data.body_pose_w[i, [left.body_names.index(x) for x in names], :3]
            b = right.data.body_pose_w[i, [right.body_names.index(x) for x in names], :3]
            clearance = float(torch.cdist(a, b).min())
            return f"arm link centers within {clearance:.3f} m" if clearance < .14 else None

        def snapshot(i):
            case = selected[i]
            object_xyz = objects[i].data.root_pos_w[0]
            position = object_xyz.cpu().numpy().copy()
            wrist_arm = scene[f"{case['active_arm']}_arm"]
            wrist = wrist_arm.data.body_pose_w[i, wrist_arm.body_names.index("link_6"), :3]
            stats = diagnostics[i]
            stats["height"] = max(stats["height"], float(position[2]))
            stats["travel"] = max(stats["travel"], float(np.linalg.norm(position[:2] - starts[i][:2])))
            stats["distance"] = min(stats["distance"], float(torch.linalg.vector_norm(wrist - object_xyz)))
            local = position - origins[i]
            half = np.asarray(case["bin"]["outer_dimensions_m"][:2]) / 2
            inside = bool(np.all(np.abs(local[:2] - case["bin_xy_m"])
                                 + case["radius_m"] + .01 < half)
                          and .7547 < local[2] < 1.1017)
            clear = True
            for side in ("left", "right"):
                arm = scene[f"{side}_arm"]
                grip = arm.data.body_pose_w[i, arm.body_names.index("link_6"), :3]
                clear &= bool(float(torch.linalg.vector_norm(grip - object_xyz)) > .10)
            windows[i].append((position, inside, clear))

        def write_frame(i, elapsed):
            case = selected[i]
            canvas = np.zeros((720, 640, 3), dtype=np.uint8)
            for sensor, (x, y, width, height) in (
                ("left_wrist_camera", (0, 0, 320, 240)),
                ("right_wrist_camera", (320, 0, 320, 240)),
                ("top_camera", (0, 240, 640, 480)),
            ):
                rgb = calibrated_rgb(scene[sensor].data.output["rgb"][i].cpu().numpy()[:, :, :3],
                                     sensor, i)
                canvas[y:y+height, x:x+width] = cv2.resize(
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (width, height))
            for label, xy, scale in (("left wrist", (12, 27), .58),
                                     ("right wrist", (332, 27), .58),
                                     ("policy top", (12, 272), .7),
                                     (f"{case['asset']} | {elapsed:.1f}s", (12, 298), .5)):
                cv2.putText(canvas, label, xy, cv2.FONT_HERSHEY_SIMPLEX,
                            scale, (255, 255, 255), 2 if scale > .5 else 1)
            writers[i].write(canvas)

        def outcome(i, reason, executed, inferred, stopped):
            case = selected[i]
            final = objects[i].data.root_pos_w[0].cpu().numpy().copy()
            local = final - origins[i]
            half = np.asarray(case["bin"]["outer_dimensions_m"][:2]) / 2
            inside = bool(np.all(np.abs(local[:2] - case["bin_xy_m"])
                                 + case["radius_m"] + .01 < half)
                          and .7547 < local[2] < 1.1017)
            positions = ([p for p, _, _ in windows[i]] if reason == "early_success"
                         else dwell_positions[i])
            stable = bool(positions and max(np.linalg.norm(p - final) for p in positions) < .012)
            released = True
            for side in ("left", "right"):
                arm = scene[f"{side}_arm"]
                grip = arm.data.body_pose_w[i, arm.body_names.index("link_6"), :3].cpu().numpy()
                released &= bool(np.linalg.norm(grip - final) > .10)
            stats = diagnostics[i]
            reports[i].update({"success": not stopped and inside and stable and released,
                               "inside_bin": inside, "stable_2s": stable,
                               "grippers_clear": released, "safety_stop": stopped,
                               "active_arm": case["active_arm"], "bin_xy_m": case["bin_xy_m"],
                               "initial_xyz_m": starts[i].tolist(), "final_xyz_m": final.tolist(),
                               "max_object_height_m": stats["height"],
                               "max_object_xy_displacement_m": stats["travel"],
                               "min_wrist_object_center_distance_m": stats["distance"],
                               "inferences": inferred, "policy_steps": executed,
                               "elapsed_sim_s": executed / 30, "finish_reason": reason})
            finish(i)

        windows = [deque(maxlen=21) for _ in range(n)]
        diagnostics = [{"height": float(starts[i][2]), "travel": 0.0,
                        "distance": float("inf")} for i in range(n)]
        dwell_positions = [[] for _ in range(n)]
        modes = ["running"] * n
        dwell_ticks = [0] * n
        reasons = [None] * n
        stopped = [None] * n
        executed = [0] * n
        inferred = [0] * n
        chunk = None
        steps = round(args.seconds * 30)
        packer = msgpack_numpy.Packer()
        with connect(f"ws://{args.host}:{args.port}", compression=None,
                     max_size=None, open_timeout=10) as ws:
            metadata = msgpack_numpy.unpackb(ws.recv())
            if metadata.get("batched_vla_protocol") != 1:
                raise RuntimeError("start serve_batched_policy.py; stock OpenPI server has no batch inference")
            for report in reports:
                report["server_metadata"] = {str(k): str(v) for k, v in metadata.items()}
            tick = 0
            while any(mode != "finished" for mode in modes):
                if any(mode == "running" for mode in modes) and tick < steps:
                    if tick % args.chunk_steps == 0 or chunk is None:
                        ws.send(packer.pack({"batch": observations()}))
                        response = ws.recv()
                        if isinstance(response, str):
                            raise RuntimeError(f"OpenPI server: {response}")
                        chunk = np.asarray(msgpack_numpy.unpackb(response)["actions"], dtype=np.float32)
                        if chunk.ndim != 3 or chunk.shape[0] != n or chunk.shape[2] != 14:
                            raise ValueError(f"invalid batch action shape {chunk.shape}")
                        if chunk.shape[1] < args.chunk_steps or not np.isfinite(chunk).all():
                            raise ValueError(f"invalid action chunk length/values {chunk.shape}")
                        for i in range(n):
                            if modes[i] == "running":
                                inferred[i] += 1
                    apply(chunk[:, tick % args.chunk_steps, :], modes)
                for _ in range(4):
                    step()
                for i in range(n):
                    if modes[i] == "running":
                        executed[i] += 1
                        if tick % 3 == 0:
                            snapshot(i)
                            if args.record_video:
                                write_frame(i, executed[i] / 30)
                        stopped[i] = safety(i)
                        window = windows[i]
                        early = (len(window) == window.maxlen
                                 and all(inside and clear for _, inside, clear in window)
                                 and max(np.linalg.norm(pos - window[-1][0])
                                         for pos, _, _ in window) < .012)
                        if early:
                            modes[i] = "finished"
                            outcome(i, "early_success", executed[i], inferred[i], None)
                        elif stopped[i] or executed[i] >= steps:
                            modes[i] = "dwell"
                            reasons[i] = "safety_stop" if stopped[i] else "time_limit"
                    elif modes[i] == "dwell":
                        dwell_ticks[i] += 1
                        if dwell_ticks[i] % 8 == 0:
                            dwell_positions[i].append(objects[i].data.root_pos_w[0].cpu().numpy().copy())
                        if dwell_ticks[i] >= 60:
                            modes[i] = "finished"
                            outcome(i, reasons[i], executed[i], inferred[i], stopped[i])
                tick += 1
    except BaseException as exc:
        for i in range(n):
            if i not in completed:
                finish(i, status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for writer in writers:
            if writer is not None:
                writer.release()
        sys.stdout.flush()
        sys.stderr.flush()
        # Kit shutdown after tiled camera use can hang; each invocation owns
        # exactly one simulation and exits after all episode files are written.
        os._exit(0 if len(completed) == n and all(r["status"] == "completed" for r in reports) else 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--episode-indices")
    parser.add_argument("--skip-episode-index", type=int, action="append", default=[])
    parser.add_argument("--stress-envs", type=int,
                        help="repeat source cases to stress scene capacity beyond twenty envs")
    parser.add_argument("--no-video", dest="record_video", action="store_false",
                        help="skip video encoding during capacity tests; policy cameras still render")
    parser.set_defaults(record_video=True)
    parser.add_argument("--num-envs", type=int,
                        help="expected Isaac scene size; defaults to selected episode count")
    parser.add_argument("--env-spacing", type=float, default=2.5)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--chunk-steps", type=int, default=25)
    parser.add_argument("--variants-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "vectorized")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--camera-calibration", choices=("pinned", "legacy"), default="pinned")
    parser.add_argument("--wrist-camera-z-offset-m", type=float, default=0.0)
    parser.add_argument("--wrist-pitch-deg", type=float)
    parser.add_argument("--serrated-gripper", dest="serrated_gripper", action="store_true")
    parser.add_argument("--smooth-gripper", dest="serrated_gripper", action="store_false")
    parser.set_defaults(serrated_gripper=True)
    parser.add_argument("--pad-static-friction", type=float, default=1.6)
    parser.add_argument("--pad-dynamic-friction", type=float, default=1.3)
    parser.add_argument("--object-mass-scale", type=float, default=1.0)
    parser.add_argument("--object-static-friction-scale", type=float, default=1.0)
    parser.add_argument("--object-dynamic-friction-scale", type=float, default=1.0)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.variants_manifest = args.variants_manifest.resolve()
    if args.wrist_pitch_deg is None:
        args.wrist_pitch_deg = 0.0 if args.camera_calibration == "pinned" else -27.5
    if (not 1 <= args.episodes <= len(CASE_NAMES)
            or (args.num_envs is not None and not 1 <= args.num_envs <= len(CASE_NAMES))
            or (args.stress_envs is not None and not 1 <= args.stress_envs <= 128)
            or args.seconds <= 0 or not 1 <= args.chunk_steps <= 50 or args.env_spacing < 2):
        parser.error("invalid episodes, num-envs, seconds, chunk-steps, or env-spacing")
    if not (0 < args.pad_dynamic_friction <= args.pad_static_friction <= 3):
        parser.error("pad friction must satisfy 0 < dynamic <= static <= 3")
    try:
        ObjectPhysicsTuning(args.object_mass_scale, args.object_static_friction_scale,
                            args.object_dynamic_friction_scale)
    except ValueError as exc:
        parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
