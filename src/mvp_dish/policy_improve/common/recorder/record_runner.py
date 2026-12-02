"""Recording rollout runner (pim-scenario common/recorder; shared with pim-object).

BASE (copied verbatim, then the changes below were added on top):
    /nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/jam_matched_10k_27eps_5trials/
        runner_snapshot_run_probe.py
    sha256 62a722a3cd6b68032818f5653bec8c7204d8a8385bc2f88487cc2fe666c88c0c
    (probe runner of the current sim baseline; run with PROBE_SUBSTEPS=2, PROBE_LOG=light,
     PROBE_ROBOT_USD=.../yam_xdof_crankshaft_serrated_collision_v2.usd)

Physics, reset, cameras, apply() clamp, verifier cadence and stop rules are unchanged. Added (marked "RECORDER"):
  * --record-dir: raw per-tick logs per env (raw_writer.py): state, raw + applied commands (normalised and sim
    units), object / bin / link_6 state, the 3 calibrated 640x480 camera streams at 30 Hz, full metadata.
    --no-record runs the base behaviour (for overhead comparisons).
  * --policy vla (default; batched websocket server, replans every --chunk-steps) or
    --policy py:<module|file.py>:<Class> (in-process expert, expert_api.py; no server needed).
  * --write all|success, --source RS|CaP|ALPHANIST, provenance flags (--policy-checkpoint/--policy-config/--scene-set).
  * --review-video: the base runner's composite video.mp4 (default: on only with --no-record).
  * an instrument guard: refuses to run unless the PROBE_* env matches the baseline (--allow-other-instrument).
  * --bin-guard abort|warn|off (default abort): first-frame black-bin guard (bin_guard.py -> common/bin_colour_check.py)
    on every env's tick-0 top-camera frame, before anything is recorded; a black bin exits 75 (bin_guard_abort.json)
    and record_drive.py reruns the batch. Passed envs get sim.render_check in their metadata.
Original docstring: "Glue default reset-manager scenes, batched OpenPI, and the outcome verifier."
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import time

BASE_SNAPSHOT = ("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/"
                 "jam_matched_10k_27eps_5trials/runner_snapshot_run_probe.py")
BASE_SHA256 = "62a722a3cd6b68032818f5653bec8c7204d8a8385bc2f88487cc2fe666c88c0c"
BASELINE_ENV = {"PROBE_SUBSTEPS": "2", "PROBE_LOG": "light",
                "PROBE_ROBOT_USD": "/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/"
                                   "yam_xdof_crankshaft_serrated_collision_v2.usd"}
RECORDER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RECORDER_DIR))
from paths import sanitize  # noqa: E402
from bin_guard import abort_record, first_frame_gate  # noqa: E402  (no Isaac; the shared detector is in common/)

HERE = Path(__file__).resolve().parents[5] / "src/mvp_dish/policy/vla/scripts"  # this checkout (portable)
sys.path.insert(0, str(HERE))
VLA_DIR = HERE.parent
SRC = VLA_DIR.parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
CLIENT_SRC = Path.home() / "openpi/packages/openpi-client/src"
if CLIENT_SRC.is_dir():
    sys.path.insert(0, str(CLIENT_SRC))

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
if os.environ.get("PROBE_ROBOT_USD"):  # probe-only: evaluate another gripper asset
    SERRATED_USD = Path(os.environ["PROBE_ROBOT_USD"])
    print(json.dumps({"probe_robot_usd": str(SERRATED_USD)}), flush=True)
# probe-only physics options: substeps per 1/120 s step, scene min solver position iterations,
# solve articulation contacts last (PhysX option recommended for grippers)
SUBSTEPS = int(os.environ.get("PROBE_SUBSTEPS", "1"))
DT = DT / SUBSTEPS
PHYSX_OPTS = {"min_position_iteration_count": int(os.environ.get("PROBE_MIN_POS_ITERS", "1")),
              "solve_articulation_contact_last": os.environ.get("PROBE_ART_CONTACT_LAST", "0") == "1"}
# contact logging: full = every physics step; light = once per policy tick (30 Hz); off = none
PROBE_LOG = os.environ.get("PROBE_LOG", "full")
PROBE_EVERY = 1 if PROBE_LOG == "full" else 4 * SUBSTEPS
print(json.dumps({"probe_substeps": SUBSTEPS, "probe_dt": DT, "probe_physx": PHYSX_OPTS,
                  "probe_log": PROBE_LOG}), flush=True)


def write_json(path: Path, value: dict) -> None:
    def native(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        if hasattr(item, "item"):
            return item.item()
        raise TypeError(f"cannot serialize {type(item).__name__}")

    path.write_text(json.dumps(sanitize(value), indent=2, default=native) + "\n")  # repo-relative paths


# RECORDER: provenance helpers -------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[5]  # this checkout (portable)
DEPENDENCIES = [  # files the engine imports from the (dirty) main checkout; hashed into every episode
    "src/mvp_dish/policy/vla/scripts/run_openpi_sim.py",
    "src/mvp_dish/real2sim/verifier/outcome.py", "src/mvp_dish/real2sim/verifier/vectorized.py",
    "src/mvp_dish/real2sim/verifier/task_contract.json", "src/mvp_dish/real2sim/reset_manager/core.py",
    "src/mvp_dish/real2sim/reset_manager/geometry.py", "src/mvp_dish/real2sim/reset_manager/physics_priors.json",
]


def sha256_file(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def code_provenance() -> dict:
    import subprocess

    def git(*cmd):
        return subprocess.run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True).stdout

    diff = git("diff", "HEAD")
    untracked = git("ls-files", "--others", "--exclude-standard").split()
    return {
        "yamlab_head": git("rev-parse", "HEAD").strip(),
        "git_commit": git("rev-parse", "HEAD").strip() or None,
        "git_dirty": bool(git("status", "--porcelain").strip()),
        "yamlab_branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        "yamlab_dirty": bool(diff.strip()) or bool(untracked),
        "yamlab_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "yamlab_untracked_files": len(untracked),
        "runner": str(Path(__file__).resolve()), "runner_sha256": sha256_file(__file__),
        "raw_writer_sha256": sha256_file(RECORDER_DIR / "raw_writer.py"),
        "base_snapshot": BASE_SNAPSHOT, "base_snapshot_sha256": BASE_SHA256,
        "dependency_sha256": {name: sha256_file(REPO / name) for name in DEPENDENCIES},
    }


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
                                     "video_write_s", "video_finalize_s",
                                     # RECORDER
                                     "record_capture_s", "record_finalize_s", "expert_act_s")}
    recording = args.record_dir is not None
    review_video = (not recording) if args.review_video is None else args.review_video
    policy_kind = "vla" if args.policy == "vla" else "expert"
    provenance = code_provenance()
    probe_env = {k: os.environ.get(k) for k in ("PROBE_SUBSTEPS", "PROBE_LOG", "PROBE_ROBOT_USD",
                                                 "PROBE_MIN_POS_ITERS", "PROBE_ART_CONTACT_LAST",
                                                 "PROBE_GRIPPER_EFFORT")}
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
        sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4 * SUBSTEPS,
                                                         physx=sim_utils.PhysxCfg(**PHYSX_OPTS),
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
        probes = [[] for _ in range(n)]
        probe_filters = {}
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
                pf = ([f"{env_path}/{a}/arm/{f}" for a in ("LeftArm", "RightArm")
                       for f in ("left_finger", "right_finger")] +
                      [f"{env_path}/{a}/arm/{b}" for a in ("LeftArm", "RightArm")
                       for b in ("link_6", "camera_mount", "camera_d405")] + filters)
                probe_filters[(i, entry["instance_id"])] = pf
                probes[i].append(ContactSensor(ContactSensorCfg(
                    prim_path=path, update_period=0.0, filter_prim_paths_expr=pf,
                    track_contact_points=True, max_contact_data_count_per_prim=512)))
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
            for pr in all_probes:
                pr.update(DT)
            probe_record()
            elapsed = time.perf_counter() - start
            timings["sim_s"] += elapsed
            sim_step_counts["rendered" if render else "physics_only"] += 1
            timings["sim_render_step_s" if render else "sim_physics_only_step_s"] += elapsed

        all_objects = [obj for group in objects for obj in group]
        all_sensors = [sensor for group in sensors for sensor in group]
        all_probes = [pr for group in probes for pr in group]
        probe_log = {(i, j): {"t": [], "sep": [], "force": [], "pos": [], "quat": [], "vel": [],
                               "finger_pos": [], "finger_vel": [], "deep_pt": [], "finger_quat": []}
                     for i in range(n) for j in range(len(objects[i]))}
        probe_clock = [0]
        finger_idx = {side: [robot[f"{side}_arm"].body_names.index(f) for f in ("left_finger", "right_finger")]
                      for side in ("left", "right")}
        finger_joint_idx = {side: [robot[f"{side}_arm"].joint_names.index(f) for f in ("left_finger", "right_finger")]
                            for side in ("left", "right")}
        probe_effort = []
        probe_dump = {}
        if os.environ.get("PROBE_GRIPPER_EFFORT"):
            cap = float(os.environ["PROBE_GRIPPER_EFFORT"])
            for side in ("left", "right"):
                arm = robot[f"{side}_arm"]
                arm.write_joint_effort_limit_to_sim(
                    torch.full((n, 2), cap, device=arm.device), joint_ids=finger_joint_idx[side])
                act = arm.actuators["yam_gripper"]  # keep the implicit actuator's effort estimate consistent
                act.effort_limit = torch.full_like(act.effort_limit, cap)
            print(json.dumps({"probe_gripper_effort_limit_N": cap}), flush=True)

        def probe_record() -> None:
            probe_clock[0] += 1
            if PROBE_LOG == "off" or probe_clock[0] % PROBE_EVERY != 0:
                return
            fp = torch.cat([robot[f"{s}_arm"].data.body_pos_w[:, finger_idx[s], :] for s in ("left", "right")], 1).cpu().numpy()
            fv = torch.cat([robot[f"{s}_arm"].data.body_lin_vel_w[:, finger_idx[s], :] for s in ("left", "right")], 1).cpu().numpy()
            fe = torch.cat([robot[f"{s}_arm"].data.applied_torque[:, finger_joint_idx[s]] for s in ("left", "right")], 1).cpu().numpy()
            fq = torch.cat([robot[f"{s}_arm"].data.body_quat_w[:, finger_idx[s], :] for s in ("left", "right")], 1).cpu().numpy()
            probe_effort.append(fe)
            for i in range(n):
                for j, pr in enumerate(probes[i]):
                    forces, _pts, _nrm, seps, counts, starts = pr.contact_physx_view.get_contact_data(dt=DT)
                    forces = forces.reshape(-1).cpu().numpy(); seps = seps.reshape(-1).cpu().numpy()
                    counts = counts.reshape(-1).cpu().numpy(); starts = starts.reshape(-1).cpu().numpy()
                    nf = len(counts)
                    sep = np.full(nf, np.nan, np.float32); frc = np.zeros(nf, np.float32)
                    dpt = np.full((nf, 6), np.nan, np.float32)  # deepest contact point + normal (world)
                    pts_np = nrm_np = None
                    for f in range(nf):
                        c, s0 = int(counts[f]), int(starts[f])
                        # pim-scenario fix (logging only): PhysX can report a count whose slice falls outside the
                        # returned buffer; the snapshot then crashed on .min() of an empty slice (rs_vla_v1 obj4_b0)
                        if c > 0 and seps[s0:s0+c].size and forces[s0:s0+c].size:
                            sep[f] = seps[s0:s0+c].min(); frc[f] = np.abs(forces[s0:s0+c]).max()
                            if f < 4 and sep[f] < -0.001:
                                if pts_np is None:
                                    pts_np = _pts.reshape(-1, 3).cpu().numpy(); nrm_np = _nrm.reshape(-1, 3).cpu().numpy()
                                k = s0 + int(np.argmin(seps[s0:s0+c]))
                                dpt[f] = np.concatenate([pts_np[k] - origins[i], nrm_np[k]])
                    obj = objects[i][j]; L = probe_log[(i, j)]
                    # full contact dump while the object hangs on a finger the gripper is not squeezing
                    z_obj = float(obj.data.root_pos_w[0, 2]) - float(origins[i][2])
                    for f in range(4):
                        c, s0 = int(counts[f]), int(starts[f])
                        arm_eff = np.abs(fe[i, 0:2] if f < 2 else fe[i, 2:4]).max()
                        others_touch = any(int(counts[g]) > 0 for g in range(10, nf))
                        if (c > 0 and z_obj > 0.7517 + 0.03 and arm_eff < 3.0 and not others_touch
                                and (PROBE_EVERY > 1 or probe_clock[0] % 6 == 0)):
                            if pts_np is None:
                                pts_np = _pts.reshape(-1, 3).cpu().numpy(); nrm_np = _nrm.reshape(-1, 3).cpu().numpy()
                            D = probe_dump.setdefault((i, j), [])
                            for kk in range(s0, s0 + c):
                                D.append([probe_clock[0], f, *(pts_np[kk] - origins[i]), *nrm_np[kk], seps[kk], forces[kk]])
                    L["t"].append(probe_clock[0] * DT); L["sep"].append(sep); L["force"].append(frc)
                    L["deep_pt"].append(dpt); L["finger_quat"].append(fq[i])
                    L["pos"].append(obj.data.root_pos_w[0].cpu().numpy() - origins[i])
                    L["quat"].append(obj.data.root_quat_w[0].cpu().numpy())
                    L["vel"].append(obj.data.root_lin_vel_w[0].cpu().numpy())
                    L["finger_pos"].append(fp[i] - origins[i]); L["finger_vel"].append(fv[i])

        for settle_step in range(60 * SUBSTEPS):
            step(render=settle_step == 60 * SUBSTEPS - 1)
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

        # RECORDER: first-frame black-bin guard (bin_guard.py; detector common/bin_colour_check.py) ---------------
        # The last settle step rendered the tick-0 view and nothing steps or renders before tick 0, so these are the
        # (calibrated, RGB) top frames the policy sees and the recorder would write as frame 0. It runs before the
        # review videos, the BatchRecorder (raw/ staging dirs, episodes.jsonl), the policy connection and
        # --save-first-frames, so an abort leaves no episode anywhere; only this batch's own output dir has files.
        guard_cams = [dict(camera_config["top"]) if camera_config is not None else
                      {"pos": list(PINNED_TOP_POS_W), "rot_wxyz": list(PINNED_TOP_ROT_OPENGL),
                       "convention": "opengl", "K": intrinsics["top_camera"][i].tolist()} for i in range(n)]
        guard_frames = None
        if args.bin_guard != "off":
            top0 = robot["top_camera"].data.output["rgb"][..., :3].cpu().numpy()
            guard_frames = [calibrated_rgb(top0[i], "top_camera", i) for i in range(n)]
        guard = first_frame_gate(guard_frames, [scenes[i] for i in range(n)], guard_cams, args.bin_guard,
                                 channel_order="rgb")
        for line in guard["lines"]:
            print(line, flush=True)
        if guard["abort"]:
            write_json(output / "bin_guard_abort.json", abort_record(guard, [scenes[i] for i in range(n)], {
                "device": args.device, "output_dir": str(output), "record_dir": str(args.record_dir),
                "scenes_file": str(args.scenes_file) if args.scenes_file else None,
                "process_wall_s": time.perf_counter() - wall_start}))
            sys.stderr.flush()
            os._exit(guard["exit_code"])  # like the runner's other exits: no Kit shutdown; nothing to release yet
        render_checks = guard["render_checks"]

        def robot_state() -> "np.ndarray":
            # RECORDER: the base observations() state code, factored out unchanged
            state = np.zeros((n, 14), dtype=np.float32)
            for side, offset in (("left", 0), ("right", 7)):
                arm = robot[f"{side}_arm"]
                q = arm.data.joint_pos.cpu().numpy()
                for joint in range(6):
                    state[:, offset+joint] = q[:, arm.joint_names.index(f"joint{joint+1}")]
                state[:, offset+6] = np.clip(
                    q[:, arm.joint_names.index("left_finger")] / OPEN, 0, 1)
            return state

        def observations() -> list[dict]:
            state = robot_state()
            images = {sensor: robot[sensor].data.output["rgb"].cpu().numpy()[:, :, :, :3]
                      for sensor in source_names}
            return [{"state": state[i].copy(), "prompt": PROMPT,
                     "top_camera-images-rgb": calibrated_rgb(images["top_camera"][i], "top_camera", i),
                     "left_camera-images-rgb": calibrated_rgb(images["left_wrist_camera"][i], "left_wrist_camera", i),
                     "right_camera-images-rgb": calibrated_rgb(images["right_wrist_camera"][i], "right_wrist_camera", i)}
                    for i in range(n)]

        running = [True] * n
        def apply(actions) -> dict:
            # RECORDER: unchanged except that the per-arm target tensors are returned
            applied = {}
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
                applied[side] = target
            return applied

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

        for i in range(n if review_video else 0):  # RECORDER: composite review video is optional
            video = output / f"episode_{i:02d}" / "video.mp4"
            video_fps = 30 / args.chunk_steps if args.render_mode == "sparse" else 10
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     video_fps, (640, 720))
            if not writer.isOpened():
                raise RuntimeError(f"cannot open {video}")
            writers.append(writer)

        # RECORDER: per-tick capture -----------------------------------------------------------------------
        from raw_writer import BatchRecorder, VERIFIER_CODES
        joint_names = list(robot["left_arm"].joint_names)
        if list(robot["right_arm"].joint_names) != joint_names:
            raise RuntimeError("left/right arm joint orders differ")
        jidx = [joint_names.index(f"joint{k+1}") for k in range(6)]
        fidx = [joint_names.index("left_finger"), joint_names.index("right_finger")]
        link6_idx = {s: robot[f"{s}_arm"].body_names.index("link_6") for s in ("left", "right")}
        origins_t = torch.as_tensor(origins, device=robot["left_arm"].device, dtype=torch.float32)
        arm_base = np.stack([robot[f"{s}_arm"].data.root_pos_w.cpu().numpy() for s in ("left", "right")], 1) \
            - origins[:, None, :]
        obj_slices, start_row = [], 0
        for group in objects:
            obj_slices.append(slice(start_row, start_row + len(group)))
            start_row += len(group)

        def bin_pose(i: int) -> dict:
            entry = scenes[i]["bin"]
            yaw = float(entry.get("yaw_rad", 0.0))
            return {"asset_id": entry.get("asset_id"), "pos": np.asarray(entry["position_m"], np.float64),
                    "quat": np.array([math.cos(yaw/2), 0.0, 0.0, math.sin(yaw/2)]), "yaw": yaw,
                    "local_bounds_m": entry.get("local_bounds_m"), "opening": entry.get("opening")}

        bins = [bin_pose(i) for i in range(n)]

        def privileged(tick: int) -> dict:
            """Sim state at the start of the tick (one GPU->CPU copy per tensor family)."""
            arms = [robot["left_arm"], robot["right_arm"]]
            q = torch.stack([a.data.joint_pos for a in arms], 1).cpu().numpy()
            qd = torch.stack([a.data.joint_vel for a in arms], 1).cpu().numpy()
            l6 = torch.stack([a.data.body_pose_w[:, link6_idx[s]] for a, s in zip(arms, ("left", "right"))], 1)
            l6 = torch.cat([l6[..., :3] - origins_t[:, None, :], l6[..., 3:]], -1).cpu().numpy()
            rs = (torch.cat([obj.data.root_state_w for obj in all_objects]).cpu().numpy()
                  if all_objects else np.zeros((0, 13), np.float32))
            objs = []
            for i in range(n):
                block = rs[obj_slices[i]]
                objs.append({"ids": [e["instance_id"] for e in scenes[i]["objects"]],
                             "assets": [e["asset_id"] for e in scenes[i]["objects"]],
                             "pos": (block[:, :3] - origins[i]).astype(np.float32), "quat": block[:, 3:7],
                             "lin_vel": block[:, 7:10], "ang_vel": block[:, 10:13]})
            return {"tick": tick, "t": tick / 30, "running": np.asarray(running, bool), "joint_pos": q,
                    "joint_vel": qd, "link6_pose": l6, "objects": objs, "bins": bins,
                    "verdict": list(latest_verdicts)}

        def camera_frames(ids: list[int], batch_obs=None) -> dict[int, dict]:
            if batch_obs is not None:  # reuse the policy observation of this tick (same sim state)
                return {i: {cam: batch_obs[i][f"{cam}-images-rgb"] for cam in ("top_camera", "left_camera",
                                                                                 "right_camera")} for i in ids}
            index = torch.as_tensor(ids, device=robot["left_arm"].device)
            images = {sensor: robot[sensor].data.output["rgb"][index][..., :3].cpu().numpy()
                      for sensor in source_names}
            return {i: {source_names[sensor]: calibrated_rgb(images[sensor][k], sensor, i)
                        for sensor in source_names} for k, i in enumerate(ids)}

        recorder = BatchRecorder(args.record_dir, n, write=args.write) if recording else None
        episode_ids = [None] * n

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
        expert = None
        # RECORDER: the VLA connects to the batched server; an in-process expert needs no connection
        connection = (connect(f"ws://{args.host}:{args.port}", compression=None, max_size=None, open_timeout=10)
                      if policy_kind == "vla" else contextlib.nullcontext(None))
        with connection as ws:
            if policy_kind == "vla":
                metadata = msgpack_numpy.unpackb(ws.recv())
                if metadata.get("batched_vla_protocol") != 1:
                    raise RuntimeError("serve_batched_policy.py is required")
                if metadata.get("batch_plan_protocol") != 1:
                    raise RuntimeError("Restart the updated serve_batched_policy.py for adaptive batching")
                policy_identity = {"kind": "vla", "server": f"ws://{args.host}:{args.port} serve_batched_policy.py",
                                   "checkpoint": args.policy_checkpoint, "config": args.policy_config,
                                   "chunk_steps": args.chunk_steps,
                                   "server_metadata": {str(k): str(v) for k, v in metadata.items()}}
            else:
                from expert_api import load_expert, module_file
                expert = load_expert(args.policy, args.expert_args)
                metadata = {"expert": args.policy}
                limits = np.stack([robot[f"{s}_arm"].data.joint_pos_limits.cpu().numpy()
                                   for s in ("left", "right")], 1)
                expert.reset([scenes[i] for i in range(n)], {
                    "num_envs": n, "dt": 1 / 30, "physics_dt": DT, "env_origins": origins,
                    "joint_names": joint_names, "finger_open_m": OPEN, "joint_limits": limits,
                    "initial_state": robot_state(), "time_limits_s": np.asarray(time_limits_s),
                    "arm_base_pos": arm_base, "camera_config": camera_config})
                mfile = module_file(args.policy)
                policy_identity = {"kind": "expert", "spec": args.policy, "module_file": mfile,
                                   "module_sha256": sha256_file(mfile) if mfile else None,
                                   "expert_args": args.expert_args, **expert.describe()}
            chunk = None
            chunk_index = -1
            for tick in range(steps):
                if not any(running):
                    break
                batch_obs = None
                new_chunk = False
                snap = None
                state_now = None
                if policy_kind == "vla":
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
                        new_chunk = True
                        chunk_index += 1
                    raw = chunk[:, tick % args.chunk_steps, :]
                else:
                    if tick == 0 and args.save_first_frames:
                        batch_obs = observations()
                        for i in range(n):
                            for key in ("top_camera", "left_camera", "right_camera"):
                                cv2.imwrite(str(output / f"episode_{i:02d}" / f"first_{key}.png"),
                                            cv2.cvtColor(batch_obs[i][f"{key}-images-rgb"], cv2.COLOR_RGB2BGR))
                    act_started = time.perf_counter()
                    snap = privileged(tick)
                    state_now = robot_state()
                    raw = np.asarray(expert.act(tick, state_now.copy(), snap), dtype=np.float32)
                    timings["expert_act_s"] += time.perf_counter() - act_started
                    live = np.asarray(running, bool)
                    if raw.shape != (n, 14) or not np.isfinite(raw[live]).all():
                        raise ValueError(f"expert returned {raw.shape} / non-finite targets")
                    for i in range(n):
                        if running[i]:
                            inferences[i] += 1
                applied = apply(raw)
                active_before = running.copy()
                if recording:  # RECORDER: sim state is unchanged by apply(); capture before physics
                    rec_started = time.perf_counter()
                    ids = [i for i in range(n) if active_before[i]]
                    if tick == 0:
                        for i in range(n):
                            episode_ids[i] = recorder.start(i, {
                                "obj_ids": np.array([e["instance_id"] for e in scenes[i]["objects"]]),
                                "obj_assets": np.array([e["asset_id"] for e in scenes[i]["objects"]]),
                                "bin_pos": bins[i]["pos"], "bin_quat": bins[i]["quat"],
                                "bin_yaw": np.float64(bins[i]["yaw"]), "bin_asset": np.array(str(bins[i]["asset_id"])),
                                "env_origin": np.asarray(origins[i], np.float64),
                                "arm_base_pos": np.asarray(arm_base[i], np.float64),
                                "joint_names": np.array(joint_names)})
                    if snap is None:
                        snap = privileged(tick)
                    if state_now is None:
                        state_now = robot_state()
                    frames = camera_frames(ids, batch_obs)
                    target = np.stack([applied["left"].cpu().numpy(), applied["right"].cpu().numpy()], 1)
                    wall_now = time.time()
                    for i in ids:
                        g_raw = raw[i, [6, 13]].astype(np.float32)
                        g_raw_m = (OPEN * np.clip(g_raw, 0, 1)).astype(np.float32)
                        j_app = target[i][:, jidx]
                        f_app = target[i][:, fidx]
                        g_app = np.clip(f_app[:, 0] / OPEN, 0, 1).astype(np.float32)
                        act_app = np.concatenate([j_app[0], g_app[:1], j_app[1], g_app[1:]]).astype(np.float32)
                        clamped = np.concatenate([
                            np.abs(j_app[0] - raw[i, 0:6]) > 1e-5, [abs(f_app[0, 0] - g_raw_m[0]) > 1e-5],
                            np.abs(j_app[1] - raw[i, 7:13]) > 1e-5, [abs(f_app[1, 0] - g_raw_m[1]) > 1e-5]])
                        o = snap["objects"][i]
                        recorder.capture(i, frames[i], {
                            "t_sim": np.float64(tick / 30), "wall_time": np.float64(wall_now),
                            "state": state_now[i].copy(), "joint_pos": snap["joint_pos"][i],
                            "joint_vel": snap["joint_vel"][i], "finger_pos_m": snap["joint_pos"][i][:, fidx],
                            "action_raw": raw[i].astype(np.float32).copy(),
                            "joint_target_applied": j_app.astype(np.float32),
                            "gripper_cmd_raw_norm": g_raw, "gripper_cmd_raw_m": g_raw_m,
                            "gripper_cmd_applied_m": f_app.astype(np.float32), "gripper_cmd_applied_norm": g_app,
                            "action_applied": act_app, "target_applied_full": target[i].astype(np.float32),
                            "clamped": clamped.astype(bool), "inference": np.bool_(new_chunk),
                            "chunk_index": np.int32(chunk_index if policy_kind == "vla" else -1),
                            "chunk_step": np.int32(tick % args.chunk_steps if policy_kind == "vla" else -1),
                            "link6_pose": snap["link6_pose"][i], "obj_pos": o["pos"], "obj_quat": o["quat"],
                            "obj_lin_vel": o["lin_vel"], "obj_ang_vel": o["ang_vel"],
                            "verifier_status": np.int8(-1)})
                    timings["record_capture_s"] += time.perf_counter() - rec_started
                deadline_now = any(active_before[i] and tick + 1 == step_limits[i]
                                   for i in range(n))
                chunk_end = ((tick + 1) % args.chunk_steps == 0 or
                             tick == steps - 1 or deadline_now)
                video_now = chunk_end if args.render_mode == "sparse" else tick % 3 == 0
                for physics_step in range(4 * SUBSTEPS):
                    step(render=((args.render_mode == "dense" and physics_step % SUBSTEPS == SUBSTEPS - 1) or
                                 (chunk_end and physics_step == 4 * SUBSTEPS - 1)))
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
                        if recording:
                            recorder.set_last(i, "verifier_status",
                                              np.int8(VERIFIER_CODES.get(latest_verdicts[i]["status"], 3)))
                        if latest_verdicts[i]["status"] == "pass":
                            running[i] = False
                            stop_reasons[i] = "verifier_pass"
                    if reached_limit and running[i]:
                        running[i] = False
                        stop_reasons[i] = "time_limit"
                    if review_video and (video_now or reached_limit):
                        write_frame(i, policy_steps[i]/30)
                        video_frames[i] += 1
                    if recording and not running[i]:
                        recorder.finish(i)
                if tick % 30 == 0:
                    print(json.dumps({"sim_s": round((tick+1)/30, 2),
                                      "active": sum(running)}), flush=True)

        evidence = {}
        reports = {}
        for i in range(n):
            evidence[i] = latest_evidence[i]
            write_json(output / f"episode_{i:02d}" / "evidence.json", evidence[i])
            np.savez_compressed(
                output / f"episode_{i:02d}" / "probe_contacts.npz",
                filters=np.array([str(x) for x in ("LeftArm/left_finger", "LeftArm/right_finger",
                                                   "RightArm/left_finger", "RightArm/right_finger")]),
                finger_effort=np.asarray(probe_effort)[:, i] if probe_effort else np.zeros(0),
                **{f"{scenes[i]['objects'][j]['instance_id']}__hang_contacts":
                   np.asarray(probe_dump.get((i, j), np.zeros((0, 10))), np.float32)
                   for j in range(len(objects[i]))},
                **{f"{scenes[i]['objects'][j]['instance_id']}__{k}": np.asarray(v)
                   for j in range(len(objects[i])) for k, v in probe_log[(i, j)].items()},
                **{f"{scenes[i]['objects'][j]['instance_id']}__filter_paths":
                   np.array(probe_filters[(i, scenes[i]['objects'][j]['instance_id'])])
                   for j in range(len(objects[i]))})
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
                          "video": str(output / f"episode_{i:02d}" / "video.mp4") if review_video else None,
                          "raw_episode": f"episode_{episode_ids[i]}" if recording else None}

        verified = timed("verifier_s", verify_episode_batch, scenes, evidence,
                         contract=task_contract)
        evaluation_wall_s = time.perf_counter() - wall_start
        index_lines = []
        for i in range(n):
            reports[i]["verifier"] = verified.results[i]
            if review_video:
                finalize_started = time.perf_counter()
                writers[i].release()
                writers[i] = None
                make_browser_video(output / f"episode_{i:02d}" / "video.mp4")
                timings["video_finalize_s"] += time.perf_counter() - finalize_started
            if recording:  # RECORDER: write (or discard) the raw episode
                status = verified.results[i]["status"]
                finish = reports[i]["finish_reason"]
                src = scenes[i].get("source") or {}
                pim = src.get("pim_scenario") or {}
                sim_block = {
                    "source": args.source or ("RS" if policy_kind == "vla" else "CaP"),
                    "scene_set": args.scene_set, "scene_id": src.get("scene_id"),
                    "base_scene": pim.get("base_scene", src.get("base_scene")),
                    "seed": pim.get("seed", scenes[i].get("seed")), "tier": pim.get("tier"),
                    "repeat": src.get("repeat"), "real_episode_id": src.get("episode_id"),
                    "verifier_status": status, "verifier": verified.results[i],
                    "finish_reason": finish, "elapsed_s": policy_steps[i] / 30,
                    "time_limit_s": time_limits_s[i],
                    "time_to_pass_s": policy_steps[i] / 30 if finish == "verifier_pass" else None,
                    "policy": policy_identity, "code": provenance, "probe_env": probe_env,
                    "physics": {"physics_dt": DT, "substeps_per_tick": 4 * SUBSTEPS, "control_hz": 30,
                                "physx": PHYSX_OPTS, "robot_usd": str(SERRATED_USD),
                                "pad_friction": list(args.pad_friction), "render_mode": args.render_mode},
                    "batch": {"output_dir": str(output), "env_index": i, "num_envs": n,
                              "scenes_file": str(args.scenes_file) if args.scenes_file else None,
                              "result_json": str(output / f"episode_{i:02d}" / "result.json"),
                              "probe_contacts": str(output / f"episode_{i:02d}" / "probe_contacts.npz")},
                    "settle_drift_m": settle_drift.get(i), "write_policy": args.write,
                    "scene": scenes[i], "camera_config": camera_config, "initial_joints": initial_joints,
                    "render_check": render_checks[i],  # RECORDER: first-frame black-bin guard verdict
                    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                line = recorder.finalize(i, {
                    "metadata": {"id": episode_ids[i], "task_name": PROMPT, "env_loop_frequency": 30.0,
                                 "sim": sim_block},
                    "index": {k: sim_block[k] for k in ("source", "scene_set", "scene_id", "base_scene", "seed",
                                                        "tier", "repeat", "verifier_status", "finish_reason",
                                                        "elapsed_s", "time_to_pass_s")} |
                             {"batch_dir": str(output), "env_index": i,
                              "policy": policy_identity.get("checkpoint") or policy_identity.get("spec")},
                }, kept=status == "pass")
                index_lines.append(line)
            write_json(output / f"episode_{i:02d}" / "result.json", reports[i])
            print(json.dumps({"episode": i, "verifier": verified.results[i]["status"],
                              "reason": reports[i]["finish_reason"],
                              "raw": reports[i]["raw_episode"]}), flush=True)
        if recording:
            timings["record_finalize_s"] = recorder.timing["finalize_s"]
        exclusive = (timings["reset_generation_s"] + timings["reset_scene_s"] +
                     timings["verifier_s"] + timings["policy_roundtrip_s"] +
                     timings["sim_s"] - reset_sim_overlap_s +
                     timings["video_write_s"] + timings["record_capture_s"] + timings["expert_act_s"])
        ticks_run = max(policy_steps)
        env_sim_s = sum(policy_steps) / 30
        write_json(output / "summary_result.json", {
            "verifier_counts": {status: sum(r["status"] == status for r in verified.results.values())
                                for status in ("pass", "fail", "unknown", "error")},
            "policy_batch_plan": policy_batch_plan,
            "sim_step_counts": sim_step_counts,
            "timings_s": {**timings, "reset_sim_overlap_s": reset_sim_overlap_s,
                          "policy_overhead_s": timings["policy_roundtrip_s"] - timings["policy_inference_s"],
                          "evaluation_wall_s": evaluation_wall_s,
                          "other_s": evaluation_wall_s - exclusive,
                          "process_wall_s": time.perf_counter() - wall_start},
            # RECORDER: throughput (loop = sim loop wall excluding reset/scene build)
            "throughput": {"ticks": ticks_run, "env_sim_s": env_sim_s,
                           "loop_wall_s": evaluation_wall_s - timings["reset_scene_s"] - timings["reset_generation_s"],
                           "loop_wall_per_tick_s": (evaluation_wall_s - timings["reset_scene_s"]) / max(ticks_run, 1),
                           "loop_wall_per_env_sim_s": (evaluation_wall_s - timings["reset_scene_s"]) / max(env_sim_s, 1e-9),
                           "record_capture_per_tick_s": timings["record_capture_s"] / max(ticks_run, 1)},
            "recording": {"record_dir": str(args.record_dir) if recording else None, "write": args.write,
                          "episodes": index_lines, "review_video": review_video, "policy": policy_identity},
            "verifier_status_codes": verified.status_codes.tolist(),
            "videos": [str(output / f"episode_{i:02d}" / "video.mp4") for i in range(n)] if review_video else [],
        })
        os._exit(0)
    except BaseException as exc:
        traceback.print_exc()
        write_json(output / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        for writer in writers:
            if writer is not None:
                writer.release()
        if "recorder" in locals() and recorder is not None:  # RECORDER: drop partial episodes
            recorder.abort()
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
    rec = parser.add_argument_group("recorder (common/recorder)")
    rec.add_argument("--record-dir", type=Path,
                     help="raw episode root (<dir>/raw/episode_<uuid>/, <dir>/episodes.jsonl); required unless --no-record")
    rec.add_argument("--no-record", action="store_true", help="base runner behaviour, nothing recorded")
    rec.add_argument("--write", choices=("all", "success"), default="all",
                     help="write every episode (kept = verifier pass) or only verifier passes")
    rec.add_argument("--policy", default="vla",
                     help="'vla' (batched websocket server) or 'py:<module|/path/file.py>:<Class>' (expert_api.py)")
    rec.add_argument("--expert-args", help="JSON kwargs for the expert class")
    rec.add_argument("--source", choices=("RS", "CaP", "ALPHANIST"),
                     help="default: RS for vla, CaP for experts; ALPHANIST for alphanist expert episodes")
    rec.add_argument("--scene-set", help="scene-set name recorded in metadata")
    rec.add_argument("--policy-checkpoint", help="checkpoint dir the server loaded (metadata only)")
    rec.add_argument("--policy-config", help="openpi config name the server loaded (metadata only)")
    rec.add_argument("--review-video", action=argparse.BooleanOptionalAction, default=None,
                     help="base runner composite video.mp4 per env (default: only with --no-record)")
    rec.add_argument("--allow-other-instrument", action="store_true",
                     help="run although PROBE_* env differs from the baseline instrument")
    rec.add_argument("--bin-guard", choices=("abort", "warn", "off"), default="abort",
                     help="first-frame black-bin guard (bin_guard.py): abort = exit 75 before anything is recorded "
                          "if any env's bin renders black (default); warn = log it and record anyway; off = skip")
    return parser


def replace_wrist_camera_body(stage, env_path: str, wrist: dict) -> None:
    """Visual-only: hide the stock D405 body and add the real D405 + bracket mesh at the camera pose.

    The stock body sits where the real crank_4310 bracket places the lens and can block the wrist
    view; no collision, mass or contact is added.
    """
    import numpy as np
    from pxr import Gf, UsdGeom, UsdShade, Vt, Sdf

    data = Path(wrist["bracket_stl"]).read_bytes()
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
    # RECORDER: argument and instrument checks
    if args.no_record:
        args.record_dir = None
    elif args.record_dir is None:
        parser.error("--record-dir is required (or --no-record)")
    if args.policy != "vla" and not args.policy.startswith("py:"):
        parser.error("--policy must be 'vla' or 'py:<module>:<Class>'")
    mismatch = {k: os.environ.get(k) for k, v in BASELINE_ENV.items() if os.environ.get(k) != v}
    if mismatch and not args.allow_other_instrument:
        parser.error(f"PROBE env differs from the baseline instrument {BASELINE_ENV}: {mismatch}")
    run(args)


if __name__ == "__main__":
    main()
