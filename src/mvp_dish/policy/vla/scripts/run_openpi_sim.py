"""Evaluate the served YAM OpenPI checkpoint in single-dish Isaac scenes.

The parent process launches one Isaac process per episode so every reset starts
from a fresh stage. Time limits refer to simulated task time, not model latency.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from object_physics import ObjectPhysicsTuning, apply_physics_override, tuned_variant

HERE = Path(__file__).resolve().parent
VLA_DIR = HERE.parent
ROOT = VLA_DIR.parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from mvp_dish import paths  # noqa: E402  (YAMLAB_ASSETS / YAMLAB_OUTPUT / YAMLAB_DATA; unset = NFS)

VLA_ASSETS = paths.assets("mvp_dish/vla")
REAL2SIM = ROOT / "real2sim"
REAL2SIM_ASSETS = paths.assets("mvp_dish/real2sim")
DEFAULT_MANIFEST = VLA_ASSETS / "textured_variants/manifest.json"
OUTPUT_ROOT = paths.output("mvp_dish/vla")
DEFAULT_OUTPUT = OUTPUT_ROOT / "runs_by_episode"
EVAL_VERSION = 14
SERRATED_USD = VLA_ASSETS / "yam_xdof_crankshaft_serrated.usd"
DATASET = paths.data("1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin")
PROMPT = "place the mixed dishes into the plastic bin"
CASE_NAMES = (
    "yellow_flower_bowl", "blue_floral_small_bowl", "pale_yellow_mug",
    "olive_translucent_cup", "white_round_bowl", "ivory_small_bowl",
    "cream_deep_dish", "blue_ornate_saucer", "black_glaze_bowl",
    "gold_glaze_bowl", "cream_blue_round_plate", "fruit_graphic_plate",
    "orange_square_dish", "red_lettered_plate", "rose_handle_mug",
    "sky_blue_plate", "speckled_cream_plate", "taupe_tumbler",
    "turquoise_dot_plate", "white_square_platter",
)
DT = 1 / 120
OPEN = -0.0475
# lab42 ca5e559b, yam_crank_4310{,_realsense}.yaml. Camera quaternions
# in those files are optical (+X right, +Y down, +Z forward); Isaac expects
# OpenGL (+X right, +Y up, -Z forward), hence the 180-degree local X rotation.
# The station URDF's flange is Rz(180 deg) relative to YAMLab's link_6 at
# zero joints. The exact URDF camera translation intersects the existing sim
# gripper visual; keep the verified clear mount translation below while using
# the pinned optical rotation. Revisit this once the robot mesh is reconciled.
PINNED_TOP_POS_W = (0.0865, 0.0, 1.714)
PINNED_TOP_ROT_OPENGL = (0.68301276, 0.18301274, -0.18301272, -0.68301262)
PINNED_WRIST_POS_LINK6 = (-0.0017, 0.069638, 0.073063)
PINNED_WRIST_ROT_OPENGL = (0.0, 0.0, 0.906307, 0.422621)
# Approximate centers measured from the source top-camera reset frames. The
# earlier IK recipes used a convenient common bin pose, not the source pose.
BIN_CENTER_PX = {
    "source_bin_01": (400, 180),
    "source_bin_02": (325, 240),
    "source_bin_03": (370, 153),
    "source_bin_04": (375, 180),
    "source_bin_05": (145, 252),
}


def top_pixel_to_world(uv: tuple[int, int] | list[int]) -> list[float]:
    """Approximate table-plane projection calibrated from the simulated top view."""
    u, v = uv
    return [.77 - (v - 180) / 370, -(u - 315) / 393]


def clear_bin_overlap(object_xy: list[float], bin_xy: list[float],
                      outer_dimensions: list[float], radius: float,
                      margin: float = .02) -> list[float]:
    """Move an approximately circular reset object outside the bin's outer box."""
    import math

    half = [float(outer_dimensions[i]) / 2 for i in range(2)]
    closest = [min(max(object_xy[i], bin_xy[i] - half[i]), bin_xy[i] + half[i])
               for i in range(2)]
    delta = [object_xy[i] - closest[i] for i in range(2)]
    distance = math.hypot(*delta)
    needed = radius + margin
    if distance >= needed:
        return list(object_xy)
    if distance < 1e-8:
        raise ValueError("object center is inside the bin outer box; reset needs manual placement")
    return [object_xy[i] + delta[i] * (needed - distance) / distance for i in range(2)]


def load_variants(manifest_path: Path) -> list[dict]:
    data = json.loads(manifest_path.read_text())
    if "variants" in data:
        for variant in data["variants"]:
            for key in ("variant_usd", "texture_file"):
                path = Path(variant[key])
                if not path.is_file() and path.is_relative_to(VLA_DIR / "assets"):
                    relocated = VLA_ASSETS / path.relative_to(VLA_DIR / "assets")
                    if relocated.is_file():
                        variant[key] = str(relocated)
        return data["variants"]
    if "assets" not in data:
        raise ValueError(f"expected variants or assets in {manifest_path}")

    def asset_path(value: str) -> str:
        path = Path(value)
        if path.is_absolute():
            return str(path)
        local = manifest_path.parent / path
        return str((local if local.exists() else REAL2SIM_ASSETS / path).resolve())

    return [{"asset": asset["name"], "variant_index": 0,
             "variant_usd": asset_path(asset["usd"]),
             "texture_file": asset_path(asset["texture"]),
             "diameter_scale": 1.0, "height_scale": 1.0,
             "mass_kg": asset["initial_mass_kg"],
             "static_friction": asset["initial_physics_material"]["static_friction"],
             "dynamic_friction": asset["initial_physics_material"]["dynamic_friction"]}
            for asset in data["assets"]]


def cases(manifest_path: Path, tuning: ObjectPhysicsTuning | None = None) -> list[dict]:
    registry = json.loads((REAL2SIM_ASSETS / "objects/real2sim/registry.json").read_text())["assets"]
    bins = json.loads((VLA_ASSETS / "source_bin_registry.json").read_text())["assets"]
    variants = load_variants(manifest_path)
    by_name = {x["name"]: x for x in registry}
    by_episode = {x["episode_id"]: x for x in bins}
    by_variant = {x["asset"]: x for x in variants if x["variant_index"] == 0}
    # Fixed, documented case order; one source-matched dish and bin per episode.
    result = []
    for i, name in enumerate(CASE_NAMES):
        obj = by_name[name]
        bin_record = dict(by_episode[obj["episode_id"]])
        bin_record["usd"] = str(VLA_ASSETS / bin_record["usd"])
        variant = tuned_variant(by_variant[name], tuning or ObjectPhysicsTuning())
        radius = max(abs(c) for p in obj["bounds_m"] for c in p[:2]) * variant["diameter_scale"]
        if radius + .015 >= min(bin_record["outer_dimensions_m"][:2]) / 2:
            raise ValueError(f"{name} does not fit source bin with 15 mm clearance")
        bin_xy = top_pixel_to_world(BIN_CENTER_PX[bin_record["id"]])
        nominal_xy = top_pixel_to_world(obj["crop_center_px"])
        object_xy = clear_bin_overlap(nominal_xy, bin_xy,
                                      bin_record["outer_dimensions_m"], radius)
        arm = "left" if object_xy[1] >= 0 else "right"
        result.append({"index": i, "asset": name, "object": obj, "bin": bin_record,
                       "variant": variant, "radius_m": radius,
                       "physics_tuning": tuning.as_dict() if tuning and tuning.enabled else None,
                       "object_xy_m": object_xy, "object_xy_nominal_m": nominal_xy,
                       "bin_xy_m": bin_xy,
                       "active_arm": arm})
    return result


def to_finger(value: float) -> float:
    """Real YAM gripper: 1=open, 0=closed; Isaac slide: -.0475=open, 0=closed."""
    return OPEN * min(1.0, max(0.0, float(value)))


def from_finger(value: float) -> float:
    return min(1.0, max(0.0, float(value) / OPEN))


def pitch_camera_quaternion(quaternion: tuple[float, ...], pitch_deg: float) -> tuple[float, ...]:
    """Rotate the OpenGL camera about its local image-right axis."""
    w, x, y, z = quaternion
    c, s = math.cos(math.radians(pitch_deg) / 2), math.sin(math.radians(pitch_deg) / 2)
    return (w*c - x*s, w*s + x*c, y*c + z*s, z*c - y*s)


def make_browser_video(path: Path) -> None:
    """Convert OpenCV's mp4v output to widely playable H.264 MP4."""
    converted = path.with_name(path.stem + ".h264.tmp.mp4")
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(converted)],
                       check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(converted),
                        "-f", "null", "-"], check=True)
        converted.replace(path)
    finally:
        converted.unlink(missing_ok=True)


def episode_dir(output_dir: Path, case: dict) -> Path:
    return output_dir / f"episode_{case['index']:02d}"


def write_asset_info(directory: Path, case: dict, manifest_path: Path) -> None:
    info = {"asset": case["asset"], "source_episode": case["object"]["episode_id"],
            "manifest": str(manifest_path), "object": case["object"],
            "bin": case["bin"], "variant": case["variant"],
            "object_xy_m": case["object_xy_m"], "bin_xy_m": case["bin_xy_m"],
            "object_xy_nominal_m": case["object_xy_nominal_m"],
            "radius_m": case["radius_m"], "active_arm": case["active_arm"],
            "physics_tuning": case.get("physics_tuning")}
    (directory / "asset.json").write_text(json.dumps(info, indent=2) + "\n")


def run_parent(args: argparse.Namespace) -> int:
    tuning = ObjectPhysicsTuning(args.object_mass_scale,
                                 args.object_static_friction_scale,
                                 args.object_dynamic_friction_scale)
    all_cases = cases(args.variants_manifest, tuning)
    indices = ([int(x) for x in args.episode_indices.split(",")]
               if args.episode_indices else list(range(args.episodes)))
    if not indices or len(indices) != len(set(indices)) or any(i < 0 or i >= len(all_cases) for i in indices):
        raise ValueError("episode indices must be distinct numbers from 0 to 19")
    selected = [all_cases[i] for i in indices if i not in args.skip_episode_index]
    if not selected:
        raise ValueError("all selected episodes were skipped")
    from pxr import Usd, UsdShade
    for case in selected:
        path = Path(case["variant"]["variant_usd"])
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError(f"cannot open variant USD: {path}")
        textures = [UsdShade.Shader(prim).GetInput("file") for prim in stage.Traverse()
                    if prim.IsA(UsdShade.Shader)]
        textures = [item for item in textures if item]
        if not textures or any(not item.Get() or not item.Get().resolvedPath for item in textures):
            raise ValueError(f"unresolved texture in {path}; run prepare_textured_variants.py")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_by_index = {}
    pending = []
    active = {}

    def save_summary() -> None:
        results = [results_by_index[c["index"]] for c in selected
                   if c["index"] in results_by_index]
        summary = {"episodes": results, "successes": sum(bool(x.get("success")) for x in results),
                   "attempted": len(results), "requested": len(selected),
                   "time_limit_s": args.seconds, "workers": args.workers,
                   "rendered_cameras": ["top_camera", "left_wrist_camera", "right_wrist_camera"],
                   "video_size": [640, 720],
                   "wrist_pitch_deg": args.wrist_pitch_deg,
                   "camera_calibration": args.camera_calibration,
                   "wrist_camera_z_offset_m": args.wrist_camera_z_offset_m,
                   "serrated_gripper": args.serrated_gripper,
                   "pad_static_friction": args.pad_static_friction if args.serrated_gripper else None,
                   "pad_dynamic_friction": args.pad_dynamic_friction if args.serrated_gripper else None,
                   "physics_tuning": tuning.as_dict() if tuning.enabled else None,
                   "policy": f"ws://{args.host}:{args.port}", "manifest": str(args.variants_manifest),
                   "episode_indices": [x["index"] for x in selected]}
        temporary = args.output_dir / "summary.tmp.json"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(args.output_dir / "summary.json")

    def collect(case: dict, status: int) -> None:
        directory = episode_dir(args.output_dir, case)
        path = directory / "result.json"
        result = json.loads(path.read_text()) if path.exists() else {"status": "error", "exit_code": status}
        result.update({"episode": case["index"], "asset": case["asset"],
                       "log": str(directory / "run.log")})
        if status != 0 and result.get("status") == "completed":
            result.update({"status": "error", "success": False, "exit_code": status})
        results_by_index[case["index"]] = result
        print(json.dumps({"episode": case["index"], "asset": case["asset"],
                          "status": result["status"], "success": result.get("success", False)}), flush=True)
        save_summary()

    for case in selected:
        directory = episode_dir(args.output_dir, case)
        directory.mkdir(parents=True, exist_ok=True)
        write_asset_info(directory, case, args.variants_manifest)
        path = directory / "result.json"
        log = directory / "run.log"
        video = directory / "video.mp4"
        existing = json.loads(path.read_text()) if path.exists() else {}
        if (existing.get("status") == "completed" and existing.get("time_limit_s") == args.seconds
                and existing.get("eval_version") == EVAL_VERSION
                and existing.get("wrist_pitch_deg") == args.wrist_pitch_deg
                and existing.get("camera_calibration") == args.camera_calibration
                and existing.get("wrist_camera_z_offset_m", 0.0) == args.wrist_camera_z_offset_m
                and existing.get("variants_manifest") == str(args.variants_manifest)
                and existing.get("serrated_gripper") == args.serrated_gripper
                and existing.get("pad_static_friction") == (args.pad_static_friction if args.serrated_gripper else None)
                and existing.get("pad_dynamic_friction") == (args.pad_dynamic_friction if args.serrated_gripper else None)
                and existing.get("physics_tuning") == (tuning.as_dict() if tuning.enabled else None)
                and video.exists()):
            collect(case, 0)
        else:
            path.unlink(missing_ok=True)
            video.unlink(missing_ok=True)
            pending.append(case)

    try:
        while pending or active:
            while pending and len(active) < args.workers:
                case = pending.pop(0)
                directory = episode_dir(args.output_dir, case)
                log = directory / "run.log"
                command = [sys.executable, str(Path(__file__).resolve()), "--episode-index", str(case["index"]),
                           "--host", args.host, "--port", str(args.port), "--seconds", str(args.seconds),
                           "--chunk-steps", str(args.chunk_steps),
                           "--wrist-pitch-deg", str(args.wrist_pitch_deg),
                           "--camera-calibration", args.camera_calibration,
                           "--wrist-camera-z-offset-m", str(args.wrist_camera_z_offset_m),
                           "--variants-manifest", str(args.variants_manifest),
                           "--object-mass-scale", str(args.object_mass_scale),
                           "--object-static-friction-scale", str(args.object_static_friction_scale),
                           "--object-dynamic-friction-scale", str(args.object_dynamic_friction_scale),
                           "--output-dir", str(args.output_dir), "--headless", "--enable_cameras"]
                if args.serrated_gripper:
                    command.extend(["--serrated-gripper", "--pad-static-friction", str(args.pad_static_friction),
                                    "--pad-dynamic-friction", str(args.pad_dynamic_friction)])
                env = os.environ.copy()
                env["OMNI_KIT_ACCEPT_EULA"] = "YES"
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT.parents[1]),
                    "/home/david_chen/openpi/packages/openpi-client/src", env.get("PYTHONPATH", "")]))
                stream = log.open("w")
                try:
                    process = subprocess.Popen(command, cwd=ROOT.parents[1], env=env,
                                               stdout=stream, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                except BaseException:
                    stream.close()
                    raise
                active[case["index"]] = (case, process, stream)
                print(json.dumps({"episode": case["index"], "status": "started",
                                  "active_workers": len(active)}), flush=True)
            finished = [(index, item) for index, item in active.items()
                        if item[1].poll() is not None]
            if not finished:
                time.sleep(.5)
                continue
            for index, (case, process, stream) in finished:
                stream.close()
                del active[index]
                collect(case, process.returncode)
    except BaseException:
        for _, process, stream in active.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            stream.close()
        raise
    results = [results_by_index[c["index"]] for c in selected]
    return 0 if all(x["status"] == "completed" for x in results) else 1


def run_episode(args: argparse.Namespace) -> None:
    from isaaclab.app import AppLauncher

    launcher = argparse.Namespace(headless=True, enable_cameras=True, device="cuda:0",
                                  experience="", kit_args="", livestream=0,
                                  xr=False, verbose=False, info=False)
    # Use the same app launch arguments as the existing real2sim runner.
    app = AppLauncher(launcher).app
    import cv2
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sim.utils import bind_physics_material
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext
    from openpi_client import msgpack_numpy
    from websockets.sync.client import connect
    from yamlab.envs.yam_bimanual_scene import YamBimanualSceneCfg

    tuning = ObjectPhysicsTuning(args.object_mass_scale,
                                 args.object_static_friction_scale,
                                 args.object_dynamic_friction_scale)
    case = cases(args.variants_manifest, tuning)[args.episode_index]
    output = episode_dir(args.output_dir, case)
    output.mkdir(parents=True, exist_ok=True)
    write_asset_info(output, case, args.variants_manifest)
    video = output / "video.mp4"
    report = {"eval_version": EVAL_VERSION, "status": "error", "success": False, "asset": case["asset"],
              "source_episode": case["object"]["episode_id"], "time_limit_s": args.seconds,
              "variants_manifest": str(args.variants_manifest),
              "wrist_pitch_deg": args.wrist_pitch_deg,
              "camera_calibration": args.camera_calibration,
              "wrist_camera_z_offset_m": args.wrist_camera_z_offset_m,
              "serrated_gripper": args.serrated_gripper,
              "pad_static_friction": args.pad_static_friction if args.serrated_gripper else None,
              "pad_dynamic_friction": args.pad_dynamic_friction if args.serrated_gripper else None,
              "physics_tuning": tuning.as_dict() if tuning.enabled else None,
              "reset_object_xy_m": case["object_xy_m"],
              "nominal_object_xy_m": case["object_xy_nominal_m"]}
    writer = None
    try:
        sim = SimulationContext(sim_utils.SimulationCfg(dt=DT, render_interval=4, device=args.device))
        cfg = YamBimanualSceneCfg(num_envs=1, env_spacing=2.0)
        crankshaft = (SERRATED_USD if args.serrated_gripper else
                      REAL2SIM_ASSETS / "robots/crankshaft/yam_xdof_crankshaft_preview.usd")
        if not crankshaft.is_file():
            raise FileNotFoundError(crankshaft)
        for side in ("left_arm", "right_arm"):
            getattr(cfg, side).spawn.usd_path = str(crankshaft)
        source = DATASET / case["object"]["episode_id"]
        source_metadata = json.loads((source / "metadata.json").read_text())
        cfg.top_camera.width, cfg.top_camera.height = 640, 480
        if args.camera_calibration == "pinned":
            cfg.top_camera.offset.pos = PINNED_TOP_POS_W
            cfg.top_camera.offset.rot = PINNED_TOP_ROT_OPENGL
        for side in ("left_wrist_camera", "right_wrist_camera"):
            getattr(cfg, side).width, getattr(cfg, side).height = 640, 480
            wrist = getattr(cfg, side)
            if args.camera_calibration == "pinned":
                wrist.offset.pos = (PINNED_WRIST_POS_LINK6[0], PINNED_WRIST_POS_LINK6[1],
                                    PINNED_WRIST_POS_LINK6[2] + args.wrist_camera_z_offset_m)
                wrist.offset.rot = PINNED_WRIST_ROT_OPENGL
            wrist.offset.rot = pitch_camera_quaternion(wrist.offset.rot, args.wrist_pitch_deg)
        for scene_name, data_name in (("top_camera", "top_camera"),
                                      ("left_wrist_camera", "left_camera"),
                                      ("right_wrist_camera", "right_camera")):
            camera = getattr(cfg, scene_name)
            intrinsics = source_metadata["camera_info"][data_name]["intrinsics"]["rgb"]["intrinsics_matrix"]
            camera.spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=np.asarray(intrinsics).reshape(-1).tolist(), width=640, height=480,
                f_stop=0.0, projection_type="pinhole", lock_camera=False)
        scene = InteractiveScene(cfg)
        if args.serrated_gripper:
            for arm_name in ("LeftArm", "RightArm"):
                for finger_name in ("left_finger", "right_finger"):
                    link_path = f"/World/envs/env_0/{arm_name}/arm/{finger_name}"
                    material_path = link_path + "/serratedPadMaterial"
                    material = sim_utils.RigidBodyMaterialCfg(
                        static_friction=args.pad_static_friction,
                        dynamic_friction=args.pad_dynamic_friction, restitution=0.0,
                        friction_combine_mode="max", restitution_combine_mode="average")
                    material.func(material_path, material)
                    bind_physics_material(link_path, material_path)
        backgrounds = json.loads((REAL2SIM_ASSETS / "backgrounds/video_derived/registry.json").read_text())["backgrounds"]
        background = next(x for x in backgrounds if x["episode_id"] == case["object"]["episode_id"])
        bg = sim_utils.UsdFileCfg(usd_path=str(REAL2SIM_ASSETS / background["usd"]))
        bg.func("/World/VideoDerivedBackground", bg)
        bin_path = Path(case["bin"]["usd"])
        if not bin_path.is_absolute():
            bin_path = REAL2SIM / bin_path
        bin_cfg = sim_utils.UsdFileCfg(usd_path=str(bin_path))
        bin_cfg.func("/World/PolicyBin", bin_cfg,
                     translation=(*case["bin_xy_m"], .7517))
        variant_path = Path(case["variant"]["variant_usd"])
        obj = RigidObject(RigidObjectCfg(prim_path="/World/PolicyObject",
            spawn=sim_utils.UsdFileCfg(usd_path=str(variant_path)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(*case["object_xy_m"], .7537))))
        if tuning.enabled:
            from isaaclab.sim.utils import get_current_stage
            apply_physics_override(get_current_stage(), "/World/PolicyObject", case["variant"])
        sim.reset()
        scene.reset()
        for side in ("left", "right"):
            arm = scene[f"{side}_arm"]
            joints = np.load(source / f"{side}-joint_pos.npy", mmap_mode="r")[0]
            gripper = float(np.load(source / f"{side}-gripper_pos.npy", mmap_mode="r")[0, 0])
            q = arm.data.default_joint_pos.clone()
            for j in range(6):
                q[:, arm.joint_names.index(f"joint{j+1}")] = float(joints[j])
            for finger in ("left_finger", "right_finger"):
                q[:, arm.joint_names.index(finger)] = to_finger(gripper)
            arm.write_joint_state_to_sim(q, torch.zeros_like(q))
            arm.set_joint_position_target(q)

        def step():
            scene.write_data_to_sim()
            obj.write_data_to_sim()
            sim.step()
            scene.update(DT)
            obj.update(DT)

        for _ in range(60):
            step()
        if args.camera_preview:
            for name in ("top", "left_wrist", "right_wrist"):
                rgb = scene[f"{name}_camera"].data.output["rgb"][0].cpu().numpy()[:, :, :3]
                cv2.imwrite(str(output / f"preview_{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            os._exit(0)
        start = obj.data.root_pos_w[0].cpu().numpy().copy()
        if np.linalg.norm(start[:2] - case["object_xy_m"]) > .02:
            raise RuntimeError(f"object moved during reset: {start.tolist()}")

        def observation():
            state = []
            for side in ("left", "right"):
                arm = scene[f"{side}_arm"]
                q = arm.data.joint_pos[0]
                state.extend(float(q[arm.joint_names.index(f"joint{j+1}")]) for j in range(6))
                state.append(from_finger(float(q[arm.joint_names.index("left_finger")])))
            images = {}
            for key, sensor in (("top_camera-images-rgb", "top_camera"),
                                ("left_camera-images-rgb", "left_wrist_camera"),
                                ("right_camera-images-rgb", "right_wrist_camera")):
                images[key] = np.ascontiguousarray(scene[sensor].data.output["rgb"][0].cpu().numpy()[:, :, :3])
            return {"state": np.asarray(state, dtype=np.float32), "prompt": PROMPT, **images}

        inactive_targets = {}
        for side in ("left", "right"):
            inactive_targets[side] = scene[f"{side}_arm"].data.joint_pos.clone()

        def apply(action):
            if action.shape != (14,) or not np.isfinite(action).all():
                raise ValueError(f"invalid OpenPI action shape/values: {action.shape}")
            for side, offset in (("left", 0), ("right", 7)):
                arm = scene[f"{side}_arm"]
                if side != case["active_arm"]:
                    arm.set_joint_position_target(inactive_targets[side])
                    continue
                target = arm.data.joint_pos.clone()
                limits = arm.data.joint_pos_limits[0]
                for j in range(6):
                    index = arm.joint_names.index(f"joint{j+1}")
                    desired = float(np.clip(action[offset+j],
                        float(limits[index, 0]), float(limits[index, 1])))
                    current = float(target[0, index])
                    # A 30 Hz target jump larger than the real demonstration's
                    # 99.9th percentile is slew limited before it reaches PD.
                    target[:, index] = float(np.clip(desired, current - .08, current + .08))
                for finger in ("left_finger", "right_finger"):
                    index = arm.joint_names.index(finger)
                    current = float(target[0, index])
                    target[:, index] = float(np.clip(to_finger(float(action[offset+6])),
                                                      current - .005, current + .005))
                arm.set_joint_position_target(target)

        def safety_stop_reason():
            active = scene[f"{case['active_arm']}_arm"]
            wrist = active.data.body_pose_w[0, active.body_names.index("link_6"), :3]
            if case["active_arm"] == "left" and float(wrist[1]) < -.05:
                return "active wrist crossed into right arm workspace"
            if case["active_arm"] == "right" and float(wrist[1]) > .05:
                return "active wrist crossed into left arm workspace"
            left, right = scene["left_arm"], scene["right_arm"]
            names = ("link_4", "link_5", "link_6")
            left_points = left.data.body_pose_w[0, [left.body_names.index(x) for x in names], :3]
            right_points = right.data.body_pose_w[0, [right.body_names.index(x) for x in names], :3]
            clearance = float(torch.cdist(left_points, right_points).min())
            if clearance < .14:
                return f"arm link centers within {clearance:.3f} m"
            return None

        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 10, (640, 720))
        if not writer.isOpened():
            raise RuntimeError("cannot open video writer")
        packer = msgpack_numpy.Packer()
        steps = round(args.seconds * 30)
        inferred = 0
        executed = 0
        stopped = None
        early_success = False
        success_window = deque(maxlen=21)  # 2 s at the 10 Hz video rate.
        max_object_height = float(start[2])
        max_object_xy_displacement = 0.0
        min_wrist_object_distance = float("inf")
        with connect(f"ws://{args.host}:{args.port}", compression=None,
                     max_size=None, open_timeout=10) as ws:
            metadata = msgpack_numpy.unpackb(ws.recv())
            report["server_metadata"] = {str(k): str(v) for k, v in metadata.items()}
            chunk = np.empty((0, 14), dtype=np.float32)
            for t in range(steps):
                if t % args.chunk_steps == 0 or len(chunk) == 0:
                    ws.send(packer.pack(observation()))
                    response = ws.recv()
                    if isinstance(response, str):
                        raise RuntimeError(f"OpenPI server: {response}")
                    chunk = np.asarray(msgpack_numpy.unpackb(response)["actions"], dtype=np.float32)
                    if chunk.ndim != 2 or chunk.shape[1] != 14 or len(chunk) == 0:
                        raise ValueError(f"invalid action chunk: {chunk.shape}")
                    inferred += 1
                apply(chunk[t % args.chunk_steps])
                for _ in range(4):
                    step()
                executed += 1
                if t % 3 == 0:
                    object_xyz = obj.data.root_pos_w[0]
                    wrist_arm = scene[f"{case['active_arm']}_arm"]
                    wrist_xyz = wrist_arm.data.body_pose_w[
                        0, wrist_arm.body_names.index("link_6"), :3]
                    max_object_height = max(max_object_height, float(object_xyz[2]))
                    max_object_xy_displacement = max(max_object_xy_displacement,
                        float(torch.linalg.vector_norm(object_xyz[:2] -
                             torch.as_tensor(start[:2], device=object_xyz.device))))
                    min_wrist_object_distance = min(min_wrist_object_distance,
                        float(torch.linalg.vector_norm(wrist_xyz - object_xyz)))
                    object_pos = object_xyz.cpu().numpy().copy()
                    half = np.asarray(case["bin"]["outer_dimensions_m"][:2]) / 2
                    inside_now = bool(np.all(np.abs(object_pos[:2] - case["bin_xy_m"])
                                             + case["radius_m"] + .01 < half)
                                      and .7547 < object_pos[2] < 1.1017)
                    clear_now = True
                    for arm_side in ("left", "right"):
                        arm = scene[f"{arm_side}_arm"]
                        grip = arm.data.body_pose_w[
                            0, arm.body_names.index("link_6"), :3].cpu().numpy()
                        clear_now &= bool(np.linalg.norm(grip - object_pos) > .10)
                    success_window.append((object_pos, inside_now, clear_now))
                if t % 3 == 0:
                    canvas = np.zeros((720, 640, 3), dtype=np.uint8)
                    views = ((scene["left_wrist_camera"], (0, 0, 320, 240)),
                             (scene["right_wrist_camera"], (320, 0, 320, 240)),
                             (scene["top_camera"], (0, 240, 640, 480)))
                    for sensor, (x, y, width, height) in views:
                        rgb = sensor.data.output["rgb"][0].cpu().numpy()[:, :, :3]
                        canvas[y:y+height, x:x+width] = cv2.resize(
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (width, height))
                    cv2.putText(canvas, "left wrist", (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                .58, (255, 255, 255), 2)
                    cv2.putText(canvas, "right wrist", (332, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                .58, (255, 255, 255), 2)
                    cv2.putText(canvas, "policy top", (12, 272),
                                cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
                    cv2.putText(canvas, f"{case['asset']} | {executed/30:.1f}s",
                                (12, 298), cv2.FONT_HERSHEY_SIMPLEX,
                                .5, (255, 255, 255), 1)
                    writer.write(canvas)
                stopped = safety_stop_reason()
                if stopped:
                    break
                if (len(success_window) == success_window.maxlen
                    and all(inside and clear for _, inside, clear in success_window)
                    and max(np.linalg.norm(pos - success_window[-1][0])
                            for pos, _, _ in success_window) < .012):
                    early_success = True
                    break
        # Hold the final command during the two-second outcome dwell.
        positions = []
        if early_success:
            positions = [pos for pos, _, _ in success_window]
        else:
            for _ in range(240):
                step()
                if _ % 30 == 0:
                    positions.append(obj.data.root_pos_w[0].cpu().numpy().copy())
        final = obj.data.root_pos_w[0].cpu().numpy().copy()
        half = np.asarray(case["bin"]["outer_dimensions_m"][:2]) / 2
        inside = bool(np.all(np.abs(final[:2] - case["bin_xy_m"]) + case["radius_m"] + .01 < half)
                      and .7547 < final[2] < 1.1017)
        stable = bool(max(np.linalg.norm(p - final) for p in positions) < .012)
        released = True
        for side in ("left", "right"):
            arm = scene[f"{side}_arm"]
            grip = arm.data.body_pose_w[0, arm.body_names.index("link_6"), :3].cpu().numpy()
            released &= bool(np.linalg.norm(grip - final) > .10)
        report.update({"status": "completed", "success": not stopped and inside and stable and released,
                       "inside_bin": inside, "stable_2s": stable, "grippers_clear": released,
                       "active_arm": case["active_arm"], "bin_xy_m": case["bin_xy_m"],
                       "safety_stop": stopped,
                       "initial_xyz_m": start.tolist(), "final_xyz_m": final.tolist(),
                       "max_object_height_m": max_object_height,
                       "max_object_xy_displacement_m": max_object_xy_displacement,
                       "min_wrist_object_center_distance_m": min_wrist_object_distance,
                       "inferences": inferred, "policy_steps": executed,
                       "elapsed_sim_s": executed / 30,
                       "finish_reason": ("early_success" if early_success else
                                         "safety_stop" if stopped else "time_limit"),
                       "video": str(video)})
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if writer is not None:
            writer.release()
        if report["status"] == "completed":
            try:
                make_browser_video(video)
            except Exception as exc:
                report.update({"status": "error", "success": False,
                               "error": f"video conversion failed: {type(exc).__name__}: {exc}"})
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        # Kit shutdown can stall after a headless camera run. Each episode owns
        # its own process, so release CUDA/Kit resources with process exit.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if report["status"] == "completed" else 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1,
                        help="maximum simultaneous Isaac episode processes")
    parser.add_argument("--episode-indices", help="comma-separated case indices; overrides --episodes")
    parser.add_argument("--skip-episode-index", type=int, action="append", default=[])
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--chunk-steps", type=int, default=25)
    parser.add_argument("--variants-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episode-index", type=int)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--enable_cameras", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--camera-calibration", choices=("pinned", "legacy"), default="pinned")
    parser.add_argument("--wrist-camera-z-offset-m", type=float, default=0.0)
    parser.add_argument("--wrist-pitch-deg", type=float,
                        help="additional wrist pitch; defaults to 0 for pinned, -27.5 for legacy")
    parser.add_argument("--serrated-gripper", dest="serrated_gripper", action="store_true",
                        help="use the raised-nub gripper and pad friction (default)")
    parser.add_argument("--smooth-gripper", dest="serrated_gripper", action="store_false",
                        help="use the earlier smooth gripper for comparison")
    parser.set_defaults(serrated_gripper=True)
    parser.add_argument("--pad-static-friction", type=float, default=1.6)
    parser.add_argument("--pad-dynamic-friction", type=float, default=1.3)
    parser.add_argument("--object-mass-scale", type=float, default=1.0)
    parser.add_argument("--object-static-friction-scale", type=float, default=1.0)
    parser.add_argument("--object-dynamic-friction-scale", type=float, default=1.0)
    parser.add_argument("--camera-preview", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.variants_manifest = args.variants_manifest.resolve()
    if args.wrist_pitch_deg is None:
        args.wrist_pitch_deg = 0.0 if args.camera_calibration == "pinned" else -27.5
    if (not 1 <= args.episodes <= len(CASE_NAMES) or args.seconds <= 0
            or not 1 <= args.chunk_steps <= 50 or not 1 <= args.workers <= 4):
        parser.error(f"episodes must be 1..{len(CASE_NAMES)}, seconds > 0, chunk-steps 1..50, workers 1..4")
    if not (0 < args.pad_dynamic_friction <= args.pad_static_friction <= 3):
        parser.error("pad friction must satisfy 0 < dynamic <= static <= 3")
    try:
        ObjectPhysicsTuning(args.object_mass_scale, args.object_static_friction_scale,
                            args.object_dynamic_friction_scale)
    except ValueError as exc:
        parser.error(str(exc))
    if args.episode_index is None:
        raise SystemExit(run_parent(args))
    run_episode(args)


if __name__ == "__main__":
    main()
