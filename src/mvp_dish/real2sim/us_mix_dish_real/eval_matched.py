"""Evaluate the 10k VLA checkpoint in simulation on every real jam episode's matched first frame.

Each real episode (13 solo, 7 success, 7 fail) becomes one matched reset scene (reset_matched.py);
each scene is rolled out REPEATS times with the same batched OpenPI server. Station overrides make
the simulated observations follow the jam station rather than the training desk:
  * top camera: the fitted jam calibration (metadata/top_camera.json), square-pixel K,
  * wrist cameras: the i2rt crank_4310 D405 mount (same rotation as the old pin, 1.2 cm offset),
    D405 native K (f = 381), real D405 + bracket mesh in place of the stock body (visual only),
  * arms start at the recorded real start pose; jam background with a table collider extension.
Batches group scenes by object count so the adaptive time limit (TIME_PER_OBJECT_S) is similar.

    ~/miniforge3/envs/yam_lab/bin/python eval_matched.py --run-name <name> [--repeats 5] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from mvp_dish import paths  # noqa: E402  (YAMLAB_ASSETS / YAMLAB_OUTPUT; unset = NFS)

RUNNER = ROOT / "src/mvp_dish/policy/vla/scripts/run_reset_policy_verifier.py"
ISAAC_PY = Path.home() / "miniforge3/envs/yam_lab/bin/python"
ASSETS = paths.assets("mvp_dish/us_mix_dish_real")
OUTPUT = paths.output("mvp_dish/us_mix_dish_real/eval")
SCENES = ASSETS / "reset_scenes"
REAL_TO_SIM = np.array([0.2525, 0.305, 0.76])
WRIST_IN_FLANGE = ((0.0017, -0.080, 0.066), (-0.906307, 0.422621, 0.0, 0.0))  # i2rt crank_4310, optical frame
FLANGE_IN_LINK6 = np.diag([-1.0, -1.0, 1.0, 1.0])  # i2rt flange = YAMLab link_6 turned 180 deg about z
WRIST_K = [[381.0, 0.0, 320.0], [0.0, 381.0, 240.0], [0.0, 0.0, 1.0]]
BRACKET_STL = paths.assets("mvp_dish/robots/crank_4310_d405/d405_wrist_crank_4310.stl")
TIME_PER_OBJECT_S = {1: 45.0}
DEFAULT_TIME_PER_OBJECT_S = 30.0
MAX_ENVS = 30


def pose_matrix(p, q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    m[:3, 3] = p
    return m


def camera_config() -> dict:
    top = json.loads((ASSETS / "metadata/top_camera.json").read_text())
    wrist = FLANGE_IN_LINK6 @ pose_matrix(*WRIST_IN_FLANGE)
    x, y, z, w = Rotation.from_matrix(wrist[:3, :3]).as_quat()
    return {
        "top": {"pos": (np.array(top["position"]) + REAL_TO_SIM).tolist(), "rot_wxyz": top["quaternion_wxyz"],
                "convention": "ros", "K": [[top["fx"], 0, top["cx"]], [0, top["fy"], top["cy"]], [0, 0, 1]],
                "source": "us_mix_dish_real/metadata/top_camera.json (left_arm frame + REAL_TO_SIM)"},
        "wrist": {"pos_link6": wrist[:3, 3].tolist(), "rot_wxyz": [w, x, y, z], "convention": "ros", "K": WRIST_K,
                  "bracket_stl": str(BRACKET_STL), "link6_T_bracket": wrist.tolist(), "bracket_rgb": [0.88, 0.88, 0.88],
                  "source": "i2rt yam_station_crank_4310_d405 flange->camera; FLANGE_IN_LINK6"},
    }


def initial_joints() -> dict:
    manifest = json.loads((ASSETS / "metadata/source_manifest.json").read_text())["episodes"]
    out = {}
    for side in ("left", "right"):
        out[side] = np.median([e["first_frame_state"][side]["joint_pos"] for e in manifest], 0).tolist()
        out[f"{side}_gripper"] = float(np.median([e["first_frame_state"][side]["gripper_pos"] for e in manifest]))
    out["source"] = "median first-frame joint state of the 27 real episodes (all share one start pose)"
    return out


def plan_batches(sids: list[str], repeats: int, scenes_dir: Path = SCENES) -> list[tuple[str, list[tuple[str, int]], float]]:
    by_count: dict[int, list[str]] = {}
    for sid in sids:
        n = len(json.loads((scenes_dir / f"{sid}.json").read_text())["objects"])
        by_count.setdefault(n, []).append(sid)
    batches = []
    # pair small groups to keep GPU batches full: (1), (2,3), (4)
    groups = [[1], [2, 3], [4], [5]]
    for counts in groups:
        rollouts = [(sid, r) for c in counts for sid in by_count.get(c, []) for r in range(repeats)]
        if not rollouts:
            continue
        k = int(np.ceil(len(rollouts) / MAX_ENVS))
        size = int(np.ceil(len(rollouts) / k))
        per_object = TIME_PER_OBJECT_S.get(max(counts), DEFAULT_TIME_PER_OBJECT_S)
        for b in range(k):
            chunk = rollouts[b * size:(b + 1) * size]
            batches.append((f"obj{'-'.join(map(str, counts))}_b{b}", chunk, per_object))
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--episodes", nargs="*", help="short episode ids (default: all 27)")
    parser.add_argument("--smoke", action="store_true", help="one env per listed episode, 3 s, to check rendering")
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--only-batches", nargs="*")
    parser.add_argument("--scenes-dir", type=Path, default=SCENES, help="matched scenes (default reset_scenes/)")
    parser.add_argument("--pad-friction", type=float, nargs=2, default=None, help="override gripper pad friction")
    args = parser.parse_args()
    run_dir = OUTPUT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cam_path, joints_path = run_dir / "camera_config.json", run_dir / "initial_joints.json"
    cam_path.write_text(json.dumps(camera_config(), indent=1))
    joints_path.write_text(json.dumps(initial_joints(), indent=1))
    sids = args.episodes or sorted(json.loads((args.scenes_dir / "index.json").read_text()))
    if args.smoke:
        batches = [("smoke", [(sid, 0) for sid in sids], 3.0)]
    else:
        batches = plan_batches(sids, args.repeats, args.scenes_dir)
    plan = {name: {"rollouts": [f"{sid}#{r}" for sid, r in roll], "time_per_object_s": tpo} for name, roll, tpo in batches}
    (run_dir / "plan.json").write_text(json.dumps({"checkpoint": "pi05_yam_delivery_variable_dish_full @ "
                                                    "/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000",
                                                    "openpi_source": "git 30c9b45 (dev/davidchen/pi05) exported",
                                                    "scenes_dir": str(args.scenes_dir), "pad_friction": args.pad_friction,
                                                    "batches": plan}, indent=1))
    for name, rollouts, per_object in batches:
        if args.only_batches and name not in args.only_batches:
            continue
        out = run_dir / name
        if (out / "summary_result.json").exists():
            print("skip finished", name)
            continue
        scenes = []
        for sid, rep in rollouts:
            scene = json.loads((args.scenes_dir / f"{sid}.json").read_text())
            scene["source"]["repeat"] = rep
            scenes.append(scene)
        scenes_path = run_dir / f"{name}_scenes.json"
        scenes_path.write_text(json.dumps({"scenes": scenes}, indent=1))
        cmd = [str(ISAAC_PY), str(RUNNER), "--num-envs", str(len(scenes)), "--scenes-file", str(scenes_path),
               "--camera-config", str(cam_path), "--initial-joints", str(joints_path),
               "--adaptive-time-limit", "--time-limit-per-object", str(per_object),
               "--render-mode", "dense", "--settle-drift-action", "warn", "--save-first-frames",
               "--port", str(args.port), "--output-dir", str(out)]
        if args.pad_friction:
            cmd += ["--pad-friction", *map(str, args.pad_friction)]
        print("RUN", name, len(scenes), "envs", per_object, "s/object", flush=True)
        started = time.time()
        with open(run_dir / f"{name}.log", "w") as log:
            proc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"},
                                  stdout=log, stderr=subprocess.STDOUT)
        print("DONE", name, "exit", proc.returncode, f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
