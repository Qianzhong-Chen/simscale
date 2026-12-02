"""Grasp-pipeline diagnostic (GPU, diagnostic only): one preparation attempt with per-slot stage logs and frames.

    gpu_gate.sh 14 pim-alphanist-diag -- timeout 30m python diag_grasp.py --out <an_j_smoke_v1/diag_N> \
        [--modes "plate=radial,side;bowl=radial,side;cup=radial,side"] [--num-envs 120] [--frames-per-cell 2]

Writes <out>/diag.json (one row per slot: asset, type, grasp mode, first failed stage, pad/rotation errors, object
shift/tilt, gripper state and finger contact force after close and lift, hold drift, straddle radii) and
<out>/frames/<type>_<mode>_<asset>_s<slot>_<stage>.png: [front | active wrist | top] at pre-grasp, grasp, close, lift.
Cameras (front + wrist) exist only here (env.py render_cameras); training and preparation stay camera-free.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy", HERE.parents[3]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def parse_modes(text):
    out = {}
    for item in filter(None, text.split(";")):
        kind, modes = item.split("=")
        out[kind.strip()] = [m.strip() for m in modes.split(",")]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config/anj_v1.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=120)
    parser.add_argument("--modes", default="plate=radial,side;bowl=radial,side;cup=radial,side")
    parser.add_argument("--frames-per-cell", type=int, default=2, help="slots with frames per (type, mode)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--set", action="append", default=[], help="curriculum override key=json")
    parser.add_argument("--carry", action="store_true", help="also carry over the bin (no restore check, no release)")
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists; pick a new folder")
    from anj.assignment import load_config
    config = load_config(args.config)
    env_cfg, cfg = config["env"], config["curriculum"]
    pairs = len(env_cfg["_assets"]["pairs"])
    env_cfg.update(num_envs=args.num_envs, slot_pair_indices=[(i // 2) % pairs for i in range(args.num_envs)],
                   render_cameras=["top_camera", "front_camera", "left_wrist_camera", "right_wrist_camera"],
                   seed=args.seed)
    cfg["grasp_modes"] = parse_modes(args.modes)
    for item in args.set:
        key, value = item.split("=", 1)
        cfg[key] = json.loads(value)
    import torch
    torch.manual_seed(args.seed)
    from anj.env import AnJDishEnv
    from anj.prepare import grasp_attempt, summarize
    env = AnJDishEnv(env_cfg, cfg, render=True, load_bank=False, allow_unprepared=True, sample_observations=False)
    env.preparation_config = cfg
    import cv2
    frames = args.out / "frames"
    frames.mkdir(parents=True)
    chosen = {}

    def capture(stage, plans):
        if not chosen:
            for slot, plan in enumerate(plans):
                kind = env.assets[int(env.asset_index[slot])]["type"]
                cell = (kind, plan.get("mode"))
                if not plan.get("failed") and len(chosen.setdefault(cell, [])) < args.frames_per_cell:
                    chosen[cell].append(slot)
        slots = sorted(s for v in chosen.values() for s in v)
        for _ in range(3):
            env.sim.render()
        images = {}
        for camera in ("front_camera", "left_wrist_camera", "right_wrist_camera", "top_camera"):
            sensor = env.scene[camera]
            sensor.update(0.)
            images[camera] = sensor.data.output["rgb"][..., :3].cpu().numpy()
        for slot in slots:
            asset = env.assets[int(env.asset_index[slot])]
            wrist = "left_wrist_camera" if int(env.arm_index[slot]) == 0 else "right_wrist_camera"
            panel = np.concatenate([images["front_camera"][slot], images[wrist][slot], images["top_camera"][slot]], 1)
            name = f"{asset['type']}_{plans[slot]['mode']}_{asset['id']}_s{slot:03d}_{stage}.png"
            cv2.imwrite(str(frames / name), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    arms = torch.arange(env.num_envs, device=env.device) % 2
    env.reset(ordinary=True, arm_indices=arms)
    for _ in range(env_cfg["settle_steps"]):
        env.physics_step()
    rng = np.random.default_rng(args.seed)
    if args.carry:
        cfg["skip_restore_check"] = True
    valid, _, log, plans, _ = grasp_attempt(env, cfg, rng, capture=capture, full=args.carry)
    rows = log.rows(plans)
    summary = summarize(rows)
    (args.out / "diag.json").write_text(json.dumps({"summary": summary, "modes": cfg["grasp_modes"],
                                                     "frames": {f"{k[0]}/{k[1]}": v for k, v in chosen.items()},
                                                     "rows": rows}, indent=1) + "\n")
    print("ANJ_DIAG " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    import os
    import traceback
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
