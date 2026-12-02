"""Render two Isaac studio clips containing only the video-derived objects.

There is no workstation, robot, bin, or xdof-sim visual neighbor in these
scenes. The neutral ground and lights serve only to make the objects visible.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--group", type=int, required=True)
parser.add_argument("--selection", type=Path, default=None)
parser.add_argument("--output-dir", type=Path, default=None)
parser.add_argument("--frames", type=int, default=48)
parser.add_argument("--fps", type=int, default=12)
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
ASSETS = ASSET_ROOT / "objects/real2sim"
OUTPUT_ROOT = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim")
OUTPUT = OUTPUT_ROOT / "reset_2026_10_13/asset_showcase"


def main() -> None:
    if args.frames <= 0 or args.fps <= 0:
        raise ValueError("frames and fps must be positive")
    output = args.output_dir or OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ASSETS / "registry.json").read_text())["assets"]
    by_name = {entry["name"]: entry for entry in entries}
    names = (sorted(a["id"] for a in json.loads(args.selection.read_text())["assets"])
             if args.selection else sorted(by_name))
    selected = [by_name[name] for name in names[(args.group - 1) * 5:args.group * 5]]
    if len(selected) != 5:
        raise ValueError("each showcase group must contain five assets")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, render_interval=4, device=args.device))
    ground = sim_utils.CuboidCfg(
        size=(3.0, 3.0, .02),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.38, .37, .36), roughness=.9),
    )
    ground.func("/World/StudioGround", ground, translation=(0, 0, -.01))
    light = sim_utils.DomeLightCfg(intensity=1600, color=(1.0, .98, .96))
    light.func("/World/StudioLight", light)
    positions = [(.22 * math.cos(2 * math.pi * k / 5),
                  .22 * math.sin(2 * math.pi * k / 5)) for k in range(5)]
    for index, (entry, (x, y)) in enumerate(zip(selected, positions)):
        cfg = sim_utils.UsdFileCfg(usd_path=str(ASSET_ROOT / entry["usd"]))
        cfg.func(f"/World/TransferredAsset_{index}_{entry['name']}", cfg,
                 translation=(x, y, .001))
    camera = Camera(CameraCfg(
        prim_path="/World/ShowcaseCamera", update_period=0.0,
        height=720, width=960, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
    ))
    sim.reset()
    stem = f"isaac_real2sim_assets_{args.group}"
    raw = output / f"{stem}.raw.mp4"
    final = output / f"{stem}.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (960, 720))
    if not writer.isOpened():
        raise RuntimeError(f"could not open {raw}")
    for frame_index in range(args.frames):
        phase = frame_index / max(args.frames - 1, 1)
        azimuth = math.radians(-65 + 130 * phase)
        eye = torch.tensor([[.92 * math.cos(azimuth), .92 * math.sin(azimuth), .72]], device=sim.device)
        target = torch.tensor([[0.0, 0.0, .02]], device=sim.device)
        camera.set_world_poses_from_view(eye, target)
        for _ in range(round(120 / args.fps)):
            sim.step()
            camera.update(sim.get_physics_dt())
        rgb = camera.data.output["rgb"][0]
        if rgb.device.type != "cpu":
            rgb = rgb.cpu()
        frame = cv2.cvtColor(rgb.numpy()[:, :, :3], cv2.COLOR_RGB2BGR)
        writer.write(frame)
        if frame_index % args.fps == 0:
            print(f"rendered {frame_index + 1}/{args.frames}", flush=True)
    writer.release()
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(final)], check=True)
    raw.unlink()
    metadata = {"path": str(final), "renderer": "Isaac Lab / Isaac Sim",
                "objects": [entry["name"] for entry in selected],
                "source_registry": str(ASSETS / "registry.json"),
                "other_scene_objects": "neutral ground and dome light only",
                "frames": args.frames, "fps": args.fps,
                "geometry_status": "estimated radial profiles and metric sizes; video-derived visible textures"}
    (output / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(final, flush=True)
    if args.batch_exit:
        os._exit(0)
    simulation_app.close()


if __name__ == "__main__":
    main()
