"""Render the cumulative real-to-sim library in one Isaac Sim walkaround scene.

Includes both reconstruction methods for manipulated objects, but only SAM 3D
bins. The A/B test's construction arm is excluded. All assets are present in
one non-overlapping ground layout throughout the video.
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
parser.add_argument("--output-dir", type=Path, default=None)
parser.add_argument("--preview", action="store_true", help="Render one overview frame")
parser.add_argument("--snapshots", action="store_true", help="Render one isolated PNG per catalog asset")
parser.add_argument("--batch-exit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import cv2  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from pxr import UsdGeom  # noqa: E402

ASSET_ROOT = Path("/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim")
OUTPUT_ROOT = Path("/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim")
OUTPUT = args.output_dir or OUTPUT_ROOT / "full_asset_walkaround"
WIDTH, HEIGHT, FPS = 1600, 900, 12


def inventory() -> tuple[list[dict], list[dict]]:
    active = json.loads((ASSET_ROOT / "objects/real2sim/catalog.json").read_text())["assets"]
    objects = [{**entry, "kind": "object"} for entry in active if entry["kind"] == "object"]
    bins = [{**entry, "kind": "bin"} for entry in active if entry["kind"] == "bin"]
    if (len(objects), len(bins)) != (92, 9):
        raise ValueError(f"Unexpected library size: {len(objects)} objects, {len(bins)} bins")
    return objects, bins


def layout(objects: list[dict], bins: list[dict]) -> list[dict]:
    # A 10-column showroom. The bin row sits beyond the closest object row.
    placed = []
    for index, entry in enumerate(objects):
        col, row = index % 10, index // 10
        placed.append({**entry, "position_m": [round((col - 4.5) * .34, 4),
                                               round((row - 4.5) * .34, 4), .002]})
    for index, entry in enumerate(bins):
        placed.append({**entry, "position_m": [round((index - 4) * .52, 4), -2.25, .002]})
    for i, a in enumerate(placed):
        ax, ay, _ = a["position_m"]
        ab = a["bounds_m"]
        for b in placed[:i]:
            bx, by, _ = b["position_m"]
            bb = b["bounds_m"]
            separated = (ax + ab[1][0] + .025 < bx + bb[0][0]
                         or bx + bb[1][0] + .025 < ax + ab[0][0]
                         or ay + ab[1][1] + .025 < by + bb[0][1]
                         or by + bb[1][1] + .025 < ay + ab[0][1])
            if not separated:
                raise ValueError(f"Asset footprints overlap: {a['id']} and {b['id']}")
    return placed


def camera_pose(frame: int, preview: bool) -> tuple[float, float, float, float, float]:
    if preview or frame < 144:
        phase = 0 if preview else frame / 144
        angle = 2 * math.pi * phase - math.pi / 2
        radius, height = 8.25, 5.3 + .5 * math.sin(2 * math.pi * phase)
        return radius * math.cos(angle), radius * math.sin(angle), height, 0., -.3
    # Four closer passes around quadrants, while the complete collection stays
    # in the same scene. This exposes rim profiles and bin wall height.
    close = frame - 144
    quadrant = min(close // 48, 3)
    phase = (close % 48) / 48
    targets = [(-.85, -.8), (.85, -.8), (.85, .9), (-.85, .9)]
    tx, ty = targets[quadrant]
    angle = math.radians(-120 + 90 * phase + quadrant * 90)
    radius = 3.8
    return tx + radius * math.cos(angle), ty + radius * math.sin(angle), 2.5, tx, ty


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    objects, bins = inventory()
    placed = layout(objects, bins)
    metadata = {"renderer": "Isaac Lab / Isaac Sim", "scene": "single ground layout",
                "object_count": len(objects), "bin_count": len(bins),
                "selection": "all cumulative/accepted objects, A/B Team A only, SAM 3D bins only",
                "assets": placed, "fps": FPS, "resolution": [WIDTH, HEIGHT]}
    (OUTPUT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, render_interval=1,
                                                    device=args.device))
    floor = sim_utils.CuboidCfg(
        size=(7.0, 7.0, .02),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.36, .36, .34),
                                                    roughness=.92))
    floor.func("/World/ShowroomGround", floor, translation=(0, -.2, -.01))
    light = sim_utils.DomeLightCfg(intensity=1800, color=(1., .98, .95))
    light.func("/World/ShowroomLight", light)
    for index, asset in enumerate(placed):
        cfg = sim_utils.UsdFileCfg(usd_path=asset["usd"])
        cfg.func(f"/World/Asset_{index:03d}", cfg, translation=tuple(asset["position_m"]))
        if index % 20 == 19:
            print(f"Loaded {index + 1}/{len(placed)} assets", flush=True)
    camera_size = (900, 900) if args.snapshots else (WIDTH, HEIGHT)
    camera = Camera(CameraCfg(
        prim_path="/World/ShowroomCamera", update_period=0.0,
        height=camera_size[1], width=camera_size[0], data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24., horizontal_aperture=20.955),
    ))
    sim.reset()
    if args.snapshots:
        catalog = json.loads((ASSET_ROOT / "objects/real2sim/catalog.json").read_text())["assets"]
        indexed = {(item["batch"], item["id"]): (index, item)
                   for index, item in enumerate(placed)}
        stage = omni.usd.get_context().get_stage()
        prims = [UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/Asset_{i:03d}"))
                 for i in range(len(placed))]
        for prim in prims:
            prim.MakeInvisible()
        for count, item in enumerate(catalog):
            index, placement = indexed[(item["batch"], item["id"])]
            prims[index].MakeVisible()
            x, y, _ = placement["position_m"]
            bounds = placement["bounds_m"]
            span = max(bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1])
            height = bounds[1][2] - bounds[0][2]
            distance = max(.36, 3.1 * span)
            camera.set_world_poses_from_view(
                torch.tensor([[x + distance * .62, y - distance * .78,
                               max(.24, 1.8 * height)]], device=sim.device),
                torch.tensor([[x, y, max(.015, .4 * height)]], device=sim.device))
            sim.step()
            camera.update(sim.get_physics_dt())
            rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            path = Path(item["snapshot"])
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(path)
            prims[index].MakeInvisible()
            if count % 20 == 19:
                print(f"Rendered {count + 1}/{len(catalog)} snapshots", flush=True)
        if args.batch_exit:
            os._exit(0)
        app.close()
        return
    frames = 1 if args.preview else 336
    raw = OUTPUT / "all_assets_walkaround.raw.mp4"
    final = OUTPUT / "all_assets_walkaround.mp4"
    writer = None
    if not args.preview:
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                 (WIDTH, HEIGHT))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write {raw}")
    for frame_index in range(frames):
        ex, ey, ez, tx, ty = camera_pose(frame_index, args.preview)
        camera.set_world_poses_from_view(
            torch.tensor([[ex, ey, ez]], device=sim.device),
            torch.tensor([[tx, ty, .03]], device=sim.device))
        sim.step()
        camera.update(sim.get_physics_dt())
        rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if args.preview:
            cv2.imwrite(str(OUTPUT / "overview_preview.png"), image)
        else:
            writer.write(image)
        if frame_index % 24 == 0:
            print(f"Rendered {frame_index + 1}/{frames}", flush=True)
    if writer is not None:
        writer.release()
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(raw), "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)],
                       check=True)
        raw.unlink()
        print(final, flush=True)
    if args.batch_exit:
        os._exit(0)
    app.close()


if __name__ == "__main__":
    main()
