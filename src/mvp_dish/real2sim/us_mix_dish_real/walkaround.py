"""All-asset walkaround: Isaac 360-degree orbit of every us_mix_dish_real asset next to its real views.

Each asset is spawned on a neutral floor, settles under gravity (a tipped or sunken asset is visible),
and is orbited once; the right panel shows the same physical object in the real first frame (top
camera crop + the wrist view with the largest mask). A final segment orbits the whole set.

    ~/miniforge3/envs/yam_lab/bin/python walkaround.py --headless --enable_cameras [--include-superseded]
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
parser.add_argument("--catalog", type=Path,
                    default=Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/catalog.json"))
parser.add_argument("--out", type=Path, default=Path(
    "/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/asset_walkaround/all_assets_walkaround.mp4"))
parser.add_argument("--include-superseded", action="store_true", help="also show bins replaced by a newer version")
parser.add_argument("--frames", type=int, default=60, help="frames per 360-degree orbit")
parser.add_argument("--fps", type=int, default=20)
parser.add_argument("--ids", nargs="*", help="render only these asset ids (exposure tests)")
parser.add_argument("--dome", type=float, default=450.0, help="dome light intensity")
parser.add_argument("--sun", type=float, default=700.0, help="distant light intensity")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402

OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
FRAMES, MEAS = OUT / "s0_frames", OUT / "measure"
LABELS = json.loads((args.catalog.parent / "metadata/first_frame_labels.json").read_text())["episodes"]
R, PANEL_W = 720, 480


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 24, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def crop_box(img: np.ndarray, box, margin: float = 0.35) -> np.ndarray:
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin + 8, (y1 - y0) * margin + 8
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(img.shape[1], x1 + mx)), int(min(img.shape[0], y1 + my))
    return img[y0:y1, x0:x1]


def reference_panel(asset: dict) -> np.ndarray:
    sid = asset["source"]["solo_episode"]
    base = asset.get("supersedes", asset["id"])
    idx = next(i for i, item in enumerate(LABELS[sid]) if item[0] == base)
    top = cv2.imread(str(next(FRAMES.glob(f"*_{sid}_top_first.png"))))
    top_crop = crop_box(top, LABELS[sid][idx][1])
    if asset.get("source", {}).get("sam3d_view"):
        wrist = cv2.imread(asset["source"]["sam3d_view"]["image"])
        wrist_title = f"SAM 3D source view ({asset['source']['sam3d_view']['frame'].rsplit('_', 1)[1]} wrist)"
    else:
        best = None
        for view in ("left", "right"):
            p = MEAS / "masks" / f"{sid}_{idx}_{view}.npy"
            if p.exists():
                m = np.unpackbits(np.load(p))[:480 * 640].reshape(480, 640).astype(bool)
                if best is None or m.sum() > best[1].sum():
                    best = (view, m)
        if best is None:
            wrist, wrist_title = np.full((300, 480, 3), 24, np.uint8), "no wrist view"
        else:
            view, m = best
            ys, xs = np.nonzero(m)
            wrist = crop_box(cv2.imread(str(next(FRAMES.glob(f"*_{sid}_{view}_first.png")))),
                             (xs.min(), ys.min(), xs.max(), ys.max()), 0.25)
            wrist_title = f"{view} wrist camera"
    panel = np.full((R, PANEL_W, 3), 24, np.uint8)
    cv2.putText(panel, f"REAL  episode {sid[:6]}", (12, 30), 0, 0.7, (255, 255, 255), 2)
    cv2.putText(panel, "top camera", (12, 62), 0, 0.5, (190, 190, 190), 1)
    panel[70:370] = fit(top_crop, PANEL_W, 300)
    cv2.putText(panel, wrist_title, (12, 400), 0, 0.5, (190, 190, 190), 1)
    panel[410:710] = fit(wrist, PANEL_W, 300)
    return panel


def describe(asset: dict) -> list[str]:
    lo, hi = np.array(asset["bounds_m"])
    ext = (hi - lo) * 100
    if asset["kind"] == "bin":
        size = f"{ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} cm"
    else:
        size = f"dia {max(ext[:2]):.1f} cm  h {ext[2]:.1f} cm"
    mass = asset["physics"]["mass_kg"]
    mass_txt = "kinematic in eval" if asset["kind"] == "bin" else f"{mass * 1000:.0f} g"
    return [f"SIM  {asset['id']}", f"{asset['class']}  {size}  {mass_txt}", asset["status"][:70]]


def main() -> None:
    catalog = json.loads(args.catalog.read_text())
    root = Path(catalog["root"])
    assets = [a for a in catalog["assets"] if args.include_superseded or not a.get("superseded_by")]
    if args.ids:
        assets = [a for a in assets if a["id"] in args.ids]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, render_interval=4, device=args.device))
    floor = sim_utils.CuboidCfg(size=(120, 120, .02), collision_props=sim_utils.CollisionPropertiesCfg(),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.42, .42, .41), roughness=.9))
    floor.func("/World/Floor", floor, translation=(0, 0, -.01))
    dome = sim_utils.DomeLightCfg(intensity=args.dome, color=(1, .98, .95))
    dome.func("/World/Dome", dome)
    sun = sim_utils.DistantLightCfg(intensity=args.sun, angle=2.0)
    sun.func("/World/Sun", sun, orientation=(0.88, 0.28, 0.12, 0.37))

    spacing = 1.6
    solo = []
    for i, a in enumerate(assets):
        cfg = sim_utils.UsdFileCfg(usd_path=str(root / a["usd"]))
        pos = (i * spacing, 0.0, 0.003)
        cfg.func(f"/World/Solo_{i:02d}", cfg, translation=pos)
        solo.append(pos)
    # group shot: bins side by side, objects in rows in front of them
    gx = -4.0
    bins = [a for a in assets if a["kind"] == "bin"]
    objs = [a for a in assets if a["kind"] != "bin"]
    for j, a in enumerate(bins):
        cfg = sim_utils.UsdFileCfg(usd_path=str(root / a["usd"]))
        cfg.func(f"/World/Group_bin_{j}", cfg, translation=(gx - 0.25, (j - (len(bins) - 1) / 2) * 0.62, 0.003))
    cols = 7
    for j, a in enumerate(objs):
        r, c = divmod(j, cols)
        cfg = sim_utils.UsdFileCfg(usd_path=str(root / a["usd"]))
        cfg.func(f"/World/Group_obj_{j:02d}", cfg,
                 translation=(gx + 0.22 + 0.3 * r, (c - (cols - 1) / 2) * 0.3, 0.003))
    # contact check: extra copies dropped into each bin (a large plate, then a cup on top of it)
    by_id = {a["id"]: a for a in assets}
    drops = (["jade_plate", "green_cup"], ["navy_plate", "orange_cup"])
    for j, (a, ids) in enumerate(zip(bins, drops)):
        bx, by = gx - 0.25, (j - (len(bins) - 1) / 2) * 0.62
        top = a["bounds_m"][1][2]
        for k, oid in enumerate(i for i in ids if i in by_id):
            cfg = sim_utils.UsdFileCfg(usd_path=str(root / by_id[oid]["usd"]))
            cfg.func(f"/World/Group_drop_{j}_{k}", cfg, translation=(bx, by, top + 0.04 + 0.14 * k))

    camera = Camera(CameraCfg(prim_path="/World/WalkCam", update_period=0, height=R, width=R, data_types=["rgb"],
                              spawn=sim_utils.PinholeCameraCfg(focal_length=24, horizontal_aperture=20.955)))
    sim.reset()
    for _ in range(240):  # settle 2 s
        sim.step()
    camera.update(sim.get_physics_dt())

    raw = args.out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (R + PANEL_W, R))
    steps = max(1, round(120 / args.fps))
    stills, segments, t = [], [], 0.0

    def orbit(center, dist, height, target_z, panel, lines, elev_deg=32.0, frames=args.frames):
        nonlocal t
        frames_out = []
        for k in range(-3, frames):  # 3 warm-up renders after the camera jumps
            ang = 2 * math.pi * max(k, 0) / frames - math.pi / 2
            el = math.radians(elev_deg)
            eye = [center[0] + dist * math.cos(el) * math.cos(ang), center[1] + dist * math.cos(el) * math.sin(ang),
                   target_z + dist * math.sin(el)]
            camera.set_world_poses_from_view(
                torch.tensor([[float(e) for e in eye]], dtype=torch.float32, device=sim.device),
                torch.tensor([[float(center[0]), float(center[1]), float(target_z)]], dtype=torch.float32, device=sim.device))
            for _ in range(steps):
                sim.step()
            camera.update(sim.get_physics_dt())
            if k < 0:
                continue
            rgb = camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for n, line in enumerate(lines):
                cv2.putText(img, line, (12, 30 + 26 * n), 0, 0.7 if n == 0 else 0.55, (0, 0, 0), 4)
                cv2.putText(img, line, (12, 30 + 26 * n), 0, 0.7 if n == 0 else 0.55, (255, 255, 255), 2 if n == 0 else 1)
            frame = np.concatenate([img, panel], 1)
            writer.write(frame)
            frames_out.append(frame)
        t += frames / args.fps
        return frames_out

    for i, a in enumerate(assets):
        lo, hi = np.array(a["bounds_m"])
        ext = hi - lo
        diag = float(np.linalg.norm(ext))
        start = t
        frames = orbit(solo[i], max(0.32, 1.75 * diag), ext[2], 0.45 * ext[2], reference_panel(a),
                       [f"[{i + 1}/{len(assets)}] " + describe(a)[0]] + describe(a)[1:])
        stills.append(frames[args.frames // 8])
        segments.append({"asset": a["id"], "usd": a["usd"], "start_s": start, "end_s": t})
        print(a["id"], f"{t:.1f}s", flush=True)
    group_panel = np.full((R, PANEL_W, 3), 24, np.uint8)
    for n, a in enumerate(assets):
        cv2.putText(group_panel, f"{n + 1:2d}. {a['id']}", (16, 40 + 34 * n), 0, 0.6, (230, 230, 230), 1)
    start = t
    orbit((gx + 0.3, 0.0), 2.2, 0.15, 0.06, group_panel, ["ALL ASSETS", f"{len(objs)} objects + {len(bins)} bins"],
          elev_deg=38.0, frames=args.frames * 2)
    segments.append({"asset": "all", "start_s": start, "end_s": t})
    writer.release()
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264",
                    "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(args.out)], check=True)
    raw.unlink()
    cols = 3
    rows = [np.concatenate(stills[r:r + cols] + [np.zeros_like(stills[0])] * (cols - len(stills[r:r + cols])), 1)
            for r in range(0, len(stills), cols)]
    sheet = np.concatenate(rows, 0)
    cv2.imwrite(str(args.out.with_suffix(".jpg")), cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2)))
    args.out.with_suffix(".json").write_text(json.dumps({
        "renderer": "Isaac Sim (RTX), neutral floor, dome + distant light", "catalog": str(args.catalog),
        "assets_settled_under_gravity_s": 2.0, "fps": args.fps, "segments": segments,
        "purpose": "H1 appearance/shape review; not an interaction or physical acceptance test"}, indent=2) + "\n")
    print(args.out, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
