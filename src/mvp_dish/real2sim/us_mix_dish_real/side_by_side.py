"""Time-aligned real vs simulated top-camera video for one scene (sim rollout chosen by repeat).

    ~/miniforge3/envs/yam_lab/bin/python side_by_side.py <run dir> <short episode id> [repeat] [out.mp4]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")


def main() -> None:
    run, sid = Path(sys.argv[1]), sys.argv[2]
    rep = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else run / "side_by_side" / f"{sid}_rep{rep}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    sim_dir = None
    for ep in sorted(run.glob("*/episode_*")):
        if not (ep / "result.json").exists():
            continue
        src = json.loads((ep / "asset.json").read_text())["source"]
        if src["episode_id"].endswith(sid) or src["episode_id"].removeprefix("episode_20261116_") == sid:
            if src.get("repeat") == rep:
                sim_dir = ep
                break
    manifest = {e["episode_id"].removeprefix("episode_20261116_"): e for e in
                json.loads((ASSETS / "metadata/source_manifest.json").read_text())["episodes"]}
    ep = manifest[sid]
    result = json.loads((sim_dir / "result.json").read_text())
    real = cv2.VideoCapture(ep["cameras"]["top"]["video"])
    sim = cv2.VideoCapture(str(sim_dir / "video.mp4"))
    real_frames = []
    while True:
        ok, f = real.read()
        if not ok:
            break
        real_frames.append(f)
    real_frames = real_frames[::3]  # 30 -> 10 fps
    sim_frames = []
    while True:
        ok, f = sim.read()
        if not ok:
            break
        sim_frames.append(cv2.resize(f[240:720], (640, 480)))
    n = max(len(real_frames), len(sim_frames))
    tmp = out.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 480))
    for k in range(n):
        r = real_frames[min(k, len(real_frames) - 1)].copy()
        s = sim_frames[min(k, len(sim_frames) - 1)].copy()
        cv2.putText(r, f"REAL {ep['group']} {sid[:6]}  {k / 10:.1f}s" + (" (ended)" if k >= len(real_frames) else ""),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(s, f"SIM rep {rep} {result['verifier']['status']}  {k / 10:.1f}s" + (" (ended)" if k >= len(sim_frames) else ""),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        writer.write(np.concatenate([r, s], 1))
    writer.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    tmp.unlink()
    print(out)


if __name__ == "__main__":
    main()
