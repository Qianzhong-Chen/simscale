"""H1 review sheet: real vs simulated appearance of every asset in its solo episode's first frame.

Per identity: crops of the real and simulated top view around the labelled box, and of the wrist view
where the real SAM mask is largest (same crop window in real and sim, since the cameras match).

    ~/miniforge3/envs/yam_lab/bin/python asset_gallery.py <run dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
OUT = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real")
MEAS = OUT / "measure"
FRAMES = OUT / "s0_frames"
SIM_KEY = {"top": "top_camera", "left": "left_camera", "right": "right_camera"}


def mask(sid, idx, view):
    p = MEAS / "masks" / f"{sid}_{idx}_{view}.npy"
    return np.unpackbits(np.load(p))[:480 * 640].reshape(480, 640).astype(bool) if p.exists() else None


def crop(img, box, size=200):
    x0, y0, x1, y1 = box
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.75 + 8
    a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
    c, d = int(min(cx + half, 639)), int(min(cy + half, 479))
    return cv2.resize(img[b:d, a:c], (size, size))


def main() -> None:
    run = Path(sys.argv[1])
    labels = json.loads((ASSETS / "metadata/first_frame_labels.json").read_text())
    catalog = {a["id"]: a for a in json.loads((ASSETS / "catalog.json").read_text())["assets"]}
    sim_dirs = {}
    for ep in sorted(run.glob("*/episode_*")):
        if (ep / "first_top_camera.png").exists():
            s = json.loads((ep / "asset.json").read_text())["source"]
            sim_dirs.setdefault(s["episode_id"].removeprefix("episode_20261116_"), (ep, s["group"]))
    rows = []
    for ident, info in labels["identities"].items():
        sid = info["solo"]
        if sid not in sim_dirs:
            continue
        ep, group = sim_dirs[sid]
        idx = next(i for i, it in enumerate(labels["episodes"][sid]) if it[0] == ident)
        tiles = []
        views = ["top"]
        wrist = [(v, mask(sid, idx, v)) for v in ("left", "right")]
        wrist = [(v, m) for v, m in wrist if m is not None and m.sum() > 300]
        if wrist:
            views.append(max(wrist, key=lambda vm: vm[1].sum())[0])
        for v in views:
            m = mask(sid, idx, v)
            ys, xs = np.nonzero(m)
            box = (xs.min(), ys.min(), xs.max(), ys.max())
            real = cv2.imread(str(FRAMES / f"{group}_{sid}_{v}_first.png"))
            sim = cv2.imread(str(ep / f"first_{SIM_KEY[v]}.png"))
            for img, tag in ((real, "real"), (sim, "sim")):
                t = crop(img, box)
                cv2.putText(t, f"{tag} {v}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                tiles.append(t)
        while len(tiles) < 4:
            tiles.append(np.zeros((200, 200, 3), np.uint8))
        g = catalog[ident]["geometry"]
        dims = (f'{2 * g["rim_radius_m"] * 100:.1f}cm x h{g["height_m"] * 100:.1f}' if "rim_radius_m" in g
                else f'{g["length_m"] * 100:.0f}x{g["width_m"] * 100:.0f}x{g["height_m"] * 100:.0f}cm')
        label = np.full((200, 170, 3), 255, np.uint8)
        for k, line in enumerate([ident, dims, f'{catalog[ident]["physics"]["mass_kg"]:.2f} kg prior']):
            cv2.putText(label, line, (4, 30 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        rows.append(np.concatenate([label] + tiles, 1))
    out = run / "asset_gallery.jpg"
    cv2.imwrite(str(out), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out, len(rows), "identities")


if __name__ == "__main__":
    main()
