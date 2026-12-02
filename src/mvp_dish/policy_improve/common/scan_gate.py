"""Black-bin scan gate for collected sim data (pim-object, 2026-11-17). Every training export must pass it.

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/common/scan_gate.py <record_dir> [<record_dir> ...]
        [--every 10] [--workers 16] [--report out.json] [--allow-warn]

For each exported episode (<record_dir>/place_the_mixed_dishes_into_the_plastic_bin/episode_*/):
  - frame 0 of the top camera goes through bin_colour_check (the same detector as the record_runner guard):
    black = bin floor dark > 0.5 and bin-coloured < 0.1; flat = not black and floor texture < 2.5 (the v2 bins'
    fallback colour after a primvar-bind failure: untextured, possibly the right mean colour); warn = not black and
    (bin-coloured < 0.5 or flat);
  - every --every-th top frame is measured as well, and an episode whose bin floor is black in >= 90% of the sampled
    frames is reported as black_later (a bin that turns black mid-episode; grippers or dark plates over the floor
    give short dark spells only).
Exit 0 = PASS (no black, flat, black_later or warn); 1 = FAIL (any black, flat or black_later); 2 = warn only (a
wrong-colour bin with texture; review the listed episodes; --allow-warn turns this into a pass). The report lists every
flagged episode with its numbers. The detector only covers the bin; it is not a general render check.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bin_colour_check import BLACK_COLOURED_FRAC, BLACK_DARK_FRAC, _inside, bin_colour_check, bin_floor_polygon  # noqa: E402

TASK_DIR = "place_the_mixed_dishes_into_the_plastic_bin"
_HERE = os.path.dirname(os.path.abspath(__file__))
# repo-relative detector path in reports (never a /home/<user> path; CLAUDE.md), plus its sha256
DETECTOR_REL = os.path.relpath(os.path.join(_HERE, "bin_colour_check.py"), os.path.abspath(os.path.join(_HERE, *[".."] * 4)))
DETECTOR_SHA = __import__("hashlib").sha256(open(os.path.join(_HERE, "bin_colour_check.py"), "rb").read()).hexdigest()


def scan_episode(args: tuple[str, int]) -> dict:
    d, every = args
    sim = json.load(open(os.path.join(d, "metadata.json")))["sim"]
    bin_, cam = sim["scene"]["bin"], sim["camera_config"]["top"]
    cap = cv2.VideoCapture(os.path.join(d, "top_camera-images-rgb.mp4"))
    ok, f0 = cap.read()
    if not ok:
        return {"episode": os.path.basename(d), "dir": d, "error": "cannot read top_camera video"}
    r0 = bin_colour_check(f0, bin_, cam)
    mask = _inside(bin_floor_polygon(bin_, cam), *f0.shape[:2])
    blue = bin_.get("asset_id") == "blue_crate"
    sampled, black_frames, i, f = 0, 0, 0, f0
    while ok:
        if i % every == 0:
            px = f[mask].astype(int)
            b, g, r = px[:, 0], px[:, 1], px[:, 2]
            mx = np.maximum(np.maximum(r, g), b)
            col = ((b > 120) & (b > r + 50) & (b > g + 20)) if blue else ((mx >= 90) & (abs(b - r) < 30) & (abs(g - r) < 30))
            sampled += 1
            black_frames += int((mx < 45).mean() > BLACK_DARK_FRAC and col.mean() < BLACK_COLOURED_FRAC)
        i += 1
        ok, f = cap.read()
    n = i
    frac = float(black_frames) / max(sampled, 1)
    return {"episode": os.path.basename(d), "dir": d, "scene_id": sim.get("scene_id"), "bin": bin_.get("asset_id"),
            "frames": n, "frame0": {k: r0.get(k) for k in ("black", "flat", "warn", "dark", "coloured", "texture", "n_px")},
            "black_frame_fraction": round(frac, 3), "black_later": bool((not r0["black"]) and frac >= 0.9),
            "batch": (sim.get("batch") or {}).get("output_dir", "").split("/runs/")[-1]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("record_dirs", nargs="+")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--report")
    ap.add_argument("--allow-warn", action="store_true")
    a = ap.parse_args()
    eps = []
    for rd in a.record_dirs:
        found = sorted(glob.glob(os.path.join(rd, TASK_DIR, "episode_*")))
        if not found:
            print(f"scan_gate: no exported episodes under {rd}/{TASK_DIR}", file=sys.stderr)
            return 1
        eps += found
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(scan_episode, [(e, a.every) for e in eps], chunksize=1))
    err = [r for r in rows if "error" in r]
    black = [r for r in rows if r.get("frame0", {}).get("black")]
    flat = [r for r in rows if r.get("frame0", {}).get("flat")]
    later = [r for r in rows if r.get("black_later")]
    warn = [r for r in rows if r.get("frame0", {}).get("warn") and not r.get("frame0", {}).get("flat")]
    verdict = "FAIL" if (black or flat or later or err) else ("WARN" if warn and not a.allow_warn else "PASS")
    summary = {"verdict": verdict, "record_dirs": a.record_dirs, "episodes": len(rows), "black_frame0": len(black), "flat_frame0": len(flat),
               "black_later": len(later), "warn": len(warn), "errors": len(err), "every": a.every,
               "detector": DETECTOR_REL, "detector_sha256": DETECTOR_SHA,
               "flagged": [r for r in rows if r in black or r in flat or r in later or r in warn or r in err]}
    if a.report:
        json.dump({**summary, "rows": rows}, open(a.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "flagged"}))
    for r in summary["flagged"]:
        print("FLAG", r.get("episode"), r.get("batch"), r.get("bin"), r.get("frame0"), r.get("black_frame_fraction"), r.get("error", ""))
    return {"PASS": 0, "FAIL": 1, "WARN": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
