"""CPU regression test of the shared bin detector (bin_colour_check.py, v3: black + flat) on every collected set.
pim-object, 2026-11-17.

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/common/test_bin_colour_check.py

Frame 0 of the top-camera mp4 of every exported episode is checked against its known class:
  black  objrs_v1 + rs_vla_v1 superseded_black_bins/ (v1 bins, primvar-bind failure -> (0,0,0))     -> verdict black
  flat   cap_085952_v5 superseded_flat_bins/ (v2 bins, primvar-bind failure -> fallback colour)       -> verdict flat
  normal every other exported episode of objrs_v1(+recollect), rs_vla_v1(+recollect), cap_*_v1/v2/v5 -> ok
Prints the margins (normal texture min vs 2.5, flat texture max) and exits 1 on any misclassification.
A set that does not exist (yet) is skipped with a note.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bin_colour_check import FLAT_TEXTURE_MAX, bin_colour_check  # noqa: E402

P = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve"
TASK = "place_the_mixed_dishes_into_the_plastic_bin"
SETS = [  # (folder, expected class)
    (f"{P}/object/objrs_v1/superseded_black_bins", "black"), (f"{P}/scenario/rs_vla_v1/superseded_black_bins", "black"),
    (f"{P}/scenario/cap_085952_v5/superseded_flat_bins", "flat"),
    (f"{P}/object/objrs_v1", "ok"), (f"{P}/object/objrs_v1_recollect", "ok"),
    (f"{P}/scenario/rs_vla_v1", "ok"), (f"{P}/scenario/rs_vla_v1_recollect", "ok"),
    (f"{P}/scenario/cap_085952_v1", "ok"), (f"{P}/scenario/cap_085952_v2", "ok"),
    (f"{P}/scenario/cap_091502_v1", "ok"), (f"{P}/scenario/cap_091502_v2", "ok"),
    (f"{P}/scenario/cap_085952_v5", "ok"), (f"{P}/scenario/cap_091502_v5", "ok"),
]


def verdict(r: dict) -> str:
    return "black" if r["black"] else ("flat" if r.get("flat") else ("warn" if r["warn"] else "ok"))


def main() -> int:
    bad, tex = [], {"ok": [], "flat": []}
    counts = {}
    for folder, expect in SETS:
        eps = sorted(glob.glob(f"{folder}/{TASK}/episode_*"))
        if not eps:
            print(f"skip (no exported episodes): {folder}")
            continue
        c = {}
        for e in eps:
            sim = json.load(open(f"{e}/metadata.json"))["sim"]
            ok, f = cv2.VideoCapture(f"{e}/top_camera-images-rgb.mp4").read()
            if not ok:
                bad.append((e, "unreadable video"))
                continue
            r = bin_colour_check(f, sim["scene"]["bin"], sim["camera_config"]["top"])
            v = verdict(r)
            c[v] = c.get(v, 0) + 1
            if expect in tex and not r["black"]:
                tex[expect].append(r["texture"])
            if v != expect:
                bad.append((e, f"expected {expect}, got {v} (dark {r['dark']}, coloured {r['coloured']}, texture {r.get('texture')})"))
        counts[os.path.relpath(folder, P)] = c
        print(f"{os.path.relpath(folder, P):45s} expect {expect:5s} {c}")
    if tex["ok"]:
        print(f"normal texture min {min(tex['ok']):.2f} (margin to {FLAT_TEXTURE_MAX}: {min(tex['ok']) - FLAT_TEXTURE_MAX:+.2f})")
    if tex["flat"]:
        print(f"flat texture max {max(tex['flat']):.2f} (margin to {FLAT_TEXTURE_MAX}: {FLAT_TEXTURE_MAX - max(tex['flat']):+.2f})")
    for e, why in bad:
        print("FAIL", e, why)
    print("ALL CHECKS PASSED" if not bad else f"{len(bad)} CHECK(S) FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
