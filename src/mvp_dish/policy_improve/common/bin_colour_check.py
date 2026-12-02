"""First-frame bin colour check (pim-object, 2026-11-17). The same detector as scan.py, one function per frame.

    from bin_colour_check import bin_colour_check
    r = bin_colour_check(top_rgb_or_bgr, scene["bin"], camera_config["top"], bgr=True)
    if r["black"]: abort the process before recording (all bins of a black process are black)

Inputs:
  frame:   HxWx3 uint8 top-camera image (640x480 in our setup), BGR (OpenCV) by default, or RGB with bgr=False.
  bin_:    sim.scene.bin dict: position_m, yaw_rad, opening{floor_z_m, inner_half_m{+x,-x,+y,-y}}, asset_id.
  cam:     sim.camera_config.top dict: pos (world), rot_wxyz (camera->world, ROS convention), K.
Method: project the bin's inner floor (70% of the inner half-extents, floor_z + 5 mm) into the image, then measure:
  dark     = fraction of floor pixels with max(R,G,B) < 45
  coloured = fraction of bin-coloured floor pixels: blue_crate -> B > 120, B > R + 50, B > G + 20;
             gray_bin -> max >= 90, |B-R| < 30, |G-R| < 30
  texture  = std of the high-pass luminance (L - GaussianBlur(L, sigma 3 px)) inside the floor
Verdict: black = dark > 0.5 and coloured < 0.1.
         flat  = not black and texture < 2.5: the bin renders its flat fallback colour (v2 bins, primvar-bind failure);
                 a flat gray tub keeps the gray colour (the fallback is its mean colour), so only texture catches it.
         warn  = not black and (coloured < 0.5 or flat)   (record_runner guard v2 aborts on warn with the floor in view)
Measured at frame 0 on 364 episodes (objrs_v1 258, scenario 106):
  black episodes   dark 1.00, coloured 0.00 (33 episodes)
  normal episodes  dark <= 0.13, coloured >= 0.84
Texture (2026-11-17, v2 bins): normal >= 3.22 (gray) / >= 4.16 (crate) on mp4 frame 0 of 390 episodes, >= 3.76 / 4.69 on
the runner's lossless first frames; flat v2 crate (cap_085952_v5, 6 episodes) 1.02-1.78. No flat gray tub observed yet.
Use it at frame 0, before the robot moves; later frames can be occluded by the black grippers or dark plates.
"""
from __future__ import annotations

import math

import numpy as np

DARK_MAX = 45
BLACK_DARK_FRAC = 0.5
BLACK_COLOURED_FRAC = 0.1
WARN_COLOURED_FRAC = 0.5
FLAT_TEXTURE_MAX = 2.5


def _quat_R(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def bin_floor_polygon(bin_: dict, cam: dict) -> np.ndarray:
    R = _quat_R(*cam["rot_wxyz"]); C = np.asarray(cam["pos"], float); K = np.asarray(cam["K"], float)
    px, py, pz = bin_["position_m"]; yaw = bin_.get("yaw_rad", 0.0); op = bin_["opening"]; ih = op["inner_half_m"]
    hx = min(ih["+x"][0], ih["-x"][0]) * 0.7; hy = min(ih["+y"][0], ih["-y"][0]) * 0.7; zf = op["floor_z_m"] + 0.005
    c, s = math.cos(yaw), math.sin(yaw); pts = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        lx, ly = sx * hx, sy * hy
        w = np.array([px + c * lx - s * ly, py + s * lx + c * ly, pz + zf])
        pc = R.T @ (w - C); uv = K @ (pc / pc[2]); pts.append(uv[:2])
    return np.round(np.array(pts)).astype(np.int32)


def _inside(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2  # yam_lab env has OpenCV
    m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [poly], 1); return m.astype(bool)


def bin_colour_check(frame: np.ndarray, bin_: dict, cam: dict, bgr: bool = True) -> dict:
    poly = bin_floor_polygon(bin_, cam); h, w = frame.shape[:2]
    mask = _inside(poly, h, w)
    px = frame[mask].astype(int)
    if len(px) == 0:
        return {"black": False, "warn": True, "reason": "bin floor not in view", "dark": None, "coloured": None, "n_px": 0}
    b, g, r = (px[:, 0], px[:, 1], px[:, 2]) if bgr else (px[:, 2], px[:, 1], px[:, 0])
    mx = np.maximum(np.maximum(r, g), b)
    dark = float((mx < DARK_MAX).mean())
    if bin_.get("asset_id") == "blue_crate":
        coloured = float(((b > 120) & (b > r + 50) & (b > g + 20)).mean())
    else:
        coloured = float(((mx >= 90) & (np.abs(b - r) < 30) & (np.abs(g - r) < 30)).mean())
    black = dark > BLACK_DARK_FRAC and coloured < BLACK_COLOURED_FRAC
    import cv2
    f = frame.astype(np.float32)
    lum = (0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]) if bgr else (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])
    texture = float((lum - cv2.GaussianBlur(lum, (0, 0), 3))[mask].std())
    flat = (not black) and texture < FLAT_TEXTURE_MAX
    warn = (not black) and (coloured < WARN_COLOURED_FRAC or flat)
    return {"black": black, "warn": warn, "flat": flat, "dark": round(dark, 3), "coloured": round(coloured, 3),
            "texture": round(texture, 2), "n_px": int(len(px)), "poly": poly.tolist()}
