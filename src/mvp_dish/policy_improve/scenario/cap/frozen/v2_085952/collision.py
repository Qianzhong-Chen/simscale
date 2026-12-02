"""Coarse gripper-vs-bin clearance check for CaP planning (no physics): sample points on the gripper housing,
fingers and wrist-camera bracket (link_6 frame, from the robot USD collision extents and the jam wrist-camera pose),
transform them with FK and test them against the bin's outer box (bin frame, inflated by a margin) and the table.
"""
from __future__ import annotations

import math

import numpy as np

import kinematics as K

# link_6-frame sample points: housing (z 0..0.06, |x|,|y| <= 0.045), finger roots and fingertips (pads sit at
# y = -0.044; fingers open to x = +-0.048), wrist camera + bracket (+y side, ~7 cm off the axis).
_pts = []
for x in (-0.04, 0.04):
    for y in (-0.045, 0.045):
        for z in (0.0, 0.055):
            _pts.append((x, y, z))
for x in (-0.05, 0.05):
    for y in (-0.048, -0.02):
        for z in (0.07, 0.11, 0.145):
            _pts.append((x, y, z))
for x in (-0.025, 0.025):
    for z in (0.03, 0.075):
        _pts.append((x, 0.085, z))
GRIPPER_POINTS = np.asarray(_pts, dtype=np.float64)
TIP_POINTS = GRIPPER_POINTS[GRIPPER_POINTS[:, 2] > 0.14]


def gripper_points_env(q, base):
    T = K.fk(q)
    return (T[:3, :3] @ GRIPPER_POINTS.T).T + T[:3, 3] + np.asarray(base)


def bin_clearance(q, base, bin_pos, bin_yaw, bin_half_xy, rim_z_rel, margin=0.015, skip_tips=False):
    """Smallest signed clearance (m) of the gripper sample points from the bin's outer box (negative = inside)."""
    P = gripper_points_env(q, base)
    if skip_tips:
        P = P[GRIPPER_POINTS[:, 2] <= 0.14]
    c, s = math.cos(-bin_yaw), math.sin(-bin_yaw)
    d = P - np.asarray(bin_pos)
    xb = c * d[:, 0] - s * d[:, 1]
    yb = s * d[:, 0] + c * d[:, 1]
    zb = d[:, 2]
    hx, hy = bin_half_xy
    # distance outside the box (positive) per axis; inside the box all are negative
    ox = np.abs(xb) - (hx + margin)
    oy = np.abs(yb) - (hy + margin)
    oz = zb - (rim_z_rel + margin)
    outside = np.maximum(np.maximum(ox, oy), oz)
    return float(outside.min())


def table_clearance(q, base, table_z):
    P = gripper_points_env(q, base)
    return float(P[:, 2].min() - table_z)
