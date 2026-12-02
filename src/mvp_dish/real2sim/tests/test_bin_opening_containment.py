"""Opening-based `inside_bin` rule and the bin-frame transform used by the outer-rectangle rule."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reset_manager.geometry import (bin_opening_containment, projected_bin_containment,  # noqa: E402
                                    round_bounds_xy, to_bin_frame)

UP = [1.0, 0.0, 0.0, 0.0]
# 30 x 40 cm inner opening, 1 cm walls, floor top 1 cm, rim 12 cm, bin bottom centre at (1, 2, 0.75)
OPENING = {"rim_z_m": 0.12, "floor_z_m": 0.01, "outer_half_xy_m": [0.16, 0.21],
           "inner_half_m": {"+x": [0.15, 0.15], "-x": [0.15, 0.15], "+y": [0.2, 0.2], "-y": [0.2, 0.2]}}
BIN = [1.0, 2.0, 0.75]
PLATE = [[0.0, 0.0], [0.08, 0.0], [0.12, 0.02]]  # 24 cm plate, 2 cm tall
CUP = [[0.0, 0.0], [0.03, 0.0], [0.04, 0.10]]


def tilt_about_x(deg):
    a = math.radians(deg) / 2
    return [math.cos(a), math.sin(a), 0.0, 0.0]


def obj(dx, dy, z, rings=PLATE, quat=UP):
    return {"xyz": [BIN[0] + dx, BIN[1] + dy, BIN[2] + z], "quat_wxyz": quat, "rings": rings}


def judge(objects, index=0, yaw=0.0):
    return bin_opening_containment(objects, index, BIN, yaw, OPENING)


def test_plate_flat_on_floor_passes():
    status, flags, _ = judge([obj(0.0, 0.0, 0.01)])
    assert (status, flags) == ("pass", [])


def test_plate_pushed_through_wall_fails_as_penetration():
    # centre inside, rim 4 cm past the +x inner wall below the rim
    status, flags, metrics = judge([obj(0.07, 0.0, 0.01)])
    assert status == "fail" and flags == ["wall_penetration"]
    assert metrics["wall_penetration_m"] > 0.03


def test_plate_leaning_on_rim_passes_with_flag():
    # tilted 30 degrees about x: low edge 2 cm above the floor, high edge 1.5 cm above the rim and 9 mm past
    # the +y inner wall; everything below the rim stays inside the walls
    status, flags, metrics = judge([obj(0.0, 0.115, 0.07, quat=tilt_about_x(30))])
    assert metrics["wall_penetration_m"] <= 0.005
    assert status == "pass" and "rim_resting" in flags


def test_centre_outside_outer_rectangle_fails():
    status, flags, _ = judge([obj(0.30, 0.0, 0.0)])
    assert (status, flags) == ("fail", ["centre_outside_bin"])


def test_plate_lying_on_top_of_rim_is_unknown_but_stack_passes():
    lying_on_rim = obj(0.0, 0.0, 0.125)
    assert judge([lying_on_rim])[:2] == ("unknown", ["above_rim"])
    cup_below = obj(0.0, 0.0, 0.01, rings=CUP)
    status, flags, _ = judge([lying_on_rim, cup_below])
    assert status == "pass" and "stacked_above_rim" in flags


def test_floor_penetration_fails():
    status, flags, _ = judge([obj(0.0, 0.0, -0.01)])
    assert (status, flags) == ("fail", ["wall_penetration"])


def test_yawed_bin_is_judged_in_its_own_frame():
    yaw = math.radians(30)
    # cup 10 cm along the bin's own +x axis (edge 1 cm from the wall); 13.5 cm would put it 2.5 cm into the wall
    for along, expected in ((0.10, "pass"), (0.135, "fail")):
        dx, dy = along * math.cos(yaw), along * math.sin(yaw)
        status, _, metrics = bin_opening_containment([obj(dx, dy, 0.01, rings=CUP)], 0, BIN, yaw, OPENING)
        assert status == expected and abs(metrics["centre_bin_frame_m"][0] - along) < 1e-3


def test_to_bin_frame_fixes_outer_rectangle_for_yawed_bin():
    # cup (4 cm radius) 15 cm along the +x axis of a bin yawed 40 degrees; outer half extents 16 x 21 cm
    yaw = math.radians(40)
    world = [BIN[0] + 0.15 * math.cos(yaw), BIN[1] + 0.15 * math.sin(yaw), BIN[2]]
    bounds_local = [[-0.04, -0.04, 0.0], [0.04, 0.04, 0.1]]
    low, high = [-0.16, -0.21], [0.16, 0.21]
    pos, quat = to_bin_frame(world, UP, BIN, yaw)
    assert abs(pos[0] - 0.15) < 1e-9 and abs(pos[1]) < 1e-9
    fixed = projected_bin_containment(round_bounds_xy(pos, quat, bounds_local), pos[:2], low, high, 0.015)
    assert fixed[0] == "unknown" and abs(fixed[1] - 0.03) < 1e-3  # rim 3 cm past the bin's +x side
    # the old check compared the world offset with an unrotated rectangle and missed the overhang
    rel = [world[0] - BIN[0], world[1] - BIN[1], world[2] - BIN[2]]
    old = projected_bin_containment(round_bounds_xy(rel, UP, bounds_local), rel[:2], low, high, 0.015)
    assert old[0] == "pass"


def test_small_wall_contact_passes_with_flag():
    # rim 6 mm into the +x wall (contact sinking under gripper force), well short of the 10 mm tolerance
    status, flags, metrics = judge([obj(0.036, 0.0, 0.01)])
    assert status == "pass" and "wall_contact" in flags and 0.004 < metrics["wall_penetration_m"] < 0.008
