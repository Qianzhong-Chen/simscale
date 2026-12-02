"""Layouts (real bin sides, bin-side placer, pick region) and demo-style grasp proposals."""
import glob
import json
import math

import numpy as np
import pytest
import torch

from conftest import AN_J, need

ARMS = torch.tensor([[0.2525, 0.305, 0.76], [0.2525, -0.305, 0.76]])
TABLE = 0.7517


def rows():
    return {r["id"]: r for r in json.loads(need(AN_J / "catalog_anj_v1.json").read_text())["assets"]}


def layouts(config, obj_id, bin_id, n=400, seed=0, modes=None):
    from anj.layout import sample_layouts_anj
    r = rows()
    ob = torch.tensor([r[obj_id]["bounds_m"]] * n)
    bb = torch.tensor([r[bin_id]["bounds_m"]] * n)
    out = sample_layouts_anj(ob, bb, config["env"]["layout"], ARMS, table_z=TABLE,
                             generator=torch.Generator().manual_seed(seed), modes=modes)
    return (ob, bb) + out


@pytest.mark.parametrize("obj_id,bin_id", [("orange_cup", "gray_bin_sam3d_v2"), ("navy_plate", "blue_crate_sam3d_v2"),
                                           ("green_bowl", "gray_bin_sam3d_v2"), ("jade_plate", "gray_bin_sam3d_v2")])
def test_layout_bin_side_arm_and_pick_region(config, obj_id, bin_id):
    from anj.layout import rect_distance
    lay = config["env"]["layout"]
    ob, bb, obj, bins, yaw, arm, mode = layouts(config, obj_id, bin_id)
    names = list(lay["bin_modes"])
    expected_arm = torch.tensor([lay["bin_modes"][names[m]]["arm"] for m in mode.tolist()])
    assert torch.equal(arm, expected_arm)  # centre and right bins -> right arm, left bin -> left arm
    assert (mode != names.index("left")).logical_or(arm == 0).all()
    sign = torch.where(arm == 0, 1., -1.)
    radius = ((ob[:, 1, :2] - ob[:, 0, :2]) / 2).amax(-1)
    assert (sign * obj[:, 1] >= lay["object_side_y"][0] - 1e-6).all()  # on the placing arm's half, no cross-table
    reach = torch.linalg.vector_norm(obj[:, :2] - ARMS[arm, :2], dim=-1)
    assert ((reach >= lay["object_reach"][0]) & (reach <= lay["object_reach"][1])).all()
    assert (obj[:, 0] - radius >= lay["pad_x_min"] - 1e-6).all()
    assert (obj[:, 1].abs() + radius <= lay["table_half_y"] + 1e-6).all() and (obj[:, 0] + radius <= lay["table_x_max"]).all()
    half = (bb[:, 1, :2] - bb[:, 0, :2]) / 2
    assert (rect_distance(obj[:, :2], bins[:, :2], half, yaw) > radius + lay["clearance"]).all()
    assert (yaw.abs() <= lay["bin_yaw"] + 1e-6).all()
    assert torch.allclose(bins[:, 2], TABLE - bb[:, 0, 2] + 0.001)
    assert torch.allclose(obj[:, 2], TABLE - ob[:, 0, 2] + lay["spawn_clearance"])


def test_cup_layouts_keep_demo_bin_side_shares(config):
    *_, mode = layouts(config, "orange_cup", "blue_crate_sam3d_v2", n=3000)
    shares = torch.bincount(mode, minlength=3).float() / len(mode)
    weights = torch.tensor([m["weight"] for m in config["env"]["layout"]["bin_modes"].values()], dtype=torch.float32)
    assert torch.allclose(shares, weights / weights.sum(), atol=0.04)


def test_large_plate_side_bins_fall_back_to_centre_and_are_reported(config):
    from anj.layout import sample_layouts_anj
    *_, mode = layouts(config, "jade_plate", "gray_bin_sam3d_v2", n=500)
    fallback = sample_layouts_anj.last_fallback
    assert fallback.float().mean() > 0.3  # documented risk: side bins leave no direct-pick spot for big plates
    assert (mode[fallback] == 0).all()


def test_modes_for_arms_and_yaw_round_trip(config):
    from anj.layout import modes_for_arms, quat_yaw, yaw_from_quat
    arms = torch.tensor([0, 1] * 500)
    modes = modes_for_arms(arms, config["env"]["layout"], generator=torch.Generator().manual_seed(0))
    names = list(config["env"]["layout"]["bin_modes"])
    assert (modes[arms == 0] == names.index("left")).all()
    right = modes[arms == 1]
    assert set(right.tolist()) == {names.index("centre"), names.index("right")}
    yaw = torch.linspace(-0.3, 0.3, 11)
    assert torch.allclose(yaw_from_quat(quat_yaw(yaw)), yaw, atol=1e-6)


def test_bin_modes_cover_the_matched_jam_scenes(config):
    scenes = sorted(glob.glob(str(need(AN_J.parents[2] / "us_mix_dish_real/reset_scenes_sam3d_bins") / "0*.json")))
    modes = config["env"]["layout"]["bin_modes"].values()
    for path in scenes:
        x, y = json.load(open(path))["bin"]["position_m"][:2]
        gap = min(max(m["x"][0] - x, x - m["x"][1], m["y"][0] - y, y - m["y"][1], 0) for m in modes)
        assert gap <= 0.04, (path, x, y)


def test_grasp_frames_are_demo_style_for_every_type():
    from anj import grasps
    rng = np.random.default_rng(0)
    for arm in (0, 1):
        for kind in ("plate", "bowl", "cup"):
            for p in grasps.propose(kind, [0.6, 0.3 if arm == 0 else -0.3, TABLE], TABLE, 0.08, 0.1 if kind == "cup" else
                                    0.05 if kind == "bowl" else 0.02, 0.004, arm, rng, count=20):
                R = p["rotation"]
                assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0
                below = math.degrees(math.asin(-p["approach"][2]))
                assert 48 <= below <= 53
                heading = math.degrees(math.atan2(p["approach"][1], p["approach"][0]))
                assert grasps.AZIMUTH_DEG[arm][0] - 1e-6 <= heading <= grasps.AZIMUTH_DEG[arm][1] + 1e-6
                assert p["approach"][0] > 0.5 * math.cos(math.radians(53))  # pointing forward
                lo, hi = grasps.LIFT_M[kind]
                assert lo <= p["lift"] <= hi
                assert abs(R[:, 0] @ R[:, 2]) < 1e-9 and R[2, 0] > 0  # jaw in the approach plane, +jaw side upward
                if kind == "plate":
                    lower = p["pad"] - R[:, 0] * p["open_fraction"] * grasps.JAW_OPEN_GAP / 2
                    assert lower[2] >= TABLE + 0.0029 or p["open_fraction"] == 0.25


def test_cup_grasps_put_one_finger_inside_and_reject_a_body_wrap():
    from anj import grasps
    r = rows()
    rng = np.random.default_rng(1)
    cups = [k for k, v in r.items() if v.get("type") == "cup"]
    assert len(cups) == 9
    for cid in cups + [k for k, v in r.items() if v.get("type") == "bowl"]:
        g = r[cid]["geometry"]
        centre = np.array([0.6, -0.3, TABLE])
        for p in grasps.propose(r[cid]["type"], centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"], 1, rng,
                                g["outer_profile_m"], count=10):
            check = grasps.finger_inside(p, centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"], g["outer_profile_m"])
            assert check["ok"], (cid, check)
            wrap = dict(p, pad=p["pad"] + 0.03 * np.r_[-np.cos(math.radians(p["azimuth_deg"])),
                                                         -np.sin(math.radians(p["azimuth_deg"])), 0])
            assert not grasps.finger_inside(wrap, centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"],
                                            g["outer_profile_m"])["ok"]


def test_grasps_are_reachable_with_ik_inside_the_layout_region(config):
    from anj import grasps
    r = rows()
    rng = np.random.default_rng(2)
    q0 = {0: [-0.197795, 0.47055, 0.967231, -0.71355, -0.291638, -0.316052],
          1: [0.196269, 0.370985, 1.075952, -0.850118, 0.122644, 0.414473]}  # jam eval start
    for obj_id, bin_id in (("navy_plate", "blue_crate_sam3d_v2"), ("orange_cup", "gray_bin_sam3d_v2"),
                           ("green_bowl", "blue_crate_sam3d_v2"), ("charcoal_plate", "gray_bin_sam3d_v2")):
        ob, bb, obj, bins, yaw, arm, mode = layouts(config, obj_id, bin_id, n=40, seed=3)
        g = r[obj_id]["geometry"]
        feasible = 0
        for k in range(len(obj)):
            a = int(arm[k])
            centre = obj[k].numpy().copy()
            centre[2] = TABLE
            props = grasps.propose(r[obj_id]["type"], centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"], a, rng,
                                   g["outer_profile_m"], count=6)
            feasible += any(grasps.ik_check(p, ARMS[a].numpy(), q0[a])[0] for p in props)
        assert feasible / len(obj) >= 0.85, (obj_id, feasible)


def test_carry_height_clears_the_rim_with_the_hanging_object():
    from anj import grasps
    z = grasps.carry_pad_height("plate", 0.77, 0.19, TABLE + 0.141, 0.13, 0.025, 0.03)
    assert z - 2 * 0.13 >= TABLE + 0.141 + 0.03 - 1e-9
    assert grasps.carry_pad_height("cup", 0.85, 0.14, TABLE + 0.114, 0.04, 0.10) == pytest.approx(TABLE + 0.114 + 0.03 + 0.10)
    assert grasps.carry_pad_height("cup", 0.85, 0.20, TABLE + 0.114, 0.04, 0.10) == pytest.approx(1.05)  # demo lift wins
