"""Geometry fixes from the 2026-11-17 grasp diagnostics (diag1-3): true pad faces, side-rim mode, joint-space IK
plans and the straddle rule."""
import json
import math

import numpy as np
import pytest
import torch

from conftest import AN_J, need

NAMES = [f"joint{i}" for i in range(1, 7)] + ["left_finger", "right_finger"]
TABLE = 0.7517


def rows():
    return {r["id"]: r for r in json.loads(need(AN_J / "catalog_anj_v1.json").read_text())["assets"]}


def test_pad_faces_match_the_collision_v2_finger_pads(config, fk):
    """The ROBOT.fingers keypoints sit ~3.5 cm off the serrated pads; grasps.pad_faces_link6 uses the USD faces."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from anj import grasps
    stage = Usd.Stage.Open(str(need(config["env"]["robot_usd"])))
    cache = UsdGeom.XformCache()
    q = np.array([0, 0, 0, 0, 0, 0, -0.0475, -0.0475])
    frames = fk.body_frames(q, NAMES)
    inv6 = np.linalg.inv(frames["link_6"])
    prim = next(p for p in stage.Traverse() if p.GetName() == "left_finger" and p.HasAPI(UsdPhysics.RigidBodyAPI))
    pts = []
    for mesh in Usd.PrimRange(prim):
        if mesh.IsA(UsdGeom.Mesh) and mesh.HasAPI(UsdPhysics.CollisionAPI):
            rel = np.asarray(cache.ComputeRelativeTransform(mesh, prim)[0])
            p = np.asarray(mesh.GetAttribute("points").Get(), float) @ rel[:3, :3] + rel[3, :3]
            pts.append((inv6[:3, :3] @ (frames["left_finger"][:3, :3] @ p.T + frames["left_finger"][:3, 3:4])).T + inv6[:3, 3])
    pts = np.concatenate(pts)
    face = pts[(pts[:, 0] < 0.0485) & (pts[:, 2] > 0.105)]  # inner (jaw-side) face of the distal pad
    open_faces = grasps.pad_faces_link6(-0.0475, -0.0475)
    assert open_faces[0, 0] == pytest.approx(face[:, 0].min(), abs=5e-4)
    assert face[:, 1].min() < open_faces[0, 1] < face[:, 1].max() and face[:, 2].min() < open_faces[0, 2] < face[:, 2].max()
    assert np.allclose(open_faces[1], open_faces[0] * [-1, 1, 1])
    assert np.abs(grasps.pad_faces_link6(0.0, 0.0)[:, 0]).max() < 1e-3  # closed: faces meet
    # PAD (the IK point) lies on the pad face region, unlike the old keypoint centre (y ~ 0, z 0.109).
    assert face[:, 1].min() < grasps.PAD[1] < face[:, 1].max() and face[:, 2].min() < grasps.PAD[2] < face[:, 2].max()


@pytest.mark.parametrize("asset_id", ["orange_cup", "dark_tumbler", "green_bowl", "olive_translucent_cup", "gold_glaze_bowl"])
def test_side_mode_puts_both_pads_flat_on_the_wall_one_inside(asset_id):
    from anj import grasps
    r = rows()[asset_id]
    g = r["geometry"]
    centre = np.array([0.6, -0.3, TABLE])
    for p in grasps.propose(r["type"], centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"], 1,
                            np.random.default_rng(0), g["outer_profile_m"], count=20, mode="side"):
        R = p["rotation"]
        jaw, approach = R[:, 0], R[:, 2]
        assert abs(jaw[2]) < 1e-9 and abs(jaw @ approach) < 1e-9  # jaw horizontal, perpendicular to the approach
        radial = (p["pad"] - centre)[:2]
        assert np.allclose(jaw[:2], -radial / np.linalg.norm(radial))  # +jaw points into the object
        z = p["grasp_height"]
        wall_r = grasps.outer_radius_at(g["outer_profile_m"], z, g["rim_radius_m"])
        assert np.linalg.norm(radial) == pytest.approx(wall_r - g["wall_m"] / 2, abs=1e-6)
        assert g["height_m"] - 0.018 - 1e-9 <= z <= g["height_m"] - 0.012 + 1e-9  # pads fully below the rim top
        assert 48 <= math.degrees(math.asin(-approach[2])) <= 53
        check = grasps.finger_inside(p, centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"], g["outer_profile_m"])
        assert check["ok"] and check["gap"] == pytest.approx(g["wall_m"] + 0.004)


def test_plate_side_point_is_inside_the_flange():
    from anj import grasps
    r = rows()["navy_plate"]
    g = r["geometry"]
    radius, z = grasps.plate_side_point(g["outer_profile_m"], g["rim_radius_m"], g["height_m"], g["wall_m"], 0.005)
    outer = grasps.outer_radius_at(g["outer_profile_m"], z, g["rim_radius_m"])
    assert z == pytest.approx(g["height_m"] - 0.005) and outer - 0.02 < radius < outer


def test_ik_plan_gives_joint_targets_that_reach_pre_grasp_and_grasp(fk):
    from anj import grasps
    r = rows()["orange_cup"]
    g = r["geometry"]
    base = np.array([0.2525, -0.305, 0.76])
    q0 = [0.196269, 0.370985, 1.075952, -0.850118, 0.122644, 0.414473]
    centre = np.array([0.62, -0.32, TABLE])
    planned = 0
    for p in grasps.propose("cup", centre, TABLE, g["rim_radius_m"], g["height_m"], g["wall_m"], 1,
                            np.random.default_rng(3), g["outer_profile_m"], count=6, mode="side"):
        if not grasps.ik_plan(p, base, q0):
            continue
        planned += 1
        for key, target in (("q_pre", p["pre_grasp"]), ("q_grasp", p["pad"])):
            q8 = np.r_[p[key], -0.0475, -0.0475]
            T = fk.body_frames(q8, NAMES)["link_6"]
            point = T[:3, :3] @ grasps.PAD + T[:3, 3] + base
            assert np.linalg.norm(point - target) < 0.005
            assert np.abs(T[:3, :3] - p["rotation"]).max() < 0.06
        assert np.abs(p["q_grasp"] - p["q_pre"]).max() <= 0.8
    assert planned >= 2  # several of 6 random proposals; the rest flip the wrist or miss the 5 mm tolerance


def test_straddle_rule_accepts_a_rim_pinch_and_rejects_wraps():
    from anj.prepare import straddle_rule
    R, w = torch.tensor(0.040), torch.tensor(0.003)
    t = torch.tensor
    assert straddle_rule(t(0.0368), t(0.0402), R, w)            # inner pad on the inner wall, outer on the outer wall
    assert straddle_rule(t(0.0310), t(0.0342), R, w)            # same, 9 mm lower on a tapered cup
    assert not straddle_rule(t(0.0401), t(0.0405), R, w)        # body wrap: both pads on the outer surface
    assert not straddle_rule(t(0.0100), t(0.0150), R, w)        # both pads inside the cup
    assert not straddle_rule(t(0.0410), t(0.0600), R, w)        # both outside


def test_footprint_in_opening_uses_the_inner_walls_and_bin_yaw():
    from anj.outcome import opening_tensor
    from anj.prepare import footprint_in_opening
    b = rows()["blue_crate_sam3d_v2"]
    op = opening_tensor([b["opening"]] * 4)
    bin_pos = torch.tensor([[0.75, 0.0, 0.7527]] * 4)
    half = torch.tensor([[0.10, 0.15], [0.135, 0.10], [0.10, 0.15], [0.10, 0.10]])  # object AABB half sizes
    centre = torch.tensor([[0.75, 0.0], [0.75, 0.0], [0.75, 0.0], [0.75, 0.10]])
    low = torch.cat((centre - half, torch.full((4, 1), 0.85)), -1)
    high = torch.cat((centre + half, torch.full((4, 1), 0.95)), -1)
    yaw = torch.tensor([0.0, 0.0, 0.3, 0.0])
    inside, slack = footprint_in_opening(low, high, bin_pos, yaw, op)
    assert inside.tolist() == [True, False, False, False]  # wider than the 0.132 m inner half x; yawed corners; off-centre
    assert slack[0] == pytest.approx(min(0.13563 - 0.10, 0.18987 - 0.15), abs=0.001)  # inner walls at the rim
