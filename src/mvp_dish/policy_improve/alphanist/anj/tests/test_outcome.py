"""AlphaNIST-J outcome: verifier bin-opening parity, orientation by type, and the demo-pattern rules."""
import json
import math

import numpy as np
import pytest
import torch

from conftest import AN_J, need


def catalog():
    return {r["id"]: r for r in json.loads(need(AN_J / "catalog_anj_v1.json").read_text())["assets"]}


def random_quat(rng, max_tilt):
    axis = rng.normal(size=3)
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    tilt = rng.uniform(0, max_tilt)
    yaw = rng.uniform(-math.pi, math.pi)
    qt = np.array([math.cos(tilt / 2), *(axis * math.sin(tilt / 2))])
    qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    from anj.fk import quat_mul
    return quat_mul(qy, qt)


@pytest.mark.parametrize("asset_id,bin_id", [("navy_plate", "gray_bin_sam3d_v2"), ("orange_cup", "blue_crate_sam3d_v2"),
                                             ("stone_gray_plate", "blue_crate_sam3d_v2"),
                                             ("jade_plate", "blue_crate_sam3d_v2"), ("gold_glaze_bowl", "gray_bin_sam3d_v2")])
def test_opening_rule_matches_the_instrument_verifier(asset_id, bin_id):
    from mvp_dish.real2sim.reset_manager.geometry import bin_opening_containment
    from anj.catalog import verifier_points
    from anj.outcome import opening_containment, opening_tensor, points_tensor, to_bin_frame
    from alphanist.outcome import quaternion_apply
    rows = catalog()
    obj, b = rows[asset_id], rows[bin_id]
    rng = np.random.default_rng(7)
    n = 1500
    bin_xyz = np.array([0.74, 0.03, 0.7527])
    bin_yaw = 0.05
    from anj.catalog import verifier_points as vp
    from anj.fk import quat_to_mat
    local = np.asarray(vp(obj)[0])
    quats = np.stack([random_quat(rng, 2.0 if k % 2 else 1.6) for k in range(n)])
    xyz = bin_xyz + np.stack([rng.uniform(-.25, .25, n), rng.uniform(-.3, .3, n), np.zeros(n)], -1)
    # Rest the lowest verifier point near the floor (passes and penetrations both occur), or anywhere (odd k).
    lowest = np.einsum("nij,pj->npi", quat_to_mat(quats), local)[..., 2].min(-1)
    floor = bin_xyz[2] + b["opening"]["floor_z_m"]
    xyz[:, 2] = np.where(np.arange(n) % 2 == 0, floor - lowest + rng.uniform(-0.015, 0.03, n),
                         bin_xyz[2] + rng.uniform(-.01, .2, n))
    expected = []
    for p, q in zip(xyz, quats):
        status, _, _ = bin_opening_containment(
            [{"xyz": p.tolist(), "quat_wxyz": q.tolist(), "rings": (obj["geometry"] or {}).get("outer_profile_m"),
              "local_bounds_m": obj["bounds_m"]}], 0, bin_xyz.tolist(), bin_yaw, b["opening"])
        expected.append(status == "pass")
    pts, centre = verifier_points(obj)
    P, C = points_tensor([pts], [centre])
    q = torch.tensor(quats, dtype=torch.float32)
    pos = torch.tensor(xyz, dtype=torch.float32)
    world = quaternion_apply(q[:, None], P.expand(n, -1, -1)) + pos[:, None]
    centre_w = quaternion_apply(q, C.expand(n, -1)) + pos
    op = {k: v.expand(n, *v.shape[1:]) for k, v in opening_tensor([b["opening"]]).items()}
    bp, by = torch.tensor(bin_xyz, dtype=torch.float32).expand(n, -1), torch.full((n,), bin_yaw)
    got = opening_containment(to_bin_frame(world, bp, by), to_bin_frame(centre_w[:, None], bp, by)[:, 0], op)["pass"]
    expected = torch.tensor(expected)
    assert expected.sum() >= 10 and (~expected).sum() >= 10  # both outcomes are exercised
    disagree = (got != expected).float().mean().item()
    print(f"PARITY {asset_id} {bin_id} pass={int(expected.sum())} n={n} disagree={disagree:.4f}")
    assert disagree < 0.01, disagree  # float32 vs float64 at boundaries only


def make_outcome(n, **kw):
    from anj.outcome import AnJOutcome
    return AnJOutcome(n, 1 / 30, "cpu", dwell_seconds=2.0, speed_limit=.1, displacement_limit=.012,
                      gripper_clearance=.1, support_force=.05, containment_margin=.01, orientation_cosine=-.5, **kw)


def run(outcome, ticks, *, quat, gripper, arm_offset, grip_force=0.0, lowest=0.76, support=1.0, upright=False,
        pos=(0.74, 0.03, 0.78), n=1, holding_ticks=0, hold_state=0.1):
    from anj.outcome import opening_tensor
    rows = catalog()
    b = rows["gray_bin_sam3d_v2"]
    from anj.catalog import verifier_points
    from anj.outcome import points_tensor
    P, C = points_tensor(*zip(verifier_points(rows["navy_plate"])))
    op = {k: v.expand(n, *v.shape[1:]) for k, v in opening_tensor([b["opening"]]).items()}
    state = torch.zeros(n, 13)
    state[:, :3] = torch.tensor(pos)
    state[:, 3:7] = torch.tensor(quat)
    start = torch.zeros(n, 6)
    out = None
    for t in range(holding_ticks + ticks):
        holding = t < holding_ticks
        out = outcome.update_anj(state, points_local=P.expand(n, -1, -1), centre_local=C.expand(n, -1),
                                 lowest_z=torch.full((n,), 0.85 if holding else lowest),
                                 bin_pos=torch.tensor([[0.74, 0.03, 0.7527]]).expand(n, -1), bin_yaw=torch.zeros(n),
                                 opening=op, grippers=torch.tensor([[[0.3, 0.3, 1.0], [0.3, -0.3, 1.0]]]).expand(n, -1, -1),
                                 support=torch.full((n,), 0.0 if holding else support),
                                 grip_force=torch.full((n,), 5.0 if holding else grip_force),
                                 gripper_state=torch.full((n,), hold_state if holding else gripper),
                                 arm_joint_pos=start + arm_offset, start_joint_pos=start,
                                 upright_required=torch.full((n,), upright), origin_z=torch.zeros(n))
    return out


def test_success_needs_open_gripper_return_and_narrow_hold():
    flat = [1.0, 0, 0, 0]
    ok, checks = run(make_outcome(1), 62, quat=flat, gripper=0.95, arm_offset=0.05, holding_ticks=15, hold_state=0.08)
    assert ok.item() and checks["held"].item() and checks["hold_ok"].item()
    bad_open, c = run(make_outcome(1), 62, quat=flat, gripper=0.6, arm_offset=0.05)
    assert not bad_open.item() and not c["opened"].item()
    bad_return, c = run(make_outcome(1), 62, quat=flat, gripper=0.95, arm_offset=0.2)
    assert not bad_return.item() and not c["returned"].item()
    outcome = make_outcome(1)
    wide, c = run(outcome, 62, quat=flat, gripper=0.95, arm_offset=0.0, holding_ticks=15, hold_state=0.3)
    assert not wide.item() and not c["hold_ok"].item() and outcome.arm_moved.item()  # ends the attempt early
    short = make_outcome(1)  # a transient wide state before the hold settles (closing) is not counted
    ok, c = run(short, 62, quat=flat, gripper=0.95, arm_offset=0.0, holding_ticks=5, hold_state=0.5)
    assert ok.item() and not c["held"].item()


def test_return_and_open_requirements_can_be_switched_off():
    flat = [1.0, 0, 0, 0]
    far, c = run(make_outcome(1, require_return=False), 62, quat=flat, gripper=0.95, arm_offset=0.2)
    assert far.item() and not c["returned"].item()  # still reported, no longer required
    half_open, c = run(make_outcome(1, require_return=False), 62, quat=flat, gripper=0.6, arm_offset=0.2)
    assert not half_open.item() and not c["opened"].item()  # full open still required
    both_off, _ = run(make_outcome(1, require_return=False, require_open=False), 62, quat=flat, gripper=0.6,
                      arm_offset=0.2)
    assert both_off.item()
    wide, c = run(make_outcome(1, require_return=False, require_open=False), 62, quat=flat, gripper=0.6,
                  arm_offset=0.2, holding_ticks=15, hold_state=0.3)
    assert not wide.item() and not c["hold_ok"].item()  # the narrow-hold rule stays


def test_orientation_plates_may_lean_cups_must_stand():
    side = [math.cos(math.radians(45)), math.sin(math.radians(45)), 0, 0]  # 90 deg tilt
    leaning, c = run(make_outcome(1), 62, quat=side, gripper=0.95, arm_offset=0.0, pos=(0.74, 0.03, 0.88))
    assert c["orientation"].item()
    tipped, c = run(make_outcome(1), 62, quat=side, gripper=0.95, arm_offset=0.0, upright=True, pos=(0.74, 0.03, 0.88))
    assert not c["orientation"].item() and not tipped.item()
    upside = [0.0, 1.0, 0, 0]
    _, c = run(make_outcome(1), 62, quat=upside, gripper=0.95, arm_offset=0.0)
    assert not c["orientation"].item()  # more than 120 deg fails for every type


def test_object_over_the_wall_or_outside_is_not_inside():
    flat = [1.0, 0, 0, 0]
    _, c = run(make_outcome(1), 62, quat=flat, gripper=0.95, arm_offset=0.0, pos=(0.74 + 0.19, 0.03, 0.80))
    assert not c["inside"].item()
    _, c = run(make_outcome(1), 62, quat=flat, gripper=0.95, arm_offset=0.0, pos=(0.40, 0.03, 0.7517))
    assert not c["inside"].item()
