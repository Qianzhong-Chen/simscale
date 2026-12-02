"""AlphaNIST-J reset bank: demo-style grasps executed with contact-only 6-DoF IK, validated under full physics.

Adapted from alphanist/prepare_multi.py (copied structure, never edited). Per attempt and slot:
  ordinary (start pool, bin-side layout) -> reach (open gripper 8 cm back along the 48-53 deg approach)
  -> near_grasp (at the rim pinch, open; plates pre-shaped) -> close -> transport_vertical (closed, object on
  the table) -> lift by the demo height (plates 18-20 cm, bowls 14-16, cups 13-15) -> transport_horizontal
  -> carry over the bin at the demo carry height (raised only if the hanging object would hit the rim) -> placement.
Moves (2026-11-17 diagnostics, diag_grasp.py): joint-space moves to numpy IK solutions of the pre-grasp and grasp
(cap/kinematics FK == simulator), then a short task-space refinement; the gripper closes, lifts and carries with the
instrument's rule (finger target within 5 mm of the measured finger, per 30 Hz tick); grasp modes per type
(curriculum.grasp_modes, grasps.py: radial / side); the pad check uses the real serrated pad faces (pad_faces).
Accepted only if: IK reaches each pose; the object is held (held_mask) and survives restoration in other slots
(validate_restored_grasps, as before); the settled hold state is <= 0.17 (no wide/body grasp); cups and bowls are
held with one pad inside the wall and one outside (no body wrap); the release probe (lower into the bin, open fully,
return the arm to its start) passes the full AlphaNIST-J outcome.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from alphanist.curriculum import REACH_FAMILIES, ResetBank  # noqa: E402
from alphanist.outcome import quaternion_apply, quaternion_inverse_apply  # noqa: E402
from alphanist.prepare import held_mask, pad_centers, pre_lift_mask, validate_restored_grasps  # noqa: E402
from anj import grasps  # noqa: E402
from anj.env import BANK_FORMAT, OPEN  # noqa: E402
from anj.layout import yaw_from_quat  # noqa: E402

PAD = torch.tensor(grasps.PAD, dtype=torch.float32)


def quat_to_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def rotation_error(target, current):
    """Rotation vector of target @ current^T (world frame), batched (N,3,3) -> (N,3)."""
    r = target @ current.transpose(1, 2)
    cos = ((r.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    angle = torch.acos(cos)
    axis = torch.stack((r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]), -1)
    return axis / (2 * torch.sin(angle)[:, None]).clamp_min(1e-6) * angle[:, None]


def pad_point(env):
    eef = env.arm.data.body_pose_w[:, env.eef_id]
    return quaternion_apply(eef[:, 3:7], PAD.to(env.device).expand(env.num_envs, -1)) + eef[:, :3], eef


def move_pose(env, target, rotation, finger, seconds, *, interpolate=True, rot_weight=0.5, finger_step=None):
    """Contact-only DLS IK of the link_6 pad point and orientation (world frame targets), at physics rate."""
    arm = env.arm
    start, _ = pad_point(env)
    steps = max(1, round(seconds / env.config["physics_dt"]))
    max_offset = env.preparation_config.get("ik_joint_target_offset", .06)
    weights = torch.tensor([1, 1, 1, rot_weight, rot_weight, rot_weight], device=env.device)
    finger = torch.as_tensor(finger, device=env.device, dtype=torch.float32).reshape(-1, 1)
    for index in range(steps):
        point, eef = pad_point(env)
        jac_index = env.eef_id - 1 if arm.is_fixed_base else env.eef_id
        jac = arm.root_physx_view.get_jacobians()[:, jac_index, :, :6]
        offset = point - eef[:, :3]
        jac_p = jac[:, :3] + torch.linalg.cross(jac[:, 3:].transpose(1, 2), offset[:, None].expand(-1, 6, -1)).transpose(1, 2)
        full = torch.cat((jac_p, jac[:, 3:]), 1) * weights[None, :, None]
        fraction = (index + 1) / steps if interpolate else 1.
        error = torch.cat((start + (target - start) * fraction - point,
                           rotation_error(rotation, quat_to_matrix(eef[:, 3:7]))), -1) * weights
        identity = torch.eye(6, device=env.device)[None]
        delta = (full.transpose(1, 2) @ torch.linalg.solve(full @ full.transpose(1, 2) + 1e-4 * identity,
                                                           error[:, :, None])).squeeze(-1)
        q = arm.data.joint_pos.clone()
        limits = arm.data.joint_pos_limits
        q[:, :6] = (q[:, :6] + delta.clamp(-max_offset, max_offset)).clamp(limits[:, :6, 0], limits[:, :6, 1])
        if finger_step is None:
            q[:, env.finger_ids] = finger
        else:
            # The instrument's gripper rule (record_runner apply()): once per 30 Hz tick, each finger target is
            # clamped to +-finger_step (5 mm) around the measured finger, then held for the tick's physics steps.
            if index % env.config["decimation"] == 0:
                measured = q[:, env.finger_ids]
                finger_hold = measured + (finger - measured).clamp(-finger_step, finger_step)
            q[:, env.finger_ids] = finger_hold
        arm.set_joint_position_target(q)
        env.joint_target = q
        env.physics_step()


def move_joints(env, goal, finger, seconds, *, track=False, finger_step=None):
    """Joint-space interpolation of the active arm to goal (N,6); with track, run the outcome every 30 Hz tick;
    finger_step applies the instrument's per-tick gripper clamp (see move_pose)."""
    start = env.arm.data.joint_pos[:, :6].clone()
    steps = max(1, round(seconds / env.config["physics_dt"]))
    finger = torch.as_tensor(finger, device=env.device, dtype=torch.float32).reshape(-1, 1)
    success = None
    for index in range(steps):
        q = env.arm.data.joint_pos.clone()
        q[:, :6] = start + (goal - start) * (index + 1) / steps
        if finger_step is None:
            q[:, env.finger_ids] = finger
        else:
            if index % env.config["decimation"] == 0:
                measured = q[:, env.finger_ids]
                finger_hold = measured + (finger - measured).clamp(-finger_step, finger_step)
            q[:, env.finger_ids] = finger_hold
        env.arm.set_joint_position_target(q)
        env.joint_target = q
        env.physics_step()
        if track and (index + 1) % env.config["decimation"] == 0:
            success, _ = env.check_outcome()
    return success


def plan_joints(env, targets, rotations, q0=None, *, rot_weight=0.25, tolerance=0.015, seeds=None):
    """Numpy IK (cap/kinematics) per slot for pad targets (world) and link_6 rotations; (N,6) joints and ok mask.
    Orientation is a soft goal (rot_weight); `seeds` (N,6) is a second start (e.g. the planned grasp joints);
    slots without a solution keep q0 and are reported in ok (callers fall back to task-space IK)."""
    import sys as _sys
    cap = Path(__file__).resolve().parents[2] / "scenario" / "cap"
    if str(cap) not in _sys.path:
        _sys.path.insert(0, str(cap))
    import kinematics as K
    q_now = env.arm.data.joint_pos[:, :6].cpu().numpy() if q0 is None else q0.cpu().numpy()
    targets = (targets - env.origins).cpu().numpy()
    rotations = rotations.cpu().numpy()
    bases = env.arm_positions[env.arm_index].cpu().numpy()
    out, ok = np.zeros_like(q_now), np.zeros(len(q_now), bool)
    extra = None if seeds is None else seeds.cpu().numpy()
    for slot in range(len(q_now)):
        starts = [q_now[slot]] + ([] if extra is None else [extra[slot]])
        for start in starts:
            q, ep, _ = K.ik(targets[slot] - bases[slot], rotations[slot], start, local=grasps.PAD,
                            rot_weight=rot_weight, iters=300)
            if ep < tolerance:
                break
        out[slot] = q if ep < tolerance else q_now[slot]
        ok[slot] = ep < tolerance
    return (torch.tensor(out, device=env.device, dtype=torch.float32), torch.tensor(ok, device=env.device))


def footprint_in_opening(low, high, bin_pos, bin_yaw, opening, margin=0.005):
    """Whether the object's world AABB (low/high) lies inside the bin's inner opening at the rim (bin frame)."""
    corners = torch.stack([torch.stack((low[:, 0], low[:, 1]), -1), torch.stack((low[:, 0], high[:, 1]), -1),
                           torch.stack((high[:, 0], low[:, 1]), -1), torch.stack((high[:, 0], high[:, 1]), -1)], 1)
    c, s_ = torch.cos(bin_yaw)[:, None], torch.sin(bin_yaw)[:, None]
    d = corners - bin_pos[:, None, :2]
    x, y = c * d[..., 0] + s_ * d[..., 1], -s_ * d[..., 0] + c * d[..., 1]
    inner = opening["inner"][:, :, 1]  # at the rim: +x, -x, +y, -y
    room = torch.stack((inner[:, None, 0] - x, inner[:, None, 1] + x, inner[:, None, 2] - y, inner[:, None, 3] + y), -1)
    slack = room.amin((-1, -2))
    return slack >= margin, slack


def straddle_mask(env, rim_radius, wall):
    """Cups/bowls: one pad inside and one outside the wall (straddle_rule), i.e. no body wrap."""
    return straddle_details(env, rim_radius, wall)[0]


def release_probe(env, snapshot, release_pad, rotation):
    """Restore a placement state, lower into the bin, open fully, return the active arm to its start, dwell."""
    env.restore(snapshot)
    move_pose(env, release_pad, rotation, 0., 1.5, finger_step=env.config["gripper_delta"])
    move_joints(env, env.arm.data.joint_pos[:, :6].clone(), OPEN, 0.6, track=True)  # open fully in place
    back, _ = pad_point(env)
    back = back - 0.06 * rotation[:, :, 2]  # withdraw along -approach before the joint-space return
    move_pose(env, back, rotation, OPEN, 0.6)
    move_joints(env, env.start_joint_pos(), OPEN, 1.5, track=True)
    success = None
    for _ in range(env.outcome.window + 1):
        for _ in range(env.config["decimation"]):
            env.physics_step()
        success, checks = env.check_outcome()
    return success, checks


def preparation_signature(config):
    env = {key: value for key, value in config["env"].items() if key not in ("num_envs", "slot_pair_indices")}
    keys = ("bank", "families", "entries_per_pair_arm", "procedural_families", "held_validation_seconds",
            "max_held_drift", "pre_lift_table_tolerance", "held_validation_permutations", "validate_release")
    contract = {key: config["curriculum"].get(key) for key in keys}
    return hashlib.sha256(json.dumps(dict(env=env, validation=contract), sort_keys=True, default=str).encode()).hexdigest()


def grasp_modes(cfg, kind):
    modes = cfg.get("grasp_modes", {}).get(kind, ["radial"])
    return [modes] if isinstance(modes, str) else list(modes)


def plan_grasps(env, rng, candidates=6, cfg=None):
    """Per slot: the first IK-feasible demo-style proposal (numpy, cap/kinematics) or None. The grasp mode is drawn
    per slot from curriculum.grasp_modes[type] (several modes = an A/B split for diagnostics)."""
    cfg = cfg or {}
    state = (env.object_state()[:, :3] - env.origins).cpu().numpy()
    arms = env.arm_index.cpu().numpy()
    joints = env.arm.data.joint_pos[:, :6].cpu().numpy()
    bases = env.arm_positions.cpu().numpy()
    table = env.config["table_z"]
    plans = []
    for slot in range(env.num_envs):
        asset = env.assets[int(env.asset_index[slot])]
        g = asset["geometry"]
        centre = state[slot].copy()
        centre[2] = table
        modes = grasp_modes(cfg, asset["type"])
        first = int(rng.integers(len(modes)))
        chosen = None
        for mode in modes[first:] + modes[:first]:  # drawn mode first, the type's other modes if IK fails
            for proposal in grasps.propose(asset["type"], centre, table, g["rim_radius_m"], g["height_m"], g["wall_m"],
                                           int(arms[slot]), rng, g.get("outer_profile_m"), count=candidates, mode=mode):
                if asset["type"] != "plate" and not grasps.finger_inside(
                        proposal, centre, table, g["rim_radius_m"], g["height_m"], g["wall_m"], g.get("outer_profile_m"))["ok"]:
                    continue
                if grasps.ik_plan(proposal, bases[arms[slot]], joints[slot]):
                    chosen = proposal
                    break
            if chosen is not None:
                break
        plans.append(chosen if chosen is not None else {"mode": modes[first], "failed": True})
    return plans


def tilt_deg(quat):
    """Angle between the object's local +z and world +z (deg)."""
    cos = (1 - 2 * (quat[:, 1].square() + quat[:, 2].square())).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cos))


def pre_lift_details(env, seconds, drift_limit, table_tolerance):
    """alphanist.prepare.pre_lift_mask with its components."""
    before = env.object_state().clone()
    for _ in range(round(seconds / env.config["physics_dt"])):
        env.physics_step()
    now = env.object_state()
    low, _ = env.footprints.world_bounds(now, env.asset_index)
    table = env.origins[:, 2] + env.config["table_z"]
    off = (low[:, 2] - table).abs()
    drift = torch.linalg.vector_norm(now[:, :3] - before[:, :3], dim=-1)
    speed = torch.linalg.vector_norm(now[:, 7:10], dim=-1)
    ok = (off <= table_tolerance) & (drift < drift_limit) & (speed < .1)
    return ok, {"table_gap": off, "drift": drift, "speed": speed}


def pad_faces(env):
    """(N, 2, 3) world centres of both serrated pad faces (grasps.pad_faces_link6; the ROBOT.fingers keypoints used
    by alphanist.prepare.pad_centers sit 3.5 cm off these pads on the collision_v2 crankshaft fingers)."""
    eef = env.arm.data.body_pose_w[:, env.eef_id]
    q = env.arm.data.joint_pos[:, env.finger_ids]
    x = grasps.PAD_FACE_X_OPEN - 0.0475 - q  # (N, 2): left finger +x, right finger -x
    local = torch.stack((torch.stack((x[:, 0], -x[:, 1]), -1),
                         torch.full_like(x, grasps.PAD_FACE_Y), torch.full_like(x, grasps.PAD_FACE_Z)), -1)
    return quaternion_apply(eef[:, None, 3:7].expand(-1, 2, -1), local) + eef[:, None, :3]


def straddle_details(env, rim_radius, wall):
    pads = pad_faces(env)
    state = env.object_state()
    local = quaternion_inverse_apply(state[:, None, 3:7].expand(-1, 2, -1), pads - state[:, None, :3])
    radius = torch.linalg.vector_norm(local[..., :2], dim=-1)
    inner, outer = radius.amin(-1), radius.amax(-1)
    ok = straddle_rule(inner, outer, rim_radius, wall)
    return ok, {"pad_r_min": inner, "pad_r_max": outer, "wall_mid_r": rim_radius - wall / 2,
                "pad_z_local": local[..., 2].mean(-1)}


def straddle_rule(inner, outer, rim_radius, wall, taper=0.012):
    """One pad inside the wall and one outside it: the inner pad is inside the rim's wall mid-surface, the other
    pad is radially outside it by at least half a wall, and sits at the wall (not inside the cup). `taper` allows the
    wall radius at the pad height to be smaller than the rim radius (catalog objects without a measured profile).
    A body wrap (both pads on the outer surface, on opposite sides) fails the separation test."""
    return ((inner < rim_radius - 0.5 * wall + 0.001) & (outer - inner >= 0.5 * wall)
            & (outer > rim_radius - 0.5 * wall - taper))


STAGES = ("ik", "reach", "grasp_pose", "close_on_table", "lift_hold", "wide_hold", "straddle", "over_bin",
          "restore", "release")


class AttemptLog:
    """First failed stage and per-stage measurements of every slot in one preparation attempt."""

    def __init__(self, env):
        self.env = env
        self.fail = [None] * env.num_envs
        self.values = {}

    def stage(self, name, valid, before):
        for slot in (before & ~valid).nonzero().flatten().cpu().tolist():
            if self.fail[slot] is None:
                self.fail[slot] = name

    def put(self, **values):
        for key, value in values.items():
            self.values[key] = value.detach().float().cpu() if torch.is_tensor(value) else torch.as_tensor(value)

    def rows(self, plans):
        env = self.env
        out = []
        for slot in range(env.num_envs):
            asset = env.assets[int(env.asset_index[slot])]
            plan = plans[slot]
            row = {"slot": slot, "asset": asset["id"], "type": asset["type"], "arm": int(env.arm_index[slot]),
                   "bin": env.bin_assets[int(env.bin_index[slot])]["id"], "mode": plan.get("mode"),
                   "first_fail": self.fail[slot] or "accepted"}
            if not plan.get("failed"):
                row.update(pitch_deg=round(plan["pitch_deg"], 1), azimuth_deg=round(plan["azimuth_deg"], 1),
                           open_fraction=round(plan["open_fraction"], 2), grasp_height=round(plan["grasp_height"], 4),
                           grasp_radius=round(plan["grasp_radius"], 4))
            for key, value in self.values.items():
                v = value[slot]
                row[key] = round(float(v), 4) if v.numel() == 1 else [round(float(x), 4) for x in v.flatten()]
            out.append(row)
        return out


def summarize(rows):
    """Counts of first failed stage by object type and grasp mode."""
    table = {}
    for row in rows:
        key = f"{row['type']}/{row['mode']}"
        table.setdefault(key, {})
        table[key][row["first_fail"]] = table[key].get(row["first_fail"], 0) + 1
    return table


def grasp_attempt(env, cfg, rng, *, capture=None, full=True):
    """One demo-grasp sequence in every slot (after an ordinary reset). Returns valid, snapshots, log, plans and
    the carry/release targets. `capture(stage, plans)` is called after the pre-grasp, grasp, close and lift moves."""
    log = AttemptLog(env)
    ordinary = env.snapshot(env.families.index("ordinary"))
    start_state = env.object_state().clone()
    plans = plan_grasps(env, rng, cfg.get("grasp_candidates", 6), cfg)
    valid = torch.tensor([not p.get("failed") for p in plans], device=env.device)
    log.stage("ik", valid, torch.ones_like(valid))
    fill = next((p for p in plans if not p.get("failed")), None)
    if fill is None:
        return valid, None, log, plans, None
    filled = [p if not p.get("failed") else fill for p in plans]  # placeholders for invalid slots (masked out)
    origin = env.origins
    as_t = lambda key: torch.tensor(np.stack([p[key] for p in filled]), device=env.device, dtype=torch.float32)
    pad, pre, rot, lift = as_t("pad") + origin, as_t("pre_grasp") + origin, as_t("rotation"), as_t("lift")
    open_finger = OPEN * as_t("open_fraction")
    q_pre, q_grasp = as_t("q_pre"), as_t("q_grasp")
    # Joint-space moves to the numpy IK solutions (exact FK), then a short task-space refinement.
    move_joints(env, q_pre, open_finger, cfg.get("reach_seconds", 2.0))
    move_pose(env, pre, rot, open_finger, cfg.get("refine_seconds", .4), interpolate=False)
    point, eef = pad_point(env)
    err = torch.linalg.vector_norm(point - pre, dim=-1)
    before = valid.clone()
    valid &= err < cfg["reach_position_tolerance"]
    log.stage("reach", valid, before)
    log.put(pre_err=err)
    if capture:
        capture("pre", plans)
    reach = env.snapshot(env.families.index("reach"))
    move_joints(env, q_grasp, open_finger, cfg.get("approach_seconds", 1.0))
    move_pose(env, pad, rot, open_finger, cfg.get("refine_seconds", .4), interpolate=False)
    point, eef = pad_point(env)
    err = torch.linalg.vector_norm(point - pad, dim=-1)
    rot_err = torch.rad2deg(torch.linalg.vector_norm(rotation_error(rot, quat_to_matrix(eef[:, 3:7])), dim=-1))
    state = env.object_state()
    log.put(grasp_err=err, grasp_rot_err_deg=rot_err,
            shift_at_grasp=torch.linalg.vector_norm(state[:, :2] - start_state[:, :2], dim=-1), tilt_at_grasp=tilt_deg(state[:, 3:7]))
    before = valid.clone()
    valid &= err < cfg["grasp_position_tolerance"]
    log.stage("grasp_pose", valid, before)
    if capture:
        capture("grasp", plans)
    near = env.snapshot(env.families.index("near_grasp"))
    step = cfg.get("close_finger_step", env.config["gripper_delta"])  # 5 mm per tick, as the instrument
    move_pose(env, pad, rot, 0., cfg.get("close_seconds", .9), interpolate=False, finger_step=step)
    grip = torch.linalg.vector_norm(env.grip_sensor.data.force_matrix_w, dim=-1).sum((1, 2))
    log.put(close_state=env.gripper_state(), close_grip_force=grip)
    ok, details = pre_lift_details(env, cfg["held_validation_seconds"], cfg["max_held_drift"], cfg["pre_lift_table_tolerance"])
    state = env.object_state()
    log.put(close_table_gap=details["table_gap"], close_drift=details["drift"], close_speed=details["speed"],
            shift_at_close=torch.linalg.vector_norm(state[:, :2] - start_state[:, :2], dim=-1), tilt_at_close=tilt_deg(state[:, 3:7]))
    before = valid.clone()
    valid &= ok
    log.stage("close_on_table", valid, before)
    if capture:
        capture("close", plans)
    vertical = env.snapshot(env.families.index("transport_vertical"))
    lifted = pad + torch.stack((torch.zeros_like(lift), torch.zeros_like(lift), lift), -1)
    move_pose(env, lifted, rot, 0., cfg.get("lift_seconds", 2.0), finger_step=step)
    # A rim-pinched plate swings toward vertical while it lifts; let it settle before the hold check.
    move_pose(env, lifted, rot, 0., cfg.get("settle_after_lift", .6), interpolate=False, finger_step=step)
    held, held_info = held_mask(env, cfg["held_validation_seconds"], cfg["max_held_drift"], return_details=True)
    state = env.object_state()
    grip = torch.linalg.vector_norm(env.grip_sensor.data.force_matrix_w, dim=-1).sum((1, 2))
    log.put(lift_state=env.gripper_state(), lift_grip_force=grip, lift_drift=held_info["relative_drift_m"],
            lift_speed=held_info["speed_m_s"], lifted=[float(v) for v in held_info["lifted"]],
            tilt_at_lift=tilt_deg(state[:, 3:7]),
            object_z_at_lift=state[:, 2] - origin[:, 2] - env.config["table_z"])
    before = valid.clone()
    valid &= held
    log.stage("lift_hold", valid, before)
    before = valid.clone()
    valid &= env.gripper_state() <= env.outcome.hold_gripper_max
    log.stage("wide_hold", valid, before)
    radius = torch.tensor([a["geometry"]["rim_radius_m"] for a in env.assets], device=env.device)[env.asset_index]
    wall = torch.tensor([a["geometry"]["wall_m"] for a in env.assets], device=env.device)[env.asset_index]
    straddle, s_info = straddle_details(env, radius, wall)
    log.put(**s_info, straddle=straddle)
    before = valid.clone()
    valid &= ~env.upright[env.asset_index] | straddle
    log.stage("straddle", valid, before)
    if capture:
        capture("lift", plans)
    horizontal = env.snapshot(env.families.index("transport_horizontal"))
    if not full:
        return valid, dict(ordinary=ordinary, reach=reach, near_grasp=near, transport_vertical=vertical,
                           transport_horizontal=horizontal), log, plans, None
    # Carry (2026-11-17 fix): from the MEASURED hanging object, raise only as much as the bin rim needs, move the
    # object's footprint centre over the bin opening (joint-space moves to numpy IK targets that keep the current
    # gripper rotation), then align in task space. The old fixed 2R plate hang asked for unreachable heights.
    clearance = cfg.get("carry_clearance", .03)
    state = env.object_state()
    low, high = env.footprints.world_bounds(state, env.asset_index)
    bin_pos, bin_yaw = env.bin.data.root_pos_w, yaw_from_quat(env.bin.data.root_quat_w)
    bin_top = bin_pos[:, 2] + env.bin_bounds[:, 1, 2]
    opening = {k: v[env.bin_index] for k, v in env.openings.items()}
    inner_y = torch.minimum(opening["inner"][:, 2, 1], opening["inner"][:, 3, 1])
    toward = torch.where(env.arm_index == 0, 1., -1.)
    half_fp = (high - low)[:, :2] / 2
    shift = (inner_y - half_fp[:, 1] - 0.02).clamp_min(0).minimum(0.25 * env.bin_bounds[:, 1, 1])
    target = bin_pos[:, :2] + torch.stack((-torch.sin(bin_yaw), torch.cos(bin_yaw)), -1) * (toward * shift)[:, None]
    point, eef = pad_point(env)
    carry_z = point[:, 2] + (bin_top + clearance - low[:, 2]).clamp_min(0) + 0.01
    up = point.clone()
    up[:, 2] = carry_z
    over = up.clone()
    over[:, :2] += target - (low + high)[:, :2] / 2
    hold_rot = quat_to_matrix(eef[:, 3:7])
    q_up, ok_up = plan_joints(env, up, hold_rot, seeds=q_grasp)
    q_over, ok_over = plan_joints(env, over, hold_rot, q0=q_up, seeds=q_grasp)
    # Joint-space moves where numpy IK solved the waypoint, task-space IK elsewhere.
    q_up = torch.where(ok_up[:, None], q_up, env.arm.data.joint_pos[:, :6])
    move_joints(env, q_up, 0., cfg.get("raise_seconds", 1.0), finger_step=step)
    move_pose(env, torch.where(ok_up[:, None], pad_point(env)[0], up), hold_rot, 0., .5, finger_step=step, rot_weight=0.2)
    q_over = torch.where(ok_over[:, None], q_over, env.arm.data.joint_pos[:, :6])
    move_joints(env, q_over, 0., cfg.get("carry_seconds", 2.0), finger_step=step)
    move_pose(env, torch.where(ok_over[:, None], pad_point(env)[0], over), hold_rot, 0., 1.0, finger_step=step,
              rot_weight=0.2)

    def align(ticks):
        for _ in range(ticks):
            state = env.object_state()
            low, high = env.footprints.world_bounds(state, env.asset_index)
            point, _ = pad_point(env)
            correction = torch.zeros_like(point)
            correction[:, :2] = target - (low + high)[:, :2] / 2
            move_pose(env, point + correction, hold_rot, 0., 1 / 30, interpolate=False, finger_step=step, rot_weight=0.2)
    align(round(cfg["align_seconds"] * 30))
    for _ in range(cfg.get("raise_passes", 2)):  # a hanging object swings lower as it moves: raise by the deficit
        low, _ = env.footprints.world_bounds(env.object_state(), env.asset_index)
        deficit = (bin_top + clearance - low[:, 2]).clamp_min(0)
        point, _ = pad_point(env)
        point[:, 2] += deficit + torch.where(deficit > 0, 0.005, 0.)
        move_pose(env, point, hold_rot, 0., .6, finger_step=step, rot_weight=0.2)
        align(10)
    if capture:
        capture("over", plans)
    before = valid.clone()
    valid &= held_mask(env, cfg["held_validation_seconds"], cfg["max_held_drift"])
    placement = env.snapshot(env.families.index("placement"))
    state = env.object_state()
    low, high = env.footprints.world_bounds(state, env.asset_index)
    inside, margin = footprint_in_opening(low, high, bin_pos, bin_yaw, opening)
    floor_z = bin_pos[:, 2] + opening["floor"]
    # Held with its footprint inside the opening (diag5: objects already lowered inside the opening are fine) and
    # not resting on the bin floor (a dragged object is not a carry state).
    valid &= inside & (low[:, 2] > floor_z + cfg.get("above_floor_min", 0.01))
    log.put(over_bin_offset=torch.linalg.vector_norm((low + high)[:, :2] / 2 - target, dim=-1), over_bin_margin=margin,
            carry_ik_ok=ok_up & ok_over, clear_of_rim=low[:, 2] - bin_top)
    log.stage("over_bin", valid, before)
    floor = bin_pos[:, 2] + opening["floor"]
    point, eef = pad_point(env)
    release = point.clone()
    release[:, 2] = point[:, 2] - (low[:, 2] - (floor + cfg.get("release_above_floor", 0.02)))
    rot = quat_to_matrix(eef[:, 3:7])
    if not cfg.get("skip_restore_check", False):  # diag_grasp.py --carry skips this slow check
        before = valid.clone()
        valid &= validate_restored_grasps(env, vertical, dict(cfg, lift_height=float(cfg["probe_lift_height"])),
                                          pre_lift=True)
        for snapshot in (horizontal, placement):
            valid &= validate_restored_grasps(env, snapshot, cfg)
        log.stage("restore", valid, before)
    snapshots = dict(placement=placement, transport_horizontal=horizontal, transport_vertical=vertical,
                     near_grasp=near, reach=reach, ordinary=ordinary)
    return valid, snapshots, log, plans, (release, rot)


def prepare_anj_bank(env, config):
    cfg = config["curriculum"]
    if env.families != REACH_FAMILIES:
        raise ValueError("AlphaNIST-J preparation uses the six-stage curriculum")
    env.preparation_config = cfg
    path = Path(cfg["bank"])
    if path.exists():
        raise FileExistsError(f"reset bank already exists: {path}")
    pairs, quota = len(env.pairs), cfg["entries_per_pair_arm"]
    counts = torch.zeros(pairs * 2, dtype=torch.long)
    accepted, start = None, 0
    progress_path = path.with_suffix(".generation.pt")
    signature = preparation_signature(config)
    if progress_path.exists():
        saved = torch.load(progress_path, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("partial bank settings differ; use another bank path")
        counts, accepted, start = saved["counts"], saved["accepted"], saved["attempt"]
    rng = np.random.default_rng(config["env"]["seed"] + start)
    arm_rank = torch.zeros_like(env.env_ids)
    for pair in env.pair_index.unique():
        ids = (env.pair_index == pair).nonzero().flatten()
        arm_rank[ids] = torch.arange(len(ids), device=env.device) % 2
    candidates_by_object, accepted_by_object, fails = {}, {}, {}
    all_rows = []
    for attempt in range(start, start + cfg["max_generation_attempts"]):
        started = time.monotonic()
        checks = {}
        desired = (arm_rank + attempt) % 2
        done = (counts.reshape(pairs, 2) >= quota).to(env.device)[env.pair_index]
        desired = torch.where(done[:, 0] & ~done[:, 1], 1, desired)
        desired = torch.where(done[:, 1] & ~done[:, 0], 0, desired)
        env.reset(ordinary=True, arm_indices=desired)
        for _ in range(env.config["settle_steps"]):
            env.physics_step()
        valid, snapshots, log, plans, release = grasp_attempt(env, cfg, rng)
        if snapshots is None:
            continue
        if cfg.get("validate_release", True):
            before = valid.clone()
            success, release_checks = release_probe(env, snapshots["placement"], *release)
            valid &= success
            log.stage("release", valid, before)
            checks["release_probe"] = {k: int(v.sum()) for k, v in release_checks.items()}
        rows = log.rows(plans)
        all_rows += [dict(row, attempt=attempt + 1) for row in rows]
        for row in rows:
            candidates_by_object[row["asset"]] = candidates_by_object.get(row["asset"], 0) + 1
            fails.setdefault(row["type"], {}).setdefault(row["first_fail"], 0)
            fails[row["type"]][row["first_fail"]] += 1
        checks["first_fail_by_type_mode"] = summarize(rows)
        checks["accepted"] = int(valid.sum())
        procedural = cfg.get("procedural_families", [])
        ordered = tuple(snapshots[family] for family in env.families if family not in procedural)
        if accepted is None:
            accepted = {key: torch.zeros(pairs * 2 * quota * len(ordered), *value.shape[1:], dtype=value.dtype)
                        for key, value in snapshots["ordinary"].items()}
        cached = {key: torch.stack([s[key] for s in ordered], dim=1).cpu() for key in snapshots["ordinary"]}
        for index in valid.nonzero().flatten().cpu().tolist():
            name = env.assets[int(env.asset_index[index])]["id"]
            accepted_by_object[name] = accepted_by_object.get(name, 0) + 1
            group = int(cached["pair_index"][index, 0]) * 2 + int(cached["arm_index"][index, 0])
            if counts[group] >= quota:
                continue
            first = (group * quota + int(counts[group])) * len(ordered)
            for key, value in cached.items():
                accepted[key][first:first + len(ordered)] = value[index]
            counts[group] += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = progress_path.with_suffix(".tmp")
        torch.save(dict(signature=signature, counts=counts, accepted=accepted, attempt=attempt + 1), temporary)
        temporary.replace(progress_path)
        print("ANJ_BANK_PROGRESS " + json.dumps(dict(attempt=attempt + 1, completed_groups=int((counts >= quota).sum()),
                                                      groups=pairs * 2, accepted=int(counts.sum()),
                                                      target=pairs * 2 * quota, seconds=round(time.monotonic() - started, 1),
                                                      checks=checks)), flush=True)
        if bool((counts >= quota).all()):
            break
    yield_report = {"candidates_by_object": candidates_by_object, "accepted_by_object": accepted_by_object,
                    "first_fail_by_type": fails, "attempt_rows": all_rows}
    path.with_suffix(".yield.json").write_text(json.dumps(yield_report, indent=1) + "\n")
    assets = config["env"]["_assets"]
    if accepted is None:
        raise RuntimeError("no attempt produced a feasible grasp plan")
    if not bool((counts >= quota).all()):
        missing = [dict(object=assets["plates"][assets["pairs"][i // 2][0]]["id"],
                        bin=assets["bins"][assets["pairs"][i // 2][1]]["id"], arm=("left", "right")[i % 2],
                        entries=int(counts[i])) for i in (counts < quota).nonzero().flatten().tolist()]
        path.with_suffix(".missing.json").write_text(json.dumps(missing, indent=2) + "\n")
        if not cfg.get("allow_missing_groups", False):
            raise RuntimeError(f"{len(missing)} pair/arm groups incomplete; progress saved in {progress_path}")
        per = len(env.families) - len(cfg.get("procedural_families", []))
        keep = [torch.arange(g * quota * per, (g * quota + int(counts[g])) * per) for g in range(pairs * 2) if counts[g] > 0]
        if not keep:
            raise RuntimeError("no accepted entries")
        keep = torch.cat(keep)
        accepted = {key: value[keep] for key, value in accepted.items()}
    metadata = dict(anj_format=BANK_FORMAT, dish_ids=config["env"]["dish_ids"], bin_ids=config["env"]["bin_ids"],
                    pairs=assets["pairs"], families=list(env.families), env_config=env.config,
                    assignment_sha256=assets["sha256"], preparation=cfg, held_states_restored_and_validated=True,
                    pre_lift_grasps_restored_and_lift_validated=True, arm_positions=env.arm_positions.cpu().tolist(),
                    nearest_pickup_arm=False, placing_arm="bin_side", source="demo_rim_pinch_contact_ik_full_gravity",
                    entries_per_pair_arm=quota, procedural_families=cfg.get("procedural_families", []),
                    terminal_release_probe_validated=cfg.get("validate_release", True),
                    group_counts=counts.tolist(), accepted_by_object=accepted_by_object,
                    candidates_by_object=candidates_by_object)
    bank = ResetBank(dict(format="alphanist_dish_reset_v2", metadata=metadata, tensors=accepted),
                     require_all=not cfg.get("allow_missing_groups", False))
    bank.save(path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    path.with_suffix(".coverage.json").write_text(json.dumps(bank.coverage(), indent=2) + "\n")
    progress_path.unlink(missing_ok=True)
    print("ANJ_BANK_COMPLETE " + json.dumps(dict(path=str(path), entries=len(bank), accepted_by_object=accepted_by_object)),
          flush=True)


def validate_anj_bank(env, config):
    """Release probe of every placement entry, waves matched to the fixed slots (as validate_multi_bank)."""
    env.preparation_config = config["curriculum"]
    candidates = (env.bank.tensors["family"] == env.families.index("placement")).nonzero().flatten()
    groups = [(candidates[env.bank.tensors["pair_index"][candidates] == pair]).tolist() for pair in range(len(env.pairs))]
    empty = sorted({int(p) for p in env.pair_index.cpu().tolist() if not groups[int(p)]})
    if empty:
        raise ValueError(f"pairs without placement entries in this slot layout: {empty}")
    rows = []
    for wave in range(max(len(groups[int(p)]) for p in env.pair_index.cpu().tolist())):
        entries = torch.tensor([groups[int(p)][wave % len(groups[int(p)])] for p in env.pair_index.cpu()],
                               device=env.device)
        snapshot = {k: v[entries] for k, v in env.bank.tensors.items()}
        env.restore(snapshot)
        eef = env.arm.data.body_pose_w[:, env.eef_id]
        rot = quat_to_matrix(eef[:, 3:7])
        point, _ = pad_point(env)
        release = point.clone()  # lower straight down by the placement clearance margin
        release[:, 2] -= config["curriculum"].get("validate_lower_m", 0.05)
        success, checks = release_probe(env, snapshot, release, rot)
        for slot, entry in enumerate(entries.cpu().tolist()):
            rows.append(dict(entry=entry, pair=int(env.pair_index[slot]), arm=int(env.arm_index[slot]),
                             success=bool(success[slot]), checks={k: bool(v[slot]) for k, v in checks.items()}))
    result = dict(test="anj_restored_lower_open_return", episodes=len(rows), successes=sum(r["success"] for r in rows),
                  trajectories=rows)
    Path(config["curriculum"]["bank"]).with_suffix(".validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print("ANJ_BANK_VALIDATION " + json.dumps({k: v for k, v in result.items() if k != "trajectories"}), flush=True)
    return result


__all__ = ["prepare_anj_bank", "validate_anj_bank", "move_pose", "move_joints", "release_probe"]
