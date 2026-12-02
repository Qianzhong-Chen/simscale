"""AlphaNIST-J terminal outcome: the instrument's verifier rule plus the demo-pattern checks.

Kept from alphanist/outcome.DishOutcome (subclassed): released (both link_6 > 0.10 m from the object root),
supported (bin contact force > 0.05 N), stable dwell (speed < 0.10 m/s, displacement < 0.012 m over 2 s).
Replaced:
  * inside: the verifier's bin-opening rule (reset_manager/geometry.bin_opening_containment, vectorized for one
    object in its own bin): centre inside the outer rim rectangle and the inner opening, centre below the rim,
    nothing below the rim deeper than 10 mm in a wall or the floor, root height in (table+2 mm, table+0.4 m).
    Points are the verifier's (outer-profile rings, else the 8 bound corners). The old check (mesh footprint vs
    the OUTER bin bounds with a 1 cm margin) is dropped: on the SAM 3D bins the outer bounds are 2.7 cm wider than
    the inner walls.
  * orientation: plates may tilt up to 120 deg (contract cos >= -0.5; no flat-plate assumption); bowls and cups
    must stand upright (cos >= upright_cosine), as the demos place them.
Added (task brief):
  * hold_ok: settled gripper state while holding <= 0.17 (real holds 0.05-0.12; wider = body/wrong grasp).
    Holding = finger contact on the object, object off the table and not on the bin, for >= hold_settle_ticks.
  * opened: gripper state >= 0.9 at success (fully open after release).
  * returned: every active-arm joint within 0.15 rad of its episode start pose at success.
A wide hold ends the attempt early (it can never succeed): `arm_moved` is set, which the base step() treats as failed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
_POLICY = HERE.parents[2] / "policy"
if str(_POLICY) not in sys.path:
    sys.path.insert(0, str(_POLICY))
from alphanist.outcome import DishOutcome, quaternion_apply  # noqa: E402

SIDES = ("+x", "-x", "+y", "-y")


def opening_tensor(openings: list, device="cpu") -> dict:
    """Bin openings -> tensors: rim (B,), floor (B,), outer_half (B,2), inner (B,4 sides,[floor,rim])."""
    return {"rim": torch.tensor([o["rim_z_m"] for o in openings], device=device, dtype=torch.float32),
            "floor": torch.tensor([o["floor_z_m"] for o in openings], device=device, dtype=torch.float32),
            "outer": torch.tensor([o["outer_half_xy_m"] for o in openings], device=device, dtype=torch.float32),
            "inner": torch.tensor([[o["inner_half_m"][s] for s in SIDES] for o in openings], device=device,
                                  dtype=torch.float32)}


def points_tensor(point_sets: list, centres: list, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Pad per-asset verifier points to one (A, P, 3) tensor by repeating the first point (extrema unchanged)."""
    count = max(len(p) for p in point_sets)
    padded = [list(p) + [p[0]] * (count - len(p)) for p in point_sets]
    return (torch.tensor(padded, device=device, dtype=torch.float32),
            torch.tensor(centres, device=device, dtype=torch.float32))


def to_bin_frame(points: torch.Tensor, bin_pos: torch.Tensor, bin_yaw: torch.Tensor) -> torch.Tensor:
    """points (N,...,3) world/env -> bin frame (origin at the bin's bottom centre, axes along its sides)."""
    shape = (-1,) + (1,) * (points.ndim - 2)
    c, s = torch.cos(bin_yaw).reshape(shape), torch.sin(bin_yaw).reshape(shape)
    d = points - bin_pos.reshape(shape + (3,))
    return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]), -1)


def opening_containment(points_b: torch.Tensor, centre_b: torch.Tensor, opening: dict, *,
                        penetration_tolerance=0.010, rim_band=0.005) -> dict:
    """Vectorized bin_opening_containment for one object per env (no stacking). opening: per-env tensors."""
    rim, floor = opening["rim"][:, None], opening["floor"][:, None]
    inner = opening["inner"]  # (N, 4, 2)
    span = (rim - floor).clamp_min(1e-6)

    def half(side, z):
        at_floor, at_rim = inner[:, side, 0:1], inner[:, side, 1:2]
        t = ((z - floor) / span).clamp(0, 1)
        return at_floor + (at_rim - at_floor) * t

    x, y, z = points_b.unbind(-1)
    excess = torch.stack((x - half(0, z), -x - half(1, z), y - half(2, z), -y - half(3, z)), -1).amax(-1)
    below = z < rim - rim_band
    inside_xy = excess <= 0
    wall = torch.where(below & ~inside_xy, excess, torch.zeros_like(excess))
    ground = torch.where(below & inside_xy & (z < floor), floor - z, torch.zeros_like(z))
    penetration = torch.maximum(wall, ground).amax(-1)
    over_rim = torch.where(~below, excess, torch.full_like(excess, -1.)).amax(-1).clamp_min(0)
    cx, cy, cz = centre_b.unbind(-1)
    rim_level = opening["rim"]
    in_outer = (cx.abs() <= opening["outer"][:, 0]) & (cy.abs() <= opening["outer"][:, 1])

    def half_rim(side):
        return inner[:, side, 1]
    in_opening = (cx <= half_rim(0)) & (-cx <= half_rim(1)) & (cy <= half_rim(2)) & (-cy <= half_rim(3))
    below_rim = cz <= rim_level
    passed = in_outer & (penetration <= penetration_tolerance) & in_opening & below_rim
    return {"pass": passed, "in_outer": in_outer, "in_opening": in_opening, "below_rim": below_rim,
            "penetration": penetration, "over_rim": over_rim}


class AnJOutcome(DishOutcome):
    def __init__(self, num_envs, dt, device, *, upright_cosine=0.8, hold_gripper_max=0.17, release_gripper_min=0.9,
                 return_tolerance=0.15, hold_settle_ticks=10, hold_contact_force=0.5, hold_lift=0.01,
                 penetration_tolerance=0.010, rim_band=0.005, table_z=0.7517, early_stop_wide_hold=True,
                 require_open=True, require_return=True, require_hold=True, upright_rule=True, containment_margin=None,
                 **base):
        # containment_margin is the assignment fit margin (assignment.py); the success rule is the verifier's.
        super().__init__(num_envs, dt, device, containment_margin=containment_margin or 0.0, **base)
        self.upright_cosine, self.hold_gripper_max = upright_cosine, hold_gripper_max
        self.release_gripper_min, self.return_tolerance = release_gripper_min, return_tolerance
        self.hold_settle_ticks, self.hold_contact_force, self.hold_lift = hold_settle_ticks, hold_contact_force, hold_lift
        self.penetration_tolerance, self.rim_band, self.table_z = penetration_tolerance, rim_band, table_z
        self.early_stop_wide_hold = early_stop_wide_hold
        # The user (2026-11-18): "we don't need return to start pose". Checks stay reported; only success gating changes.
        self.require_open, self.require_return = require_open, require_return
        # anj_v2 (the user, 2026-11-18: "if the dish in bin it's a success"): the old DishOutcome criteria only, i.e.
        # no hold-width gate (require_hold false, early_stop_wide_hold false) and orientation_cosine for every type.
        self.require_hold, self.upright_rule = require_hold, upright_rule
        self.held_ticks = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.hold_max = torch.zeros(num_envs, device=device)
        self.ever_held = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, ids):
        super().reset(ids)
        self.held_ticks[ids] = 0
        self.hold_max[ids] = 0
        self.ever_held[ids] = False

    def update_anj(self, state, *, points_local, centre_local, lowest_z, bin_pos, bin_yaw, opening, grippers, support,
                   grip_force, gripper_state, arm_joint_pos, start_joint_pos, upright_required, origin_z=None):
        """state (N,13) object root (env-frame or world with origin_z); points_local (N,P,3); centre_local (N,3);
        lowest_z (N,) lowest mesh point; bin_pos (N,3), bin_yaw (N,); opening: per-env tensors (opening_tensor[idx]);
        grippers (N,2,3) both link_6 positions; support (N,) bin contact force; grip_force (N,) finger contact force;
        gripper_state (N,) active arm clip(q_left_finger/OPEN,0,1); arm_joint_pos / start_joint_pos (N,6);
        upright_required (N,) bool (bowls and cups)."""
        pos, quat = state[:, :3], state[:, 3:7]
        table = self.table_z + (0. if origin_z is None else origin_z)
        world = quaternion_apply(quat[:, None], points_local) + pos[:, None]
        centre = quaternion_apply(quat, centre_local) + pos
        geo = opening_containment(to_bin_frame(world, bin_pos, bin_yaw), to_bin_frame(centre[:, None], bin_pos, bin_yaw)[:, 0],
                                  opening, penetration_tolerance=self.penetration_tolerance, rim_band=self.rim_band)
        height_ok = (pos[:, 2] > table + .002) & (pos[:, 2] < table + .4)
        inside = geo["pass"] & height_ok
        clear = (torch.linalg.vector_norm(grippers - pos[:, None], dim=-1) > self.gripper_clearance).all(-1)
        cosine = 1 - 2 * (quat[:, 1].square() + quat[:, 2].square())
        oriented = (torch.where(upright_required, cosine >= self.upright_cosine, cosine >= self.orientation_cosine)
                    if self.upright_rule else cosine >= self.orientation_cosine)
        supported = support > self.support_force
        speed = torch.linalg.vector_norm(state[:, 7:10], dim=-1)
        self.positions[:, self.cursor] = pos
        self.speeds[:, self.cursor] = speed
        self.count.add_(1).clamp_max_(self.window)
        self.cursor = (self.cursor + 1) % self.window
        full = self.count == self.window
        stable = full & (self.speeds.amax(-1) < self.speed_limit) & (
            torch.linalg.vector_norm(self.positions - pos[:, None], dim=-1).amax(-1) < self.displacement_limit)
        holding = (grip_force > self.hold_contact_force) & (lowest_z > table + self.hold_lift) & ~supported
        self.held_ticks = torch.where(holding, self.held_ticks + 1, torch.zeros_like(self.held_ticks))
        settled_hold = self.held_ticks >= self.hold_settle_ticks
        self.ever_held |= settled_hold
        self.hold_max = torch.where(settled_hold, torch.maximum(self.hold_max, gripper_state), self.hold_max)
        hold_ok = self.hold_max <= self.hold_gripper_max
        opened = gripper_state >= self.release_gripper_min
        returned = (arm_joint_pos - start_joint_pos).abs().amax(-1) <= self.return_tolerance
        if self.early_stop_wide_hold:
            self.arm_moved |= ~hold_ok
        self.last_geometry = geo  # penetration / over_rim (m) for diagnostics; checks stay boolean
        checks = dict(inside=inside, released=clear, supported=supported, stable=stable, orientation=oriented,
                      hold_ok=hold_ok, opened=opened, returned=returned, settled=torch.ones_like(full),
                      held=self.ever_held.clone())
        success = inside & clear & supported & stable & oriented
        if self.require_hold:
            success = success & hold_ok
        if self.require_open:
            success = success & opened
        if self.require_return:
            success = success & returned
        return success, checks
