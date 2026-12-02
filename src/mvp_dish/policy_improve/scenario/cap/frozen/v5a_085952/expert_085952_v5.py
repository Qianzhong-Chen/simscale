"""CaP v5 expert for scene 085952_579_512f016d (jade plate + dark tumbler -> blue crate): v4's motions and grasps on a
strict one-arm-at-a-time schedule.

WIP 2026-11-17 16:50: done = v5 fast path (right plate -> rest, then left tumbler -> rest; v4 zone mutex / ETA overlap
removed; the idle arm's joint targets are held constant); next = arm / order / approach from cap/DEMO_PATTERN.md if
it differs.

    --policy py:<repo>/src/mvp_dish/policy_improve/scenario/cap/expert_085952_v5.py:Cap085952V5

Schedule (user, 2026-11-17: "one arm a time ... we never have both arms work on different objects in the demo"):
  1. right arm: plate rim pinch (v4 right_plate), carry, lower into the crate, release, retreat, back to its start pose;
  2. only then the left arm: tumbler finger-in rim pinch (v4 primitive), carry over the crate, release, retreat, back
     to its start pose. While one arm works the other one's command never changes (cap_core turn_take / turn_pass).
Unchanged from v4: plate pinch and tumbler grasp geometry, blended min-jerk moves, cheapest feasible orientations,
every commanded tick within 0.85 x the teleop p95 caps, gripper timing (1.0 s close starting 0.3 s before arrival;
0.9 s open, leaving half-way through it). Asset defects are not compensated (tags crate_width, rim_pinch_twist).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinematics as K  # noqa: E402
from cap_core import Z, quat_rot, unit  # noqa: E402
from expert_085952 import ASSET_DEFECTS, Cap085952, approach_vec  # noqa: E402


class Cap085952V5(Cap085952):
    def __init__(self, arm_order=("right", "left"), **kw):
        super().__init__(arm_order=list(arm_order), **kw)
        self.arm_order = tuple(arm_order)

    def describe(self):
        d = super().describe()
        d["asset_defects"] = ASSET_DEFECTS
        d["version"] = "v5"
        d["schedule"] = "strict one arm at a time: " + " -> ".join(self.arm_order)
        return d

    def setup_env(self, e):
        super().setup_env(e)
        e.flags.update(turn=0, active=None)

    # ------------------------------------------------------------------ program (strict one arm at a time)
    def program(self, e, side):
        k = self.arm_order.index(side)
        yield from self.turn_take(e, side, k)
        if side == "right":
            ok = yield from self.right_plate(e)
            yield from self.retreat(e, "right")
            c, _ = e.obj_pose(self.PLATE)
            e.log("right", "plate_released", ok=bool(ok), plate_pos=np.round(c, 3),
                  tilt_deg=round(self.plate_tilt_deg(e), 1))
        else:
            ok = yield from self.left_tumbler(e)
            yield from self.retreat(e, "left")
            e.log("left", "tumbler_released", ok=bool(ok), pos=np.round(e.obj_pose(self.TUMBLER)[0], 3))
        yield from self.rest(e, side)
        self.turn_pass(e, side, k)
        e.log(side, "program_done")
        while True:          # idle: the command never changes
            yield

    # ------------------------------------------------------------------ right: plate insert (v4 minus the zone mutex)
    def plate_insert(self, e, side):
        a = e.arm[side]
        rim = self.rim_z(e)
        pts = self.plate_points(e)
        centre = pts.mean(0)
        drop = float(a.pad_env()[2] - pts[:, 2].min())
        off = a.pad_env() - centre
        z_cross = max(rim + 0.03 + drop, a.pad_env(a.q_cmd)[2])
        tgt = self.bin_point(e, self.plate_xy_bin[0] + e.rng.uniform(-0.008, 0.008),
                             self.plate_xy_bin[1] + e.rng.uniform(-0.01, 0.01))
        R_now = K.fk(a.q_cmd)[:3, :3]
        over = np.array([tgt[0] + off[0], tgt[1] + off[1], z_cross])
        jaw = R_now[:, 0]
        cands = []
        for dz in (0.0, -0.15, 0.15, -0.3, 0.3, -0.45, -0.6, -0.75):
            for pitch in (0.0, 0.2, -0.2, 0.4):
                Rc = K.vec_to_rot(Z * dz) @ K.vec_to_rot(jaw * pitch) @ R_now
                cands.append((Rc, (dz, pitch)))
        sol = self.fastest_ik(e, side, over, cands)
        while sol is None and over[2] > rim + 0.015 + drop:
            over[2] -= 0.01
            sol = self.fastest_ik(e, side, over, cands)
        if sol is None:
            e.log(side, "plate_carry_ik_fail", over=np.round(over, 3), drop=round(drop, 3))
            return False
        e.log(side, "plate_carry", tag=sol[2], over=np.round(over, 3), drop=round(drop, 3), z_cross=round(z_cross, 3),
              tgt=np.round(tgt, 4))
        up = a.pad_env(a.q_cmd).copy()
        up[2] = over[2]
        if np.linalg.norm(up - a.pad_env(a.q_cmd)) > 0.01:
            yield from self.cart_move(e, side, up, R_now, vlin=0.12)
        yield from self.carry(e, side, sol[0], self.plate_points(e))
        yield from self.hold(e, side, 4)
        pts = self.plate_points(e)
        low = float(pts[:, 2].min())
        corr = tgt - pts.mean(0)
        dz = (self.floor_z(e) + 0.010) - low
        corr[2] = 0.0
        p_end = a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz])
        R1 = K.fk(a.q_cmd)[:3, :3]
        e.log(side, "plate_lower", corr_mm=np.round(1000 * corr, 1), dz=round(dz, 3))
        yield from self.lower_to(e, side, p_end, R1, self.plate_points(e), free_axis=R1[:, 0])
        yield from self.hold(e, side, 3)
        c, q = e.obj_pose(self.PLATE)
        e.log(side, "plate_lowered", plate_pos=np.round(c, 3), tilt_deg=round(self.plate_tilt_deg(e), 1),
              lowest_above_floor=round(float(self.plate_points(e)[:, 2].min() - self.floor_z(e)), 3))
        return True

    # ------------------------------------------------------------------ left: tumbler (v4 minus ETA / staging / zone)
    def left_tumbler(self, e):
        side = "left"
        a = e.arm[side]
        held = False
        for attempt in range(3):
            c, q = e.obj_pose(self.TUMBLER)
            Rt = quat_rot(q)
            if Rt[2, 2] < 0.8:
                e.log(side, "tumbler_not_upright", cos_tilt=round(float(Rt[2, 2]), 3))
                return False
            rim_c = c + e.tum_h * Rt[:, 2]
            plan = None
            sides = {"+y": 0.5 * math.pi, "-x": math.pi, "+y-x": 0.75 * math.pi}
            order = [e.tum_side] + [s for s in sides if s != e.tum_side]
            for sname in order:
                ang = sides[sname] + e.rng.uniform(-1, 1) * e.jitter_m / e.tum_r + 0.3 * attempt * (-1) ** attempt
                rho = np.array([math.cos(ang), math.sin(ang), 0.0])
                t = np.cross(Z, rho)
                pin = rim_c + (e.tum_r - 0.0015) * rho - 0.009 * Z
                for el in (e.tum_el, e.tum_el - 15, e.tum_el + 15, -90.0):
                    for ts in (-1, 1):
                        ap = math.cos(math.radians(el)) * ts * t + math.sin(math.radians(el)) * Z
                        for js in (1, -1):
                            R0 = K.gripper_frame(ap, js * rho)
                            pre = pin - 0.08 * ap + np.array([0, 0, 0.02])
                            via = pre + np.array([0, 0, 0.08])
                            lift = pin + np.array([0, 0, 0.12])
                            chain = self.plan_chain(e, side, [(via, R0), (pre, R0), (pin, R0), (lift, R0)])
                            if chain is not None:
                                plan = dict(pin=pin, pre=pre, via=via, R0=R0, chain=chain, lift=lift, side=sname,
                                            el=el)
                                break
                        if plan:
                            break
                    if plan:
                        break
                if plan:
                    break
            if plan is None:
                e.log(side, "tumbler_plan_fail", attempt=attempt)
                return False
            e.log(side, "tumbler_plan", attempt=attempt, rim_side=plan["side"], el=plan["el"],
                  pin=np.round(plan["pin"], 4))
            # one blended approach (start -> via -> pre) at the capped speed, then the descent onto the rim with the
            # 1.0 s close starting close_lead_s before it ends (v4 gripper timing)
            cp1 = self.cart_path(e, side, plan["chain"][0], plan["pre"], plan["R0"])
            segs = [plan["chain"][0], cp1] if cp1 is not None else [plan["chain"][0], plan["chain"][1]]
            yield from self.path_move(e, side, segs, g_goal=1.0)
            desc = self.cart_path(e, side, a.q_cmd, plan["pin"], plan["R0"])
            if desc is not None:
                yield from self.path_move(e, side, [desc], smooth=0, close_lead_s=self.close_lead_s)
            else:
                yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.09)
                yield from self.grip(e, side, 0.0)
            yield from self.hold(e, side, 3)
            z0 = float(e.obj_pose(self.TUMBLER)[0][2])
            yield from self.cart_move(e, side, plan["pin"] + np.array([0, 0, 0.05]), plan["R0"], vlin=0.08)
            yield from self.hold(e, side, 1)
            z1 = float(e.obj_pose(self.TUMBLER)[0][2])
            e.log(side, "tumbler_lift_check", g_meas=round(a.g_meas, 3), dz=round(z1 - z0, 3))
            if z1 - z0 < 0.025:
                yield from self.grip(e, side, 1.0)
                yield from self.hold(e, side, 6)
                yield from self.cart_move(e, side, plan["pre"] + np.array([0, 0, 0.04]), None, vlin=0.1)
                continue
            held = True
            break
        if not held:
            return False
        rim = self.rim_z(e)
        op = self.bin_frame(e)[2]
        target = self.bin_point(e, -0.025 + e.rng.uniform(-0.01, 0.01),
                                float(op["inner_half_m"]["+y"][0]) - self.tumbler_y_in)
        pts = self.tumbler_points(e)
        drop = float(a.pad_env()[2] - pts[:, 2].min())
        off = a.pad_env() - pts.mean(0)
        over = np.array([target[0] + off[0], target[1] + off[1], rim + 0.035 + drop])
        cands = []
        for el in (-15.0, -30.0, 0.0, -45.0):
            for az in (-45, -60, -30, -75, -15, -90, 0):
                ap = approach_vec((math.cos(math.radians(az)), math.sin(math.radians(az))), el)
                j = unit(np.cross(Z, ap))
                for js in (1, -1):
                    cands.append((K.gripper_frame(ap, js * j), (el, az, js)))
        sol = self.fastest_ik(e, side, over, cands)
        if sol is None:
            e.log(side, "tumbler_drop_ik_fail", over=np.round(over, 3))
            return False
        e.log(side, "tumbler_carry", tag=sol[2], over=np.round(over, 3), drop=round(drop, 3),
              tgt=np.round(target, 4))
        yield from self.carry(e, side, sol[0], self.tumbler_points(e))
        yield from self.hold(e, side, 5)
        pts = self.tumbler_points(e)
        corr = target - pts.mean(0)
        corr[2] = 0.0
        low = float(pts[:, 2].min())
        dz = min(0.0, (rim + 0.025) - low)
        if np.linalg.norm(corr) > 0.008 or dz < -0.005:
            Rn = K.fk(a.q_cmd)[:3, :3]
            yield from self.cart_move(e, side, a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz]), Rn, vlin=0.08)
            yield from self.hold(e, side, 4)
        e.log(side, "tumbler_lowered", corr_mm=np.round(1000 * corr, 1),
              lowest_above_rim=round(float(self.tumbler_points(e)[:, 2].min() - rim), 3))
        return True
