"""Code-as-policy expert for scene 091502_838_b7bdf76d (gray tub; orange cup and green cup in the far back corners,
red bowl near-left, small mustard plate near-right).

    --policy py:<repo>/src/mvp_dish/policy_improve/scenario/cap/expert_091502.py:Cap091502

Strategy (privileged state, re-planned at each phase start; teleop-like motion from cap_core):
  left arm:  red bowl (rim pinch, fingers tilted along the rim) -> tub front-left slot, then the orange cup
             (body grasp, horizontal approach from the arm's side, so the cup cannot tip) -> tub back-left slot;
  right arm: mustard plate (rim pinch) -> tub front-right slot, then the green cup (body grasp) -> back-right slot.
  Near objects first, both arms in parallel, far cups right after (no park phase, the sim/real failure mode).
  Every pick is lifted straight up before any sideways move (corner posts), every carry crosses the tub wall with
  the object's lowest point >= rim + 2.5 cm, and objects are lowered to ~1 cm above the floor before release
  (cups upright, plates face up). One arm over the tub at a time (a tub lock).
  Both arms park at their start pose at the end (verifier: released + 2 s stable).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinematics as K  # noqa: E402
import collision as C  # noqa: E402
from cap_core import CapExpert, Z, quat_rot, unit  # noqa: E402

ASSET_DEFECTS = []


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def approach_vec(dxy, el_deg):
    d = unit([dxy[0], dxy[1], 0.0])
    return math.cos(math.radians(el_deg)) * d + math.sin(math.radians(el_deg)) * Z


class Cap091502(CapExpert):
    # (asset, grasp, slot (bin-frame x, y))
    # v4: the left starts with the far orange cup and the right with the near plate, so the two arms reach the tub
    # at different times (v3: both near objects first -> one arm held its object while waiting for the tub)
    TASKS = {"left": [("orange_cup", "body", (0.095, 0.135)), ("red_bowl", "rim", (-0.075, 0.115))],
             "right": [("mustard_plate_small", "rim", (-0.075, -0.115)), ("green_cup", "body", (0.095, -0.135))]}

    def __init__(self, cup_grasp_h=0.045, n_plan_cands=4, last_task_eta_s=16.0, always_stage=False,
                 close_lead_s=0.3, cup_close_lead_s=0.2, **kw):
        super().__init__(cup_grasp_h=cup_grasp_h, n_plan_cands=n_plan_cands, last_task_eta_s=last_task_eta_s,
                         always_stage=always_stage, close_lead_s=close_lead_s, cup_close_lead_s=cup_close_lead_s,
                         **kw)
        self.close_lead_s = float(close_lead_s)
        self.cup_close_lead_s = float(cup_close_lead_s)
        self.always_stage = bool(always_stage)
        self.last_task_eta_s = float(last_task_eta_s)
        self.cup_grasp_h = float(cup_grasp_h)
        self.n_plan_cands = int(n_plan_cands)

    def describe(self):
        d = super().describe()
        d["asset_defects"] = ASSET_DEFECTS
        d["scene"] = "091502_838_b7bdf76d"
        return d

    def setup_env(self, e):
        e.q_park = {s: e.arm[s].q_cmd.copy() for s in ("left", "right")}
        e.flags.update(tub_owner=None)
        e.geo = {}
        for o in e.scene["objects"]:
            prof = o.get("outer_profile_m")
            r = float(o["local_bounds_m"][1][0])
            h = float(o["local_bounds_m"][1][2])
            if not prof:
                prof = [[0, 0], [r * 0.8, 0], [r, h]]
            e.geo[o["asset_id"]] = {"r": r, "h": h, "prof": np.asarray(prof, float)}

    # ------------------------------------------------------------------ geometry
    def obj_points(self, e, asset, n_theta=16):
        c, q = e.obj_pose(asset)
        R = quat_rot(q)
        g = e.geo[asset]
        th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        rings = [np.stack([rr * np.cos(th), rr * np.sin(th), np.full_like(th, zz)], 1) for rr, zz in g["prof"] if rr > 0]
        P = np.concatenate(rings)
        return (R @ P.T).T + c

    def tilt_deg(self, e, asset):
        R = quat_rot(e.obj_pose(asset)[1])
        return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))

    def bin_frame(self, e):
        b = e.bin
        return np.asarray(b["pos"], float), rot_z(float(b["yaw"])), b["opening"]

    def bin_point(self, e, xb, yb, zb=0.0):
        p, R, _ = self.bin_frame(e)
        return p + R @ np.array([xb, yb, zb])

    def rim_z(self, e):
        p, _, op = self.bin_frame(e)
        return p[2] + float(op["rim_z_m"])

    def floor_z(self, e):
        p, _, op = self.bin_frame(e)
        return p[2] + float(op["floor_z_m"])

    def bin_clear(self, e, side, q):
        """Clearance (m) of the gripper sample points from the tub's outer box (negative = collision)."""
        b = e.bin
        hx, hy = b["local_bounds_m"][1][0], b["local_bounds_m"][1][1]
        return C.bin_clearance(q, e.arm[side].base, b["pos"], float(b["yaw"]), (hx, hy),
                               float(b["opening"]["rim_z_m"]), margin=0.0)

    def chain_cost(self, side, q0, qs):
        """Capped duration (s) of moving q0 -> qs[0] -> qs[1] -> ... (v4 plan selection)."""
        t, q = 0.0, q0
        for qq in qs:
            t += self.cap_cost(side, q, qq)
            q = qq
        return t

    def plan_chain(self, e, side, waypoints, seed=None, min_clear=None):
        q = e.arm[side].q_cmd if seed is None else seed
        out = []
        for p, R in waypoints:
            q = self.ik(e, side, p, R, seed=q)
            if q is None:
                return None
            if min_clear is not None and self.bin_clear(e, side, q) < min_clear:
                return None
            out.append(q)
        return out

    # ------------------------------------------------------------------ programs
    def program(self, e, side):
        if side == "left":
            yield   # v4: let the right plan first (it publishes its tub-zone ETA)
        for k_task, (asset, grasp, slot) in enumerate(self.TASKS[side]):
            if k_task == len(self.TASKS[side]) - 1:   # v4: rough ETA of our finish (pick ~5 s, carry/place ~6 s)
                e.flags[f"{side}_done_eta"] = e.tick / 30 + self.last_task_eta_s
            if self.tilt_deg(e, asset) > 30:
                e.log(side, "skip_not_upright", asset=asset)
                continue
            if grasp == "rim":
                ok = yield from self.pick_rim(e, side, asset)
            else:
                ok = yield from self.pick_body(e, side, asset)
            if not ok:
                e.log(side, "pick_failed", asset=asset)
                yield from self.retreat(e, side)
                continue
            yield from self.place(e, side, asset, slot)
            yield from self.retreat(e, side)       # v4: opens and leaves half-way through the open
            e.flags[f"{side}_placed_current"] = True
            e.log(side, "released", asset=asset, pos=np.round(e.obj_pose(asset)[0], 3),
                  tilt=round(self.tilt_deg(e, asset), 1))
            self.zone_release(e, side)
        e.flags[f"{side}_done"] = True
        other = "right" if side == "left" else "left"
        eta = e.flags.get(f"{other}_done_eta")
        dur = None if e.flags.get(f"{other}_done") else (eta - e.tick / 30 if eta else None)
        yield from self.park(e, side, duration=dur)

    def retreat(self, e, side, back=0.07, up=0.08):
        """Back off along the approach and up; if still closed, leave half-way through the 0.9 s open (v4)."""
        a = e.arm[side]
        T = K.fk(a.q_cmd)
        p = a.pad_env(a.q_cmd) - back * T[:3, 2] + np.array([0, 0, up])
        q = self.ik(e, side, p, T[:3, :3], free_axis=T[:3, 0], extra_seeds=False)
        if q is None:
            q = self.ik(e, side, a.pad_env(a.q_cmd) + np.array([0, 0, up]), T[:3, :3], free_axis=T[:3, 2],
                        extra_seeds=False)
        if q is None or np.abs(q - a.q_cmd).max() >= 1.0:
            if a.g_cmd < 0.9:
                yield from self.grip(e, side, 1.0)
            return
        if a.g_cmd < 0.9:
            yield from self.grip_then_move(e, side, 1.0, q, overlap=0.5)
        else:
            yield from self.joint_move(e, side, q)

    def timed_approach(self, e, side, segs, plan):
        """v4: blended approach to the pre-grasp. Publishes this arm's tub-zone ETA (arrival + descent + close +
        lift); if the other arm will hold the tub zone later than we could use it, arrive just in time instead of
        early (a slower approach keeps moving instead of hovering at the pre-grasp)."""
        other = "right" if side == "left" else "left"
        appr = self.plan_path(e, side, segs)
        if appr is None:
            return
        t_appr = len(appr[0]) / 30
        t_pick = 1.875 * float(np.linalg.norm(plan["pin"] - plan["pre"])) / (0.09 * e.speed) + 1.0 + 0.1 + 1.3
        e.flags[f"{side}_zone_eta"] = e.tick / 30 + t_appr + t_pick
        eta_other = e.flags.get(f"{other}_zone_eta")
        if (eta_other is not None and e.arm[other].holding is False and eta_other > e.tick / 30 + t_appr
                and e.flags.get(f"{other}_zone_eta_used") is not True):
            appr2 = self.plan_path(e, side, segs, t_min=(eta_other - e.tick / 30) * e.speed)
            if appr2 is not None:
                appr = appr2
                e.flags[f"{side}_zone_eta"] = eta_other + t_pick
        yield from self.play_traj(e, side, appr, g_goal=1.0)

    def wait_before_pick(self, e, side, timeout_s=20.0):
        e.flags[f"{side}_placed_current"] = False
        yield from self._wait_before_pick(e, side, timeout_s)

    def _wait_before_pick(self, e, side, timeout_s=20.0):
        """v4: don't close on an object while the other arm holds one that is not yet in the tub: wait (not
        holding anything) until the other arm enters the tub zone or lets go; our pick + carry then takes about as
        long as its stay in the zone."""
        other = "right" if side == "left" else "left"
        n = 0
        while (e.arm[other].holding and e.flags.get("zone") not in (other,) and n < timeout_s * 30):
            n += 1
            yield
        if n:
            e.log(side, "waited_before_pick", s=round(n / 30, 2))

    def park(self, e, side, duration=None):
        a = e.arm[side]
        yield from self.transfer(e, side, e.q_park[side], z_min=a.pad_env(a.q_cmd)[2], duration=duration)
        e.log(side, "parked")
        while True:
            yield

    # ------------------------------------------------------------------ picks
    def pick_rim(self, e, side, asset):
        """Rim pinch (bowls, plates): jaw radial, fingers tilted along the rim tangent."""
        a = e.arm[side]
        g = e.geo[asset]
        flat = g["h"] < 0.04
        for attempt in range(3):
            c, q = e.obj_pose(asset)
            Rq = quat_rot(q)
            rel = c[:2] - a.base[:2]
            base_ang = math.atan2(-rel[1], -rel[0])                 # rim point facing the arm base
            found = []
            for dang in (0.0, 0.7, -0.7, 1.4, -1.4):
                ang = base_ang + dang + e.rng.uniform(-1, 1) * e.jitter_m / g["r"] + 0.25 * attempt
                rho = np.array([math.cos(ang), math.sin(ang), 0.0])
                t = np.cross(Z, rho)
                top = c + g["h"] * Rq[:, 2]
                pin = top + (g["r"] - 0.0035) * rho - (0.004 if flat else 0.009) * Z
                if flat:
                    pin[2] = c[2] + max(g["h"] - 0.003, 0.019)
                for el in (-45.0, -60.0, -30.0, -75.0):
                    for ts in (1, -1):
                        ap = math.cos(math.radians(el)) * ts * t + math.sin(math.radians(el)) * Z
                        for js in (1, -1):
                            R0 = K.gripper_frame(ap, js * rho)
                            pre = pin - 0.08 * ap + np.array([0, 0, 0.02])
                            via = pre + np.array([0, 0, 0.08])
                            lift = pin + np.array([0, 0, 0.12])
                            ch = self.plan_chain(e, side, [(via, R0), (pre, R0), (pin, R0), (lift, R0)],
                                                 min_clear=0.015)
                            if ch is not None:
                                found.append(dict(pin=pin, pre=pre, R0=R0, chain=ch, lift=lift, el=el, ang=ang,
                                                  cost=self.chain_cost(side, a.q_cmd, ch[:3])))
                        if len(found) >= self.n_plan_cands:
                            break
                    if len(found) >= self.n_plan_cands:
                        break
                if len(found) >= self.n_plan_cands:
                    break
            plan = min(found, key=lambda d: d["cost"]) if found else None   # v4: cheapest approach under the caps
            if plan is None:
                e.log(side, "rim_plan_fail", asset=asset, attempt=attempt)
                return False
            e.log(side, "rim_plan", asset=asset, attempt=attempt, el=plan["el"],
                  ang_deg=round(math.degrees(plan["ang"]), 1), pin=np.round(plan["pin"], 4))
            # v4: one blended approach start -> via -> pre (no stops), then the final straight approach
            cp1 = self.cart_path(e, side, plan["chain"][0], plan["pre"], plan["R0"])
            segs = [plan["chain"][0], cp1] if cp1 is not None else [plan["chain"][0], plan["chain"][1]]
            yield from self.timed_approach(e, side, segs, plan)
            yield from self.wait_before_pick(e, side)
            # v4: the 1.0 s close starts 0.3 s before the vertical descent onto the rim ends (fingers still wide)
            desc = self.cart_path(e, side, a.q_cmd, plan["pin"], plan["R0"])
            if desc is not None:
                yield from self.path_move(e, side, [desc], smooth=0, close_lead_s=self.close_lead_s)
            else:
                yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.09)
                yield from self.grip(e, side, 0.0)
            yield from self.hold(e, side, 2)
            z0 = float(self.obj_points(e, asset)[:, 2].max())
            yield from self.cart_move(e, side, plan["pin"] + np.array([0, 0, 0.05]), plan["R0"], vlin=0.06)
            yield from self.hold(e, side, 1)
            z1 = float(self.obj_points(e, asset)[:, 2].max())
            e.log(side, "rim_lift_check", asset=asset, g_meas=round(a.g_meas, 3), rise=round(z1 - z0, 3))
            if z1 - z0 < 0.025 or a.g_meas < 0.01:
                yield from self.grip(e, side, 1.0)
                yield from self.hold(e, side, 6)
                yield from self.cart_move(e, side, plan["pre"] + np.array([0, 0, 0.04]), None, vlin=0.1)
                continue
            return True   # v4: the carry (place) lifts as far as the tub wall needs
        return False

    def pick_body(self, e, side, asset):
        """Cup body grasp: horizontal approach from the arm's side, jaw across the body at ~45 % height."""
        a = e.arm[side]
        g = e.geo[asset]
        for attempt in range(3):
            c, q = e.obj_pose(asset)
            Rq = quat_rot(q)
            rel = c[:2] - a.base[:2]
            az0 = math.atan2(rel[1], rel[0])
            hg = self.cup_grasp_h + e.rng.uniform(-0.006, 0.006)
            pin = c + hg * Rq[:, 2]
            found = []
            for daz in (0.0, -0.25, 0.25, -0.5, 0.5):
                for el in (0.0, -15.0, 10.0, -30.0):
                    az = az0 + daz + e.rng.uniform(-0.05, 0.05)
                    ap = approach_vec((math.cos(az), math.sin(az)), el)
                    j = unit(np.cross(Z, ap))
                    for js in (1, -1):
                        R0 = K.gripper_frame(ap, js * j)
                        if R0[:, 1] @ Z < 0.2:      # link_6 +y up: pads below the wrist axis, body clear of the table
                            continue
                        pre = pin - 0.10 * ap + np.array([0, 0, 0.01])
                        via = pre + np.array([0, 0, 0.06])
                        lift = pin + np.array([0, 0, 0.16])
                        ch = self.plan_chain(e, side, [(via, R0), (pre, R0), (pin, R0), (lift, R0)],
                                             min_clear=0.015)
                        if ch is not None:
                            found.append(dict(pin=pin, pre=pre, R0=R0, chain=ch, lift=lift, az=az, el=el,
                                              cost=self.chain_cost(side, a.q_cmd, ch[:3])))
                    if len(found) >= self.n_plan_cands:
                        break
                if len(found) >= self.n_plan_cands:
                    break
            plan = min(found, key=lambda d: d["cost"]) if found else None   # v4: cheapest approach under the caps
            if plan is None:
                e.log(side, "body_plan_fail", asset=asset, attempt=attempt)
                return False
            e.log(side, "body_plan", asset=asset, attempt=attempt, az_deg=round(math.degrees(plan["az"]), 1),
                  el=plan["el"], pin=np.round(plan["pin"], 4))
            # v4: one blended approach start -> via -> pre (no stops), then the final straight approach
            cp1 = self.cart_path(e, side, plan["chain"][0], plan["pre"], plan["R0"])
            segs = [plan["chain"][0], cp1] if cp1 is not None else [plan["chain"][0], plan["chain"][1]]
            yield from self.timed_approach(e, side, segs, plan)
            yield from self.wait_before_pick(e, side)
            # final straight approach onto the cup body, aimed at the cup's current pose (re-centred if it moved);
            # v4: the 1.0 s close starts `cup_close_lead_s` before arrival (fingers still ~9 cm apart)
            c2, q2 = e.obj_pose(asset)
            pin2 = c2 + hg * quat_rot(q2)[:, 2]
            desc = self.cart_path(e, side, a.q_cmd, pin2, plan["R0"])
            if desc is not None and self.cup_close_lead_s > 0:
                yield from self.path_move(e, side, [desc], smooth=0, close_lead_s=self.cup_close_lead_s)
            else:
                yield from self.cart_move(e, side, pin2, plan["R0"], vlin=0.09)
                yield from self.settle(e, side, pin2, plan["R0"], ticks=3)
                yield from self.grip(e, side, 0.0)
            yield from self.hold(e, side, 2)
            z0 = float(e.obj_pose(asset)[0][2])
            yield from self.cart_move(e, side, a.pad_env(a.q_cmd) + np.array([0, 0, 0.05]), plan["R0"], vlin=0.06)
            yield from self.hold(e, side, 1)
            z1 = float(e.obj_pose(asset)[0][2])
            e.log(side, "body_lift_check", asset=asset, g_meas=round(a.g_meas, 3), dz=round(z1 - z0, 3),
                  tilt=round(self.tilt_deg(e, asset), 1))
            if z1 - z0 < 0.03:
                yield from self.grip(e, side, 1.0)
                yield from self.hold(e, side, 6)
                T = K.fk(a.q_cmd)
                yield from self.cart_move(e, side, a.pad_env(a.q_cmd) - 0.08 * T[:3, 2] + np.array([0, 0, 0.03]),
                                          None, vlin=0.1)
                if self.tilt_deg(e, asset) > 30:
                    e.log(side, "cup_tipped", asset=asset)
                    return False
                continue
            return True   # v4: the carry (place) lifts as far as the tub wall needs
        return False

    # ------------------------------------------------------------------ place
    def place(self, e, side, asset, slot):
        a = e.arm[side]
        rim = self.rim_z(e)
        tgt = self.bin_point(e, slot[0] + e.rng.uniform(-0.01, 0.01), slot[1] + e.rng.uniform(-0.01, 0.01))
        pts = self.obj_points(e, asset)
        drop = float(a.pad_env()[2] - pts[:, 2].min())
        off = a.pad_env() - pts.mean(0)
        R_now = K.fk(a.q_cmd)[:3, :3]
        z_cross = max(rim + 0.03 + drop, a.pad_env(a.q_cmd)[2])
        over = np.array([tgt[0] + off[0], tgt[1] + off[1], z_cross])
        jaw = R_now[:, 0]
        cands = []
        for dz in (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9):
            for pitch in (0.0, 0.25, -0.25, 0.5, -0.5):
                cands.append((rot_z(dz) @ K.vec_to_rot(jaw * pitch) @ R_now, (dz, pitch)))
        rel = tgt[:2] - a.base[:2]
        az0 = math.degrees(math.atan2(rel[1], rel[0]))
        for el in (-30.0, -15.0, 0.0, -45.0, -60.0):
            for daz in (0, -30, 30, -60, 60):
                ap = approach_vec((math.cos(math.radians(az0 + daz)), math.sin(math.radians(az0 + daz))), el)
                j = unit(np.cross(Z, ap))
                for js in (1, -1):
                    cands.append((K.gripper_frame(ap, js * j), ("gen", el, daz, js)))
        sol = self.fastest_ik(e, side, over, cands)
        while sol is None and over[2] > rim + 0.015 + drop:
            over[2] -= 0.01
            sol = self.fastest_ik(e, side, over, cands)
        if sol is None:
            e.log(side, "place_ik_fail", asset=asset, over=np.round(over, 3))
            return False
        e.log(side, "place_carry", asset=asset, tag=sol[2], over=np.round(over, 3), drop=round(drop, 3))
        pts = self.obj_points(e, asset)
        other = "right" if side == "left" else "left"
        if e.flags.get("zone") not in (None, side) or e.arm[other].holding or self.always_stage:
            # v4: the other arm is over the tub: wait just outside the tub (on our side), then go in
            bp, Rb, op = self.bin_frame(e)
            sgn = 1.0 if side == "left" else -1.0
            stage = over.copy()
            stage[:2] = (bp + Rb @ np.array([(Rb.T @ (over - bp))[0], sgn * (op["outer_half_xy_m"][1] + 0.06), 0]))[:2]
            stage[:2] += off[:2]
            st = self.fastest_ik(e, side, stage, [(sol[1], "over_R")] + cands[:20])
            if st is not None:
                yield from self.carry(e, side, st[0], pts)
                pts = self.obj_points(e, asset)
        yield from self.zone_acquire(e, side)
        other = "right" if side == "left" else "left"
        if not self.TASKS[side] or asset == self.TASKS[side][-1][0]:   # last object: publish our done ETA
            e.flags[f"{side}_done_eta"] = (e.tick / 30 + self.cap_cost(side, a.q_cmd, sol[0]) + 0.3 + 1.5 + 1.0 +
                                           self.cap_cost(side, sol[0], e.q_park[side]))
        yield from self.carry(e, side, sol[0], pts)
        yield from self.hold(e, side, 2)
        pts = self.obj_points(e, asset)
        corr = tgt - pts.mean(0)
        corr[2] = 0.0
        low = float(pts[:, 2].min())
        dz = (self.floor_z(e) + 0.012) - low
        R1 = K.fk(a.q_cmd)[:3, :3]
        e.log(side, "place_lower", asset=asset, corr_mm=np.round(1000 * corr, 1), dz=round(dz, 3))
        yield from self.lower_to(e, side, a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz]), R1,
                                 self.obj_points(e, asset), vlin=0.12)
        yield from self.hold(e, side, 2)
        # v4: the release (open, leave half-way through the open) happens in retreat()
        return True
