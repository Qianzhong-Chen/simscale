"""Code-as-policy expert for scene 085952_579_512f016d (jade plate + dark tumbler -> blue crate on the right).

    --policy py:/home/david_chen/yamlab/src/mvp_dish/policy_improve/scenario/cap/expert_085952.py:Cap085952

Strategy (privileged state, re-planned at each phase start; teleop-like motion from cap_core):
  plate (right arm):  rim pinch on the plate's back-right rim (jaw radial, fingers tilted ~45 deg along the rim),
      slow lift: the plate tips up on its far edge and then hangs on edge below the pinch, its plane at
      `plate_phi_deg` (45) from the crate's long axis. The wrist turns toward a horizontal, forward-left approach
      as it rises (the YAM cannot hold a top-down approach above ~15 cm). Carried on edge over the crate wall
      (lowest point >= rim + 3 cm), lowered on edge into the crate's -y half until ~1 cm above the floor, released;
      it falls over and ends tilted/leaning inside (crate only 1-9 mm wider than the plate: tag crate_width).
  tumbler (left arm): rim pinch from above-forward on the tumbler's left rim, lift, wait until the right arm has
      left the crate, carry over the crate's free +y end and release above the opening. No mid-air handover beside
      the crate wall (the real failure); the left arm places it directly.
  Both arms then park at their start pose (verifier: released + 2 s stable).
Asset defects are not worked around (no object writes, no penetration tricks); episodes carry
asset_defects ["crate_width", "rim_pinch_twist"] in describe().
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

ASSET_DEFECTS = ["crate_width", "rim_pinch_twist"]


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def approach_vec(dxy, el_deg):
    d = unit([dxy[0], dxy[1], 0.0])
    return math.cos(math.radians(el_deg)) * d + math.sin(math.radians(el_deg)) * Z


class Cap085952(CapExpert):
    PLATE = "jade_plate"
    TUMBLER = "dark_tumbler"

    def __init__(self, plate_phi_deg=45.0, plate_el_deg=-45.0, carry_h=0.42, plate_xy_bin=(-0.005, -0.05),
                 tumbler_y_in=0.065, plate_lean_off=None, **kw):
        super().__init__(plate_phi_deg=plate_phi_deg, plate_el_deg=plate_el_deg, carry_h=carry_h,
                         plate_xy_bin=list(plate_xy_bin), tumbler_y_in=tumbler_y_in, plate_lean_off=plate_lean_off,
                         **kw)
        # plate_lean_off (m): if set, place the plate's LOWEST point at the target (offset back by this much from the
        # direction the plate leans), so it tips onto a wall at a steep angle instead of falling flat and jamming
        # between the 1-9 mm-wider crate walls (crate_width); None = centre the plate's centroid (v3 behaviour).
        self.plate_lean_off = None if plate_lean_off is None else float(plate_lean_off)
        self.plate_phi_deg = float(plate_phi_deg)
        self.plate_el_deg = float(plate_el_deg)
        self.carry_h = float(carry_h)
        self.plate_xy_bin = np.asarray(plate_xy_bin, float)
        self.tumbler_y_in = float(tumbler_y_in)

    def describe(self):
        d = super().describe()
        d["asset_defects"] = ASSET_DEFECTS
        d["scene"] = "085952_579_512f016d"
        return d

    # ------------------------------------------------------------------ geometry
    def setup_env(self, e):
        objs = {o["asset_id"]: o for o in e.scene["objects"]}
        p, t = objs[self.PLATE], objs[self.TUMBLER]
        e.plate_r = float(p["local_bounds_m"][1][0])                 # 0.1315 outer rim radius
        e.plate_h = float(p["local_bounds_m"][1][2])                 # 0.025
        prof = p.get("outer_profile_m") or [[0, 0], [e.plate_r * 0.87, 0]]
        e.plate_r_base = float(prof[1][0])
        e.tum_r = float(t["local_bounds_m"][1][0])                   # 0.049 rim radius
        e.tum_h = float(t["local_bounds_m"][1][2])                   # 0.134
        tprof = t.get("outer_profile_m") or [[0, 0], [e.tum_r * 0.8, 0], [e.tum_r, e.tum_h]]
        e.tum_r_base = float(tprof[1][0])
        e.q_park = {s: e.arm[s].q_cmd.copy() for s in ("left", "right")}
        e.flags.update(plate_done=False, plate_ok=False, plate_lifted=False)
        v = e.variant or {}
        e.phi = math.radians(v.get("plate_phi_deg", self.plate_phi_deg))
        e.phi += e.rng.uniform(-1, 1) * e.jitter_m / 0.13            # +-1 cm along the rim
        e.el0 = float(v.get("plate_el_deg", self.plate_el_deg))
        e.pinch_in = 0.0095 + e.rng.uniform(-0.002, 0.002)          # radial inset of the pinch from the rim edge
        e.pinch_h = float(v.get("plate_pinch_h", 0.024)) + e.rng.uniform(-0.002, 0.002)
        e.tum_side = v.get("tumbler_side", "+y")
        e.tum_el = float(v.get("tumbler_el_deg", -45.0))
        e.carry_h = float(v.get("carry_h", self.carry_h))

    def plate_points(self, e, n_theta=24):
        """Env-frame points of the plate's rim lip ring and base ring."""
        c, q = e.obj_pose(self.PLATE)
        R = quat_rot(q)
        th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        lip = np.stack([e.plate_r * np.cos(th), e.plate_r * np.sin(th), np.full_like(th, e.plate_h)], 1)
        base = np.stack([e.plate_r_base * np.cos(th), e.plate_r_base * np.sin(th), np.zeros_like(th)], 1)
        return (R @ np.concatenate([lip, base]).T).T + c

    def plate_tilt_deg(self, e):
        R = quat_rot(e.obj_pose(self.PLATE)[1])
        return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))

    def tumbler_points(self, e, n_theta=16):
        c, q = e.obj_pose(self.TUMBLER)
        R = quat_rot(q)
        th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
        top = np.stack([e.tum_r * np.cos(th), e.tum_r * np.sin(th), np.full_like(th, e.tum_h)], 1)
        bot = np.stack([e.tum_r_base * np.cos(th), e.tum_r_base * np.sin(th), np.zeros_like(th)], 1)
        return (R @ np.concatenate([top, bot]).T).T + c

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
        """Clearance (m) of the gripper sample points from the crate's outer box (negative = collision)."""
        b = e.bin
        hx, hy = b["local_bounds_m"][1][0], b["local_bounds_m"][1][1]
        return C.bin_clearance(q, e.arm[side].base, b["pos"], float(b["yaw"]), (hx, hy),
                               float(b["opening"]["rim_z_m"]), margin=0.0)

    # ------------------------------------------------------------------ programs
    def program(self, e, side):
        return self.left_program(e) if side == "left" else self.right_program(e)

    def right_program(self, e):
        ok = yield from self.right_plate(e)
        e.flags["plate_ok"] = bool(ok)
        e.flags["plate_lifted"] = True
        yield from self.retreat(e, "right")
        e.flags["plate_done"] = True
        yield from self.park(e, "right")

    def left_program(self, e):
        yield from self.left_tumbler(e)
        yield from self.retreat(e, "left")
        yield from self.park(e, "left")

    def retreat(self, e, side, back=0.07, up=0.10):
        a = e.arm[side]
        if a.g_cmd < 0.9:
            yield from self.grip(e, side, 1.0)
            yield from self.hold(e, side, 6)
        T = K.fk(a.q_cmd)
        p = a.pad_env(a.q_cmd) - back * T[:3, 2] + np.array([0, 0, up])
        q = self.ik(e, side, p, T[:3, :3], free_axis=T[:3, 0], extra_seeds=False)
        if q is None:
            q = self.ik(e, side, a.pad_env(a.q_cmd) + np.array([0, 0, up]), T[:3, :3], free_axis=T[:3, 2],
                        extra_seeds=False)
        if q is not None and np.abs(q - a.q_cmd).max() < 1.0:
            yield from self.joint_move(e, side, q)

    def park(self, e, side):
        a = e.arm[side]
        yield from self.transfer(e, side, e.q_park[side], z_min=a.pad_env(a.q_cmd)[2])
        e.log(side, "parked")
        while True:
            yield

    def plan_chain(self, e, side, waypoints, seed=None):
        """waypoints: list of (p_env, R). IK each seeded from the previous; None if any fails."""
        q = e.arm[side].q_cmd if seed is None else seed
        out = []
        for p, R in waypoints:
            q = self.ik(e, side, p, R, seed=q)
            if q is None:
                return None
            out.append(q)
        return out

    def plan_lifts(self, e, side, pin, d, n, js, el0, q):
        """Lift waypoints above the pinch: the wrist turns from the pinch tilt toward a horizontal approach as it
        rises (YAM top-down height limit); per height, the first feasible of a few elevations / small yaws."""
        out, qs = [], []
        for h, el_t in ((0.10, el0), (0.20, max(el0, -45.0)), (0.30, -20.0), (e.carry_h, -5.0)):
            p = np.array([pin[0], pin[1], e.table_z + h])
            got = None
            for el in (el_t, el_t + 15, el_t - 15, 0.0, 10.0):
                for dyaw in (0.0, -0.2, 0.2, -0.4, 0.4):
                    Rz = rot_z(dyaw)
                    R = K.gripper_frame(Rz @ approach_vec(d[:2], el), Rz @ (js * n))
                    qq = self.ik(e, side, p, R, seed=q, extra_seeds=False)
                    if qq is not None and np.abs(qq - q).max() < 1.2:
                        got = (p, R, qq)
                        break
                if got:
                    break
            if got is None:
                return None, None
            out.append(got[:2])
            qs.append(got[2])
            q = got[2]
        return out, qs

    # ------------------------------------------------------------------ right: plate
    def right_plate(self, e):
        side = "right"
        a = e.arm[side]
        for attempt in range(3):
            tilt = self.plate_tilt_deg(e)
            if tilt > 25:
                e.log(side, "plate_not_flat", tilt_deg=round(tilt, 1))
                return False
            c, _ = e.obj_pose(self.PLATE)
            plan, best = None, None
            for el0 in (e.el0, e.el0 - 10, e.el0 - 15, e.el0 + 10, e.el0 - 25):
                for dphi in (0.0, -0.15, 0.15, -0.3, -0.45, 0.3):
                    phi = e.phi + dphi + 0.08 * attempt * (-1) ** attempt
                    d = np.array([math.sin(phi), math.cos(phi), 0.0])   # plate plane direction when hanging
                    n = np.array([math.cos(phi), -math.sin(phi), 0.0])  # radial at the back-right pinch = jaw
                    pin = c + (e.plate_r - e.pinch_in) * n
                    pin[2] = c[2] + e.pinch_h
                    a0 = approach_vec(d[:2], el0)
                    for js in (-1, 1):
                        R0 = K.gripper_frame(a0, js * n)
                        q_pin = self.ik(e, side, pin, R0)
                        if q_pin is None:
                            continue
                        cl = self.bin_clear(e, side, q_pin)
                        if cl < 0.005 or (best is not None and cl <= best[0] and best[0] >= 0.015):
                            continue
                        # descend vertically onto the rim (stays clear of the crate behind the wrist); the pre-grasp
                        # height is limited near the YAM's workspace edge, so take the highest feasible one
                        chain = None
                        for dz_pre, dz_via in ((0.06, 0.11), (0.06, None), (0.04, 0.08), (0.04, None), (0.03, None)):
                            pre = pin + np.array([0, 0, dz_pre])
                            wps = ([(pin + np.array([0, 0, dz_via]), R0)] if dz_via else []) + [(pre, R0), (pin, R0)]
                            chain = self.plan_chain(e, side, wps)
                            if chain is not None:
                                if dz_via is None:
                                    chain = [chain[0]] + chain
                                via = pin + np.array([0, 0, dz_via or dz_pre])
                                break
                        if chain is None:
                            continue
                        lifts, ql = self.plan_lifts(e, side, pin, d, n, js, el0, chain[-1])
                        if lifts is None:
                            continue
                        lift_q = ql
                        chain = chain + ql
                        cl = min(cl, *(self.bin_clear(e, side, qq) for qq in chain[:4]))
                        cand = dict(phi=phi, d=d, n=n, pin=pin, pre=pre, via=via, R0=R0, js=js, el0=el0,
                                    chain=chain, lifts=lifts, lift_q=lift_q, clearance=cl)
                        if best is None or cl > best[0]:
                            best = (cl, cand)
                        if cl >= 0.015:
                            break
                    if best is not None and best[0] >= 0.015:
                        break
                if best is not None and best[0] >= 0.015:
                    break
            if best is not None and best[0] >= 0.005:
                plan = best[1]
            if plan is None:
                e.log(side, "plate_plan_fail", attempt=attempt)
                return False
            e.log(side, "plate_plan", attempt=attempt, phi_deg=round(math.degrees(plan["phi"]), 1),
                  el0=plan["el0"], jaw_sign=plan["js"], pin=np.round(plan["pin"], 4),
                  bin_clearance_mm=round(1000 * plan["clearance"], 1))
            yield from self.joint_move(e, side, plan["chain"][0], vmax=1.0, g_goal=1.0)
            yield from self.cart_move(e, side, plan["pre"], plan["R0"], vlin=0.12)
            yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.06)
            yield from self.settle(e, side, plan["pin"], plan["R0"])
            yield from self.grip(e, side, 0.0)
            yield from self.hold(e, side, 8)
            g = a.g_meas
            e.log(side, "plate_pinch_closed", g_meas=round(g, 3),
                  pad_err_mm=round(1000 * float(np.linalg.norm(a.pad_env() - plan["pin"])), 1))
            if g < 0.015:
                yield from self.grip(e, side, 1.0)
                yield from self.cart_move(e, side, plan["pre"], plan["R0"], vlin=0.1)
                continue
            # lift: slow tip-up, then rise while the wrist turns toward the carry approach
            p1, R1 = plan["lifts"][0]
            yield from self.cart_move(e, side, p1, R1, vlin=0.045)
            yield from self.hold(e, side, 4)
            rise = float(self.plate_points(e)[:, 2].max() - (c[2] + e.plate_h))
            e.log(side, "plate_tip_check", edge_rise=round(rise, 3), tilt_deg=round(self.plate_tilt_deg(e), 1),
                  g_meas=round(a.g_meas, 3))
            if rise < 0.03:
                yield from self.grip(e, side, 1.0)
                yield from self.hold(e, side, 10)
                yield from self.cart_move(e, side, plan["pre"] + np.array([0, 0, 0.05]), None, vlin=0.1)
                continue
            for qq in plan["lift_q"][1:]:
                yield from self.joint_move(e, side, qq)
            yield from self.hold(e, side, 8)
            pts = self.plate_points(e)
            low = float(pts[:, 2].min())
            dist = float(np.min(np.linalg.norm(pts[:24] - a.pad_env(), axis=1)))
            e.log(side, "plate_lifted", lowest_above_table=round(low - e.table_z, 3), pad_to_rim_m=round(dist, 3),
                  tilt_deg=round(self.plate_tilt_deg(e), 1), g_meas=round(a.g_meas, 3))
            e.flags["plate_lifted"] = True
            if dist > 0.06:
                e.log(side, "plate_dropped_on_lift")
                yield from self.grip(e, side, 1.0)
                return False
            break
        else:
            return False
        ok = yield from self.plate_insert(e, side)
        return ok

    def plate_insert(self, e, side):
        a = e.arm[side]
        rim = self.rim_z(e)
        pts = self.plate_points(e)
        c, _ = e.obj_pose(self.PLATE)
        centre = pts.mean(0)
        drop = float(a.pad_env()[2] - pts[:, 2].min())
        off = a.pad_env() - centre
        z_cross = max(rim + 0.03 + drop, a.pad_env(a.q_cmd)[2])
        tgt = self.bin_point(e, self.plate_xy_bin[0] + e.rng.uniform(-0.008, 0.008),
                             self.plate_xy_bin[1] + e.rng.uniform(-0.01, 0.01))
        R_now = K.fk(a.q_cmd)[:3, :3]
        over = np.array([tgt[0] + off[0], tgt[1] + off[1], z_cross])
        # keep the plate plane (rotation about the vertical only if needed), allow pitch about the jaw
        jaw = R_now[:, 0]
        cands = []
        for dz in (0.0, 0.15, -0.15, 0.3, -0.3):
            for pitch in (0.0, 0.2, -0.2, 0.4):
                cands.append((rot_z(dz) @ K.vec_to_rot(jaw * pitch) @ R_now, (dz, pitch)))
        sol = self.ik_search(e, side, over, cands)
        while sol is None and over[2] > rim + 0.015 + drop:
            over[2] -= 0.01
            sol = self.ik_search(e, side, over, cands)
        if sol is None:
            e.log(side, "plate_carry_ik_fail", over=np.round(over, 3), drop=round(drop, 3))
            return False
        e.log(side, "plate_carry", tag=sol[2], over=np.round(over, 3), drop=round(drop, 3), z_cross=round(z_cross, 3))
        up = a.pad_env(a.q_cmd).copy()
        up[2] = over[2]
        yield from self.cart_move(e, side, up, R_now, vlin=0.12)
        yield from self.transfer(e, side, sol[0], z_min=over[2] - 0.02)
        yield from self.hold(e, side, 10)
        # centre the plate over the target, lower until its lowest point is ~1 cm above the floor
        pts = self.plate_points(e)
        low = float(pts[:, 2].min())
        if self.plate_lean_off is None:
            corr = tgt - pts.mean(0)
            dz = (self.floor_z(e) + 0.010) - low
        else:
            L = pts[int(np.argmin(pts[:, 2]))]
            uh = a.pad_env() - L
            uh[2] = 0.0
            uh = unit(uh)
            corr = (tgt - self.plate_lean_off * uh) - L
            dz = (self.floor_z(e) + 0.004) - low
        corr[2] = 0.0
        p_end = a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz])
        R1 = K.fk(a.q_cmd)[:3, :3]
        e.log(side, "plate_lower", corr_mm=np.round(1000 * corr, 1), dz=round(dz, 3))
        yield from self.cart_move(e, side, p_end, R1, vlin=0.12, free_axis=R1[:, 0])
        yield from self.hold(e, side, 8)
        yield from self.grip(e, side, 1.0)
        yield from self.hold(e, side, 15)
        c, q = e.obj_pose(self.PLATE)
        e.log(side, "plate_released", plate_pos=np.round(c, 3), tilt_deg=round(self.plate_tilt_deg(e), 1),
              lowest_above_floor=round(float(self.plate_points(e)[:, 2].min() - self.floor_z(e)), 3))
        return True

    # ------------------------------------------------------------------ left: tumbler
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
            e.log(side, "tumbler_plan", attempt=attempt, rim_side=plan["side"], el=plan["el"], pin=np.round(plan["pin"], 4))
            yield from self.joint_move(e, side, plan["chain"][0], vmax=1.0, g_goal=1.0)
            if attempt == 0:  # pick the tumbler only once the plate is up, so it is held for seconds, not ~20 s
                yield from self.wait_flag(e, side, "plate_lifted", timeout_s=30)
            yield from self.cart_move(e, side, plan["pre"], plan["R0"], vlin=0.12)
            yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.06)
            yield from self.settle(e, side, plan["pin"], plan["R0"])
            yield from self.grip(e, side, 0.0)
            yield from self.hold(e, side, 8)
            z0 = float(e.obj_pose(self.TUMBLER)[0][2])
            yield from self.cart_move(e, side, plan["pin"] + np.array([0, 0, 0.05]), plan["R0"], vlin=0.04)
            yield from self.hold(e, side, 4)
            z1 = float(e.obj_pose(self.TUMBLER)[0][2])
            e.log(side, "tumbler_lift_check", g_meas=round(a.g_meas, 3), dz=round(z1 - z0, 3))
            if z1 - z0 < 0.025:
                yield from self.grip(e, side, 1.0)
                yield from self.hold(e, side, 6)
                yield from self.cart_move(e, side, plan["pre"] + np.array([0, 0, 0.04]), None, vlin=0.1)
                continue
            yield from self.cart_move(e, side, plan["lift"], plan["R0"], vlin=0.08)
            held = True
            break
        if not held:
            return False
        # wait until the right arm has put the plate in and left the crate
        yield from self.wait_flag(e, side, "plate_done", timeout_s=50)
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
        sol = self.ik_search(e, side, over, cands)
        if sol is None:
            e.log(side, "tumbler_drop_ik_fail", over=np.round(over, 3))
            return False
        e.log(side, "tumbler_carry", tag=sol[2], over=np.round(over, 3), drop=round(drop, 3))
        yield from self.cart_move(e, side, a.pad_env(a.q_cmd) + np.array([0, 0, 0.05]), None, vlin=0.08)
        yield from self.joint_move(e, side, sol[0], vmax=0.8)
        yield from self.hold(e, side, 18)
        pts = self.tumbler_points(e)
        corr = target - pts.mean(0)
        corr[2] = 0.0
        low = float(pts[:, 2].min())
        dz = min(0.0, (rim + 0.025) - low)
        if np.linalg.norm(corr) > 0.008 or dz < -0.005:
            Rn = K.fk(a.q_cmd)[:3, :3]
            yield from self.cart_move(e, side, a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz]), Rn, vlin=0.05)
            yield from self.hold(e, side, 10)
        e.log(side, "tumbler_release", corr_mm=np.round(1000 * corr, 1),
              lowest_above_rim=round(float(self.tumbler_points(e)[:, 2].min() - rim), 3))
        yield from self.grip(e, side, 1.0)
        yield from self.hold(e, side, 15)
        return True
