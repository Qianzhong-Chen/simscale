"""CaP v5 expert for scene 091502_838_b7bdf76d (gray tub v2; orange cup and green cup in the far back corners, red bowl
near-left, small mustard plate near-right).

WIP 2026-11-17 17:00: done = strict one-arm order (cap_core turn_take / turn_pass / rest), finger-in cup rim pinch
(GPU smoke frozen/v5_smoke1: 3/3 pass, 6/6 cups narrow pinch, carry swing <= 4 deg after a 14-17 deg pivot at
lift-off), rim pinch for bowl / plate, place without staging, demo ORDER (plate R, bowl L, green cup R, orange cup L);
next = the coordinator's OK, then freeze frozen/v5 and the 5-env dev gate (handovers only if the user asks for them).
Known deviation: the cups sit at the YAM reach limit (pad 0.67-0.72 m from the base), so their pinch is reachable
only from the side rim point at ~20 deg down (demos: ~50 deg down, forward).

    --policy py:<repo>/src/mvp_dish/policy_improve/scenario/cap/expert_091502_v5.py:Cap091502V5

v5 rules (user, 2026-11-17):
  * strict one arm at a time: an arm picks, places, retracts and returns to rest; only then does the other arm start.
    The idle arm's command does not change. No carrying while the other arm acts.
  * cups: finger-in rim pinch (one finger inside the cup, pinching the wall ~9 mm below the rim; the 085952 tumbler
    primitive), never a body wrap.
  * no asset-defect compensation: if a rim-pinched object swings in the pinch (open rim_pinch_twist), it is measured
    (v5_report.py) and reported, not aimed for.
Motion: v4's blended min-jerk moves and cheapest feasible orientations, every tick within 0.85 x the teleop p95 caps.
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

ASSET_DEFECTS = ["rim_pinch_twist"]


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def approach_vec(dxy, el_deg):
    d = unit([dxy[0], dxy[1], 0.0])
    return math.cos(math.radians(el_deg)) * d + math.sin(math.radians(el_deg)) * Z


class Cap091502V5(CapExpert):
    # (arm, asset, grasp, tub slot (bin-frame x, y)) in execution order: DEMO_PATTERN.md 091502 plan (plates first,
    # then bowls, cups last; right-half objects by the right arm). The demos hand the bowl and the orange cup from left
    # to right; until the user decides on handovers, the left arm places its own objects.
    # (frozen/v5_smoke1 ran the cups first: orange L, green R, plate R, bowl L.)
    ORDER = [("right", "mustard_plate_small", "rim", (-0.075, -0.115)),
             ("left", "red_bowl", "rim", (-0.075, 0.115)),
             ("right", "green_cup", "cup_rim", (0.095, -0.135)),
             ("left", "orange_cup", "cup_rim", (0.095, 0.135))]

    def __init__(self, order=None, only=None, n_plan_cands=6, close_lead_s=0.3, cup_pinch_depth=0.009,
                 cup_pinch_inset=0.0012, **kw):
        super().__init__(order=order, only=only, n_plan_cands=n_plan_cands, close_lead_s=close_lead_s,
                         cup_pinch_depth=cup_pinch_depth, cup_pinch_inset=cup_pinch_inset, **kw)
        order = [tuple(o) for o in order] if order else list(self.ORDER)
        if only:
            order = [o for o in order if o[1] in set(only)]
        self.order = [(s, a, g, tuple(sl)) for s, a, g, sl in order]
        self.n_plan_cands = int(n_plan_cands)
        self.close_lead_s = float(close_lead_s)
        self.cup_pinch_depth = float(cup_pinch_depth)
        self.cup_pinch_inset = float(cup_pinch_inset)

    def describe(self):
        d = super().describe()
        d["asset_defects"] = ASSET_DEFECTS
        d["scene"] = "091502_838_b7bdf76d"
        d["version"] = "v5"
        d["order"] = self.order
        return d

    def setup_env(self, e):
        e.q_park = {s: e.arm[s].q_cmd.copy() for s in ("left", "right")}
        e.flags.update(turn=0, active=None)
        e.geo = {}
        for o in e.scene["objects"]:
            prof = o.get("outer_profile_m")
            r = float(o["local_bounds_m"][1][0])
            h = float(o["local_bounds_m"][1][2])
            if not prof:
                prof = [[0, 0], [r * 0.8, 0], [r, h]]
            e.geo[o["asset_id"]] = {"r": r, "h": h, "prof": np.asarray(prof, float)}
        present = set(e.assets)
        e.order = [o for o in self.order if o[1] in present]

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
        b = e.bin
        hx, hy = b["local_bounds_m"][1][0], b["local_bounds_m"][1][1]
        return C.bin_clearance(q, e.arm[side].base, b["pos"], float(b["yaw"]), (hx, hy),
                               float(b["opening"]["rim_z_m"]), margin=0.0)

    def chain_cost(self, side, q0, qs):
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

    # ------------------------------------------------------------------ program (strict one arm at a time)
    def program(self, e, side):
        for k, (sd, asset, grasp, slot) in enumerate(e.order):
            if sd != side:
                continue
            yield from self.turn_take(e, side, k)
            yield from self.do_task(e, side, asset, grasp, slot)
            nxt = e.order[k + 1][0] if k + 1 < len(e.order) else None
            if nxt != side:            # the other arm goes next (or we are done): back to rest first
                yield from self.rest(e, side)
            self.turn_pass(e, side, k)
        e.log(side, "program_done")
        while True:                    # idle: the command never changes
            yield

    def do_task(self, e, side, asset, grasp, slot):
        if self.tilt_deg(e, asset) > 30:
            e.log(side, "skip_not_upright", asset=asset)
            return
        if grasp == "cup_rim":
            ok = yield from self.pick_cup_rim(e, side, asset)
        else:
            ok = yield from self.pick_rim(e, side, asset)
        if not ok:
            e.log(side, "pick_failed", asset=asset)
            if e.arm[side].g_cmd < 0.9:
                yield from self.grip(e, side, 1.0)
            return
        ok = yield from self.place(e, side, asset, slot, upright=(grasp == "cup_rim"))
        # cups: straight up out of the cup (the inner finger leaves through the opening)
        yield from self.retreat(e, side, back=0.0 if grasp == "cup_rim" else 0.07, up=0.10)
        e.log(side, "released", asset=asset, ok=bool(ok), pos=np.round(e.obj_pose(asset)[0], 3),
              tilt=round(self.tilt_deg(e, asset), 1))

    def retreat(self, e, side, back=0.07, up=0.08):
        """Back off along the approach and up; if still closed, leave half-way through the 0.9 s open."""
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

    def approach_and_close(self, e, side, plan):
        """One blended approach start -> via -> pre, then the straight final approach onto the pinch point; the 1.0 s
        close starts close_lead_s before the end of that final approach (v4 timing)."""
        a = e.arm[side]
        cp1 = self.cart_path(e, side, plan["chain"][0], plan["pre"], plan["R0"])
        segs = [plan["chain"][0], cp1] if cp1 is not None else [plan["chain"][0], plan["chain"][1]]
        yield from self.path_move(e, side, segs, g_goal=1.0)
        desc = self.cart_path(e, side, a.q_cmd, plan["pin"], plan["R0"])
        if desc is not None:
            yield from self.path_move(e, side, [desc], smooth=0, close_lead_s=self.close_lead_s)
        else:
            yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.09)
            yield from self.grip(e, side, 0.0)

    # ------------------------------------------------------------------ picks
    def pick_cup_rim(self, e, side, asset):
        """Finger-in rim pinch (085952 tumbler primitive): jaw radial at a rim point, pad centre on the wall ~9 mm
        below the rim, so one finger goes inside the cup and one outside; approach in the plane of the rim tangent and
        the vertical (tilted down). Rim points and tilts are searched; the cheapest feasible chain (capped joint time
        from the current pose) is taken."""
        a = e.arm[side]
        g = e.geo[asset]
        r_rim, h = g["r"], g["h"]
        r_base = float(g["prof"][1][0]) if len(g["prof"]) > 1 else r_rim
        depth = self.cup_pinch_depth
        r_pin = r_rim - depth * (r_rim - r_base) / max(h, 1e-3) - self.cup_pinch_inset
        for attempt in range(3):
            c, q = e.obj_pose(asset)
            Rq = quat_rot(q)
            if Rq[2, 2] < 0.85:
                e.log(side, "cup_not_upright", asset=asset, cos_tilt=round(float(Rq[2, 2]), 3))
                return False
            rim_c = c + h * Rq[:, 2]
            rel = c[:2] - a.base[:2]
            az_b = math.atan2(rel[1], rel[0])
            found = []
            jit = e.rng.uniform(-1, 1) * e.jitter_m / r_rim
            # The cups sit near the YAM's reach limit (pad ~0.67-0.72 m from the base): only the rim points to the
            # side of the reach direction (dang +-90 deg) with a shallow tilt (-20..-35 deg, approach pointing away
            # from the base) are reachable there; steeper tilts are tried first where they fit.
            for dang in (90, -90, 60, -60, 120, -120, 150, -150, 30, -30, 180, 0):
                ang = az_b + math.radians(dang) + jit + 0.3 * attempt * (-1) ** attempt
                rho = np.array([math.cos(ang), math.sin(ang), 0.0])
                t = np.cross(Z, rho)
                pin = rim_c + r_pin * rho - depth * Z
                for el in (-45.0, -35.0, -30.0, -25.0, -20.0, -60.0, -90.0):
                    for ts in ((1,) if el == -90.0 else (1, -1)):
                        ap = math.cos(math.radians(el)) * ts * t + math.sin(math.radians(el)) * Z
                        for js in (1, -1):
                            R0 = K.gripper_frame(ap, js * rho)
                            # finger-in: the last 6 cm is a vertical descent, so the inner finger drops into the cup
                            # from above the pinch point (outer finger outside the wall)
                            pre = pin + np.array([0, 0, 0.06])
                            via = pre - 0.05 * ap + np.array([0, 0, 0.03])
                            lift = pin + np.array([0, 0, 0.08])
                            ch = self.plan_chain(e, side, [(via, R0), (pre, R0), (pin, R0), (lift, R0)],
                                                 min_clear=0.015)
                            if ch is None:
                                ch = self.plan_chain(e, side, [(pre, R0), (pre, R0), (pin, R0), (lift, R0)],
                                                     min_clear=0.015)
                            if ch is not None:
                                found.append(dict(pin=pin, pre=pre, R0=R0, chain=ch, lift=lift, el=el, dang=dang,
                                                  cost=self.chain_cost(side, a.q_cmd, ch[:3])))
                                break
                        if len(found) >= self.n_plan_cands:
                            break
                    if len(found) >= self.n_plan_cands:
                        break
                if len(found) >= self.n_plan_cands:
                    break
            plan = min(found, key=lambda d: d["cost"]) if found else None
            if plan is None:
                e.log(side, "cup_plan_fail", asset=asset, attempt=attempt)
                return False
            e.log(side, "cup_plan", asset=asset, attempt=attempt, el=plan["el"], rim_dang_deg=plan["dang"],
                  pin=np.round(plan["pin"], 4), r_pin_mm=round(1000 * r_pin, 1), cost_s=round(plan["cost"], 2))
            yield from self.approach_and_close(e, side, plan)
            yield from self.hold(e, side, 3)
            z0 = float(e.obj_pose(asset)[0][2])
            yield from self.cart_move(e, side, plan["pin"] + np.array([0, 0, 0.05]), plan["R0"], vlin=0.08)
            yield from self.hold(e, side, 1)
            z1 = float(e.obj_pose(asset)[0][2])
            e.log(side, "cup_lift_check", asset=asset, g_meas=round(a.g_meas, 3), dz=round(z1 - z0, 3),
                  tilt=round(self.tilt_deg(e, asset), 1))
            if z1 - z0 < 0.025 or a.g_meas < 0.01:
                yield from self.grip(e, side, 1.0)
                yield from self.hold(e, side, 6)
                yield from self.cart_move(e, side, plan["pre"] + np.array([0, 0, 0.04]), None, vlin=0.1)
                continue
            return True
        return False

    def pick_rim(self, e, side, asset):
        """Rim pinch (bowls, plates): jaw radial, fingers tilted along the rim tangent (v4 primitive)."""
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
            plan = min(found, key=lambda d: d["cost"]) if found else None
            if plan is None:
                e.log(side, "rim_plan_fail", asset=asset, attempt=attempt)
                return False
            e.log(side, "rim_plan", asset=asset, attempt=attempt, el=plan["el"],
                  ang_deg=round(math.degrees(plan["ang"]), 1), pin=np.round(plan["pin"], 4))
            yield from self.approach_and_close(e, side, plan)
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
            return True
        return False

    # ------------------------------------------------------------------ place
    def place(self, e, side, asset, slot, upright=False):
        """Carry over the tub wall (object's lowest point >= rim + 3 cm), centre the object over its slot from its
        measured pose, lower until ~1.2 cm above the floor. upright=True (cups): only wrist rotations about the
        vertical are allowed at the drop pose, so the held cup is not tilted by the carry."""
        a = e.arm[side]
        rim = self.rim_z(e)
        jx, jy = e.rng.uniform(-0.01, 0.01), e.rng.uniform(-0.01, 0.01)
        tgt = self.bin_point(e, slot[0] + jx, slot[1] + jy)
        pts = self.obj_points(e, asset)
        drop = float(a.pad_env()[2] - pts[:, 2].min())
        off = a.pad_env() - pts.mean(0)
        R_now = K.fk(a.q_cmd)[:3, :3]
        z_cross = max(rim + 0.03 + drop, a.pad_env(a.q_cmd)[2])
        over = np.array([tgt[0] + off[0], tgt[1] + off[1], z_cross])
        jaw = R_now[:, 0]
        cands = []
        for dz in (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2):
            for pitch in ((0.0,) if upright else (0.0, 0.25, -0.25, 0.5, -0.5)):
                cands.append((rot_z(dz) @ K.vec_to_rot(jaw * pitch) @ R_now, (dz, pitch)))
        if not upright:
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
        e.log(side, "place_target", asset=asset, slot=list(slot), jitter_mm=[round(1000 * jx, 1), round(1000 * jy, 1)],
              tgt=np.round(tgt, 4))
        if sol is None:
            e.log(side, "place_ik_fail", asset=asset, over=np.round(over, 3))
            return False
        e.log(side, "place_carry", asset=asset, tag=sol[2], over=np.round(over, 3), drop=round(drop, 3))
        yield from self.carry(e, side, sol[0], self.obj_points(e, asset))
        yield from self.hold(e, side, 2)
        pts = self.obj_points(e, asset)
        corr = tgt - pts.mean(0)
        corr[2] = 0.0
        low = float(pts[:, 2].min())
        dz = (self.floor_z(e) + 0.012) - low
        R1 = K.fk(a.q_cmd)[:3, :3]
        e.log(side, "place_lower", asset=asset, corr_mm=np.round(1000 * corr, 1), dz=round(dz, 3),
              tilt=round(self.tilt_deg(e, asset), 1))
        yield from self.lower_to(e, side, a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz]), R1,
                                 self.obj_points(e, asset), vlin=0.12)
        yield from self.hold(e, side, 2)
        return True
