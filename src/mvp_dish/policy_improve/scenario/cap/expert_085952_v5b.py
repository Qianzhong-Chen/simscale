"""CaP v5b SKETCH for scene 085952_579_512f016d (jade plate + dark tumbler -> blue crate on the right): left arm picks,
mid-table handover, right arm places (the right-bin demo pattern). CPU only; not frozen, not run on the GPU until the
user confirms v5b.

WIP 2026-11-17 16:55: done = tumbler handover on the turn scheduler (left: top-down finger-in rim pinch -> meeting
pose; right: moves in during the handover, finger-in pinch on the opposite rim side, closes while the left holds;
left opens and goes home; right carries to the crate, releases, goes home); next = the plate's tilt-to-vertical
handover (left edge pinch, lift + tilt to vertical, right takes the raised top edge, carried vertical, dropped
standing), so far the plate is still v5a's right-arm pick (placeholder); mock_run.py does not model a handover
contact (it drops the object 10 cm on the giver's release and re-attaches it to the closed receiver).

    --policy py:<repo>/src/mvp_dish/policy_improve/scenario/cap/expert_085952_v5b.py:Cap085952V5b

Demo pattern (demo analysis, 2026-11-17; right-bin demos): objects on the left half are picked by the LEFT arm (147/170),
handed over mid-table (141/170) and placed by the RIGHT arm (160/170). Tumbler: finger-in rim pinch, top-down, handed
over; the receiver grips the rim/wall too. The other arm stays nearly still while one arm works alone and moves to the
meeting point during a handover. Only one object is ever in hand (both grippers closed only during the exchange).

Scheduling on cap_core's turn_take / turn_pass: a handover step k is taken by BOTH arms (both wait for turn == k); the
exchange is sequenced by per-step flags (giver_lifted -> receiver may move; giver_at_meet -> receiver descends and
closes; receiver_closed -> giver opens; giver_released -> receiver carries); the last arm to finish passes the turn.
Unchanged: caps (0.85 x teleop p95, every tick), gripper timing, no asset-defect compensation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinematics as K  # noqa: E402
from cap_core import Z, quat_rot, unit  # noqa: E402
from expert_085952 import approach_vec, rot_z  # noqa: E402
from expert_085952_v5 import Cap085952V5  # noqa: E402


class Cap085952V5b(Cap085952V5):
    # steps: ("handover", asset, giver, receiver) or ("solo", asset, arm)
    STEPS = [("handover", "dark_tumbler", "left", "right"), ("solo", "jade_plate", "right")]

    def __init__(self, meet_xy=(0.52, 0.02), meet_bottom_h=0.10, **kw):
        super().__init__(**kw)
        self.opts.update(meet_xy=list(meet_xy), meet_bottom_h=meet_bottom_h)
        self.meet_xy = np.asarray(meet_xy, float)
        self.meet_bottom_h = float(meet_bottom_h)

    def describe(self):
        d = super().describe()
        d["version"] = "v5b-sketch"
        d["schedule"] = "turns; tumbler: left pick -> mid-table handover -> right place; plate: right (placeholder)"
        return d

    # ------------------------------------------------------------------ program
    def program(self, e, side):
        for k, st in enumerate(self.STEPS):
            arms = st[2:] if st[0] == "handover" else (st[2],)
            if side not in arms:
                continue
            yield from self.turn_take(e, side, k)
            if st[0] == "handover":
                if side == st[2]:
                    yield from self.give(e, side, st[1], k)
                else:
                    yield from self.receive(e, side, st[1], k)
            elif st[1] == "jade_plate":
                ok = yield from self.right_plate(e)
                yield from self.retreat(e, side)
                e.log(side, "plate_released", ok=bool(ok))
            nxt = self.STEPS[k + 1] if k + 1 < len(self.STEPS) else None
            nxt_arms = () if nxt is None else (nxt[2:] if nxt[0] == "handover" else (nxt[2],))
            if side not in nxt_arms or (nxt is not None and nxt[0] == "handover"):
                yield from self.rest(e, side)
            done = e.flags.setdefault(f"step{k}_done", set())
            done.add(side)
            if len(done) == len(arms):
                self.turn_pass(e, side, k)
        e.log(side, "program_done")
        while True:
            yield

    # ------------------------------------------------------------------ handover geometry
    def meet_pose(self, e, asset):
        """Tumbler centre (bottom) at the meeting point, mid-table between the arms."""
        return np.array([self.meet_xy[0], self.meet_xy[1], e.table_z + self.meet_bottom_h])

    def rim_pin(self, e, c_bottom, Rt, ang):
        rho = np.array([math.cos(ang), math.sin(ang), 0.0])
        rim_c = c_bottom + e.tum_h * Rt[:, 2]
        return rim_c + (e.tum_r - 0.0015) * rho - 0.009 * Z, rho

    # ------------------------------------------------------------------ giver (left)
    def give(self, e, side, asset, k):
        a = e.arm[side]
        f = lambda n: f"ho{k}_{n}"   # noqa: E731
        c, q = e.obj_pose(asset)
        Rt = quat_rot(q)
        # top-down finger-in rim pinch on the rim side away from the receiver (+y), so the receiver gets the -y side
        plan = None
        for dang in (0.0, 0.4, -0.4, 0.8, -0.8):
            ang = 0.5 * math.pi + dang + e.rng.uniform(-1, 1) * e.jitter_m / e.tum_r
            pin, rho = self.rim_pin(e, c, Rt, ang)
            t = np.cross(Z, rho)
            for el in (-90.0, -75.0, -60.0, -45.0):
                for ts in ((1,) if el == -90.0 else (1, -1)):
                    ap = math.cos(math.radians(el)) * ts * t + math.sin(math.radians(el)) * Z
                    for js in (1, -1):
                        R0 = K.gripper_frame(ap, js * rho)
                        pre = pin + np.array([0, 0, 0.07])
                        ch = self.plan_chain(e, side, [(pre + np.array([0, 0, 0.05]), R0), (pre, R0), (pin, R0)])
                        if ch is not None:
                            plan = dict(pin=pin, pre=pre, R0=R0, chain=ch, el=el, ang=ang)
                            break
                    if plan:
                        break
                if plan:
                    break
            if plan:
                break
        if plan is None:
            e.log(side, "ho_give_plan_fail", asset=asset)
            e.flags[f("abort")] = True
            return False
        e.log(side, "ho_give_plan", asset=asset, el=plan["el"], ang_deg=round(math.degrees(plan["ang"]), 1))
        cp = self.cart_path(e, side, plan["chain"][1], plan["pin"], plan["R0"])
        yield from self.path_move(e, side, [plan["chain"][0], plan["chain"][1]], g_goal=1.0)
        if cp is not None:
            yield from self.path_move(e, side, [cp], smooth=0, close_lead_s=self.close_lead_s)
        else:
            yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.09)
            yield from self.grip(e, side, 0.0)
        yield from self.hold(e, side, 3)
        z0 = float(e.obj_pose(asset)[0][2])
        yield from self.cart_move(e, side, plan["pin"] + np.array([0, 0, 0.06]), plan["R0"], vlin=0.08)
        z1 = float(e.obj_pose(asset)[0][2])
        e.log(side, "ho_give_lift", g_meas=round(a.g_meas, 3), dz=round(z1 - z0, 3))
        if z1 - z0 < 0.025:
            e.flags[f("abort")] = True
            yield from self.grip(e, side, 1.0)
            return False
        e.flags[f("giver_lifted")] = True
        # carry to the meeting pose: pinch point = meeting rim point, wrist rotated about the vertical only (keeps the
        # tumbler upright); the cheapest feasible rotation under the caps
        Rn = K.fk(a.q_cmd)[:3, :3]
        cm = self.meet_pose(e, asset)
        off = a.pad_env(a.q_cmd) - e.obj_pose(asset)[0]
        off[2] = 0.0
        best = None
        for dz in (0.0, -0.3, 0.3, -0.6, 0.6, -0.9, 0.9):
            R = rot_z(dz) @ Rn
            pin_m = cm + rot_z(dz) @ off + np.array([0, 0, e.tum_h - 0.009])
            sol = self.fastest_ik(e, side, pin_m, [(R, dz)])
            if sol is not None and (best is None or self.cap_cost(side, a.q_cmd, sol[0]) < best[0]):
                best = (self.cap_cost(side, a.q_cmd, sol[0]), sol, pin_m, dz)
        if best is None:
            e.log(side, "ho_meet_ik_fail")
            e.flags[f("abort")] = True
            return False
        e.flags[f("meet_dz")] = best[3]
        e.flags[f("meet_giver_rho_ang")] = plan["ang"] + best[3]
        yield from self.carry(e, side, best[1][0], self.tumbler_points(e))
        yield from self.hold(e, side, 4)
        e.flags[f("giver_at_meet")] = True
        e.log(side, "ho_at_meet", pin=np.round(best[2], 3))
        # hold still until the receiver has closed, then open and leave upward half-way through the open
        n = 0
        while not e.flags.get(f("receiver_closed")) and not e.flags.get(f("abort")) and n < 30 * 20:
            n += 1
            yield
        up = self.ik(e, side, a.pad_env(a.q_cmd) + np.array([0, 0, 0.08]), K.fk(a.q_cmd)[:3, :3], extra_seeds=False)
        if up is not None:
            yield from self.grip_then_move(e, side, 1.0, up, overlap=0.5)
        else:
            yield from self.grip(e, side, 1.0)
        e.flags[f("giver_released")] = True
        e.log(side, "ho_giver_released", waited_s=round(n / 30, 2))
        return True

    # ------------------------------------------------------------------ receiver (right)
    def receive(self, e, side, asset, k):
        a = e.arm[side]
        f = lambda n: f"ho{k}_{n}"   # noqa: E731
        # still until the giver has the object in the air (demo: the receiver moves during the handover)
        while not e.flags.get(f("giver_lifted")) and not e.flags.get(f("abort")):
            yield
        if e.flags.get(f("abort")):
            return False
        cm = self.meet_pose(e, asset)
        ang_g = e.flags.get(f("meet_giver_rho_ang"))
        n = 0
        while ang_g is None and n < 30 * 10:      # the giver publishes its meeting rim angle when it starts carrying
            n += 1
            yield
            ang_g = e.flags.get(f("meet_giver_rho_ang"))
        if ang_g is None:
            return False
        plan = None
        for dang in (math.pi, math.pi - 0.5, math.pi + 0.5, math.pi - 1.0, math.pi + 1.0):
            pin, rho = self.rim_pin(e, cm, np.eye(3), ang_g + dang)
            t = np.cross(Z, rho)
            for el in (-60.0, -45.0, -75.0, -90.0, -30.0):
                for ts in ((1,) if el == -90.0 else (1, -1)):
                    ap = math.cos(math.radians(el)) * ts * t + math.sin(math.radians(el)) * Z
                    for js in (1, -1):
                        R0 = K.gripper_frame(ap, js * rho)
                        pre = pin + np.array([0, 0, 0.06])
                        ch = self.plan_chain(e, side, [(pre, R0), (pin, R0)])
                        if ch is not None:
                            plan = dict(pin=pin, pre=pre, R0=R0, chain=ch, el=el)
                            break
                    if plan:
                        break
                if plan:
                    break
            if plan:
                break
        if plan is None:
            e.log(side, "ho_receive_plan_fail")
            e.flags[f("abort")] = True
            return False
        e.log(side, "ho_receive_plan", el=plan["el"], pin=np.round(plan["pin"], 3))
        yield from self.path_move(e, side, [plan["chain"][0]], g_goal=1.0)
        while not e.flags.get(f("giver_at_meet")) and not e.flags.get(f("abort")):
            yield
        # re-aim at the tumbler's actual rim (it may swing in the giver's pinch: measured, not compensated for)
        c, q = e.obj_pose(asset)
        pin, _ = self.rim_pin(e, c, quat_rot(q), ang_g + math.pi)
        e.log(side, "ho_receive_aim_err_mm", err=round(1000 * float(np.linalg.norm(pin - plan["pin"])), 1))
        if self.ik(e, side, pin, plan["R0"], extra_seeds=False) is not None:
            plan["pin"] = pin
        cp = self.cart_path(e, side, a.q_cmd, plan["pin"], plan["R0"])
        if cp is not None:
            yield from self.path_move(e, side, [cp], smooth=0, close_lead_s=self.close_lead_s)
        else:
            yield from self.cart_move(e, side, plan["pin"], plan["R0"], vlin=0.08)
            yield from self.grip(e, side, 0.0)
        yield from self.hold(e, side, 3)
        e.flags[f("receiver_closed")] = True
        e.log(side, "ho_receiver_closed", g_meas=round(a.g_meas, 3))
        while not e.flags.get(f("giver_released")):
            yield
        yield from self.hold(e, side, 4)
        # carry to the crate's +y end and release above the opening (v5a tumbler placement, right arm)
        rim = self.rim_z(e)
        op = self.bin_frame(e)[2]
        target = self.bin_point(e, -0.025 + e.rng.uniform(-0.01, 0.01),
                                float(op["inner_half_m"]["+y"][0]) - self.tumbler_y_in)
        pts = self.tumbler_points(e)
        drop = float(a.pad_env()[2] - pts[:, 2].min())
        off = a.pad_env() - pts.mean(0)
        over = np.array([target[0] + off[0], target[1] + off[1], rim + 0.035 + drop])
        Rn = K.fk(a.q_cmd)[:3, :3]
        cands = [(rot_z(dz) @ Rn, dz) for dz in (0.0, -0.3, 0.3, -0.6, 0.6, -0.9, 0.9)]
        sol = self.fastest_ik(e, side, over, cands)
        if sol is None:
            e.log(side, "ho_place_ik_fail", over=np.round(over, 3))
            return False
        e.log(side, "tumbler_carry", tag=sol[2], over=np.round(over, 3), tgt=np.round(target, 4))
        yield from self.carry(e, side, sol[0], self.tumbler_points(e))
        yield from self.hold(e, side, 5)
        pts = self.tumbler_points(e)
        corr = target - pts.mean(0)
        corr[2] = 0.0
        dz = min(0.0, (rim + 0.025) - float(pts[:, 2].min()))
        if np.linalg.norm(corr) > 0.008 or dz < -0.005:
            yield from self.cart_move(e, side, a.pad_env(a.q_cmd) + corr + np.array([0, 0, dz]),
                                      K.fk(a.q_cmd)[:3, :3], vlin=0.08)
            yield from self.hold(e, side, 4)
        yield from self.retreat(e, side)
        e.log(side, "tumbler_released", pos=np.round(e.obj_pose(asset)[0], 3))
        return True
