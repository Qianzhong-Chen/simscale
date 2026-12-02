"""Code-as-policy core for the matched-eval runner (pim-scenario): per-env, per-arm generator programs that emit smooth
30 Hz absolute joint + gripper targets, the way a teleoperator's leader arm would.

A scene expert subclasses `CapExpert` and implements `program(env, side)`, a generator that drives one arm of one
env. Each `yield` advances one 30 Hz tick; the program sets the arm's command (`arm.q_cmd`, `arm.g_cmd`) through the
motion primitives below. Both arm programs are stepped every tick and coordinate through `env.flags`; from v5 the
experts serialise them strictly (one arm at a time, `turn_take` / `turn_pass` / `rest`).

Motion model (teleop-like, see scenario/teleop_profile.json):
  * joint-space minimum-jerk segments, peak joint speed `vmax` (default 0.6-0.9 rad/s, scaled per episode);
  * straight Cartesian moves for approach / lift / insert, min-jerk timed, IK every tick (seeded from the last tick);
  * gripper close ~1.0 s, open ~0.9 s (min-jerk on the normalised command);
  * per-episode variation: grasp-point jitter (+-1 cm), speed scale (+-20 %), from a per-scene seeded RNG.
Only the commanded targets are produced; objects are never touched by the expert (privileged state is read-only).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(next(p for p in HERE.parents if p.name == "policy_improve") / "common/recorder"))
import kinematics as K  # noqa: E402
from expert_api import Expert  # noqa: E402

SIDES = ("left", "right")
# The lead's guard (2026-11-17): every commanded joint's speed and acceleration stays within the real teleop
# moving-sample p95 (scenario/teleop_kin_limits.json, key "caps"). The shaper retimes each segment to CAP_MARGIN of it.
CAPS_JSON = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/teleop_kin_limits.json")
CAP_MARGIN = 0.85
_DEFAULT_CAPS = {"left": ([0.973, 0.919, 0.96, 0.809, 0.778, 0.712], [17.782, 16.169, 14.87, 14.912, 15.048, 12.315]),
                 "right": ([0.967, 1.006, 1.029, 0.823, 0.786, 0.732], [17.781, 17.604, 17.618, 15.061, 15.089, 13.545])}


def load_caps():
    try:
        c = json.loads(CAPS_JSON.read_text())["caps"]
        return {s: (np.array([c[s][f"joint{j+1}"]["speed_rad_s"] for j in range(6)]),
                    np.array([c[s][f"joint{j+1}"]["acc_rad_s2"] for j in range(6)])) for s in SIDES}
    except Exception:
        return {s: (np.array(v), np.array(a)) for s, (v, a) in _DEFAULT_CAPS.items()}
OFF = {"left": 0, "right": 7}
Z = np.array([0.0, 0.0, 1.0])


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def slerp_R(R0, R1, s):
    return K.vec_to_rot(K.rot_to_vec(R1 @ R0.T) * s) @ R0


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def quat_rot(q_wxyz):
    return K.quat_to_mat(q_wxyz)


class Arm:
    def __init__(self, side, base, limits, q0, g0):
        self.side = side
        self.base = np.asarray(base, dtype=np.float64)
        self.limits = np.asarray(limits, dtype=np.float64)
        self.q_cmd = np.asarray(q0, dtype=np.float64).copy()
        self.g_cmd = float(g0)
        self.q_meas = self.q_cmd.copy()
        self.g_meas = float(g0)
        self.busy = False
        self.holding = False   # v4: the per-episode speed jitter only slows free-space moves, not carries
        self.hold_start = None  # tick when the current hold began (zone priority: first holder goes first)

    def pad_env(self, q=None, local=K.PAD):
        q = self.q_meas if q is None else q
        return K.point(q, local) + self.base

    def pose_env(self, q=None):
        T = K.fk(self.q_meas if q is None else q)
        T = T.copy()
        T[:3, 3] += self.base
        return T


class Env:
    """Per-env context: scene, RNG, arms, flags, latest privileged state, debug log."""

    def __init__(self, expert, i, scene, info):
        self.expert, self.i, self.scene = expert, i, scene
        pim = (scene.get("source") or {}).get("pim_scenario") or {}
        self.seed = int(pim.get("seed", scene.get("seed", 0)) or 0) + 7919 * int(expert.seed_offset) + 104729 * i * int(
            bool(expert.per_env_seed))
        self.rng = np.random.default_rng(self.seed)
        self.speed = float(np.clip(1.0 + expert.speed_jitter * self.rng.uniform(-1, 1), 0.6, 1.5)) * expert.speed
        self.jitter_m = expert.jitter_m
        self.table_z = float(scene["table_z_m"])
        self.flags = {}
        self.tick = 0
        names = list(info["joint_names"])
        self.jidx = [names.index(f"joint{k+1}") for k in range(6)]
        self.fidx = names.index("left_finger")
        lim = np.asarray(info["joint_limits"])[i]  # (2, J, 2)
        init = np.asarray(info["initial_state"])[i]
        bases = np.asarray(info["arm_base_pos"])[i]
        self.arm = {s: Arm(s, bases[k], lim[k][self.jidx], init[OFF[s]:OFF[s] + 6], init[OFF[s] + 6])
                    for k, s in enumerate(SIDES)}
        self.ids = [o["instance_id"] for o in scene["objects"]]
        self.assets = [o["asset_id"] for o in scene["objects"]]
        self.priv = None
        self.done = {s: False for s in SIDES}
        self.events = []

    # ---------------------------------------------------------------- privileged state
    def obj_index(self, asset):
        return self.assets.index(asset)

    def obj_pose(self, asset):
        o = self.priv["objects"][self.i]
        j = self.obj_index(asset)
        return np.asarray(o["pos"][j], np.float64), np.asarray(o["quat"][j], np.float64)

    def obj_speed(self, asset):
        o = self.priv["objects"][self.i]
        return float(np.linalg.norm(o["lin_vel"][self.obj_index(asset)]))

    @property
    def bin(self):
        return self.priv["bins"][self.i]

    def log(self, side, what, **kw):
        rec = {"tick": self.tick, "t": round(self.tick / 30, 2), "env": self.i, "arm": side, "event": what, **kw}
        self.events.append(rec)
        self.expert.write_log(rec)


class CapExpert(Expert):
    """Base expert: subclass and implement program(env, side) (a generator)."""

    def __init__(self, speed=1.0, speed_jitter=0.2, jitter_m=0.01, seed_offset=0, per_env_seed=True, vmax=0.8,
                 debug_dir=None, variants=None, **kwargs):
        super().__init__(speed=speed, speed_jitter=speed_jitter, jitter_m=jitter_m, seed_offset=seed_offset,
                         per_env_seed=per_env_seed, vmax=vmax, debug_dir=debug_dir, variants=variants, **kwargs)
        self.speed, self.speed_jitter, self.jitter_m = float(speed), float(speed_jitter), float(jitter_m)
        self.seed_offset, self.per_env_seed, self.vmax = seed_offset, per_env_seed, float(vmax)
        self.variants = variants
        self.debug_dir = Path(debug_dir) if debug_dir else None
        self._log_path = None
        self.opts = kwargs
        self.caps = load_caps()

    # ---------------------------------------------------------------- runner interface
    def reset(self, scenes, info):
        super().reset(scenes, info)
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.debug_dir / f"cap_log_{time.strftime('%Y%m%d_%H%M%S')}_{id(self) % 10000}.jsonl"
        self.envs = [Env(self, i, s, info) for i, s in enumerate(scenes)]
        self.fk_err = np.zeros((len(scenes), 2))
        self.cmd_hist = [None, None]                       # last two outputs, for the cap monitor
        self.cap_ratio = np.zeros((len(scenes), 2, 2))     # [env, arm, (speed, acc)] max ratio to the cap
        self.gens = {}
        for e in self.envs:
            e.variant = (self.variants[e.i % len(self.variants)] if self.variants else None)
            self.setup_env(e)
            for s in SIDES:
                self.gens[(e.i, s)] = self.program(e, s)
        self.write_log({"event": "reset", "num_envs": len(scenes), "describe": self.describe(),
                        "envs": [{"env": e.i, "seed": e.seed, "speed": e.speed, "variant": e.variant,
                                  "scene": (e.scene.get("source") or {}).get("pim_scenario", {}).get("seed")}
                                 for e in self.envs]})

    def setup_env(self, env):
        pass

    def act(self, tick, state, priv):
        n = len(self.envs)
        out = np.zeros((n, 14), np.float32)
        q_all = np.asarray(priv["joint_pos"])  # (n, 2, J)
        l6 = np.asarray(priv["link6_pose"])
        for e in self.envs:
            e.tick, e.priv = tick, priv
            for k, s in enumerate(SIDES):
                a = e.arm[s]
                a.q_meas = q_all[e.i, k][e.jidx].astype(np.float64)
                a.g_meas = float(np.clip(q_all[e.i, k][e.fidx] / -0.0475, 0, 1))
                # FK check against the simulator's link_6
                p_fk = K.fk(a.q_meas)[:3, 3] + a.base
                err = float(np.linalg.norm(p_fk - l6[e.i, k, :3]))
                self.fk_err[e.i, k] = max(self.fk_err[e.i, k], err)
            if tick == 0:
                for k, s in enumerate(SIDES):
                    R_fk = K.fk(e.arm[s].q_meas)[:3, :3]
                    R_sim = K.quat_to_mat(l6[e.i, k, 3:])
                    e.log(s, "fk_check", pos_err_mm=round(1000 * self.fk_err[e.i, k], 3),
                          rot_err_deg=round(float(np.degrees(np.linalg.norm(K.rot_to_vec(R_fk @ R_sim.T)))), 4))
            running = bool(priv["running"][e.i])
            for s in SIDES:
                if running and not e.done[s]:
                    try:
                        next(self.gens[(e.i, s)])
                    except StopIteration:
                        e.done[s] = True
                        e.log(s, "program_end")
                    except Exception as exc:  # never crash the batch: log and hold
                        e.done[s] = True
                        import traceback
                        e.log(s, "program_error", error=f"{type(exc).__name__}: {exc}",
                              tb=traceback.format_exc()[-1500:])
                a = e.arm[s]
                out[e.i, OFF[s]:OFF[s] + 6] = a.q_cmd
                out[e.i, OFF[s] + 6] = a.g_cmd
            if tick % 150 == 0 and tick > 0:
                e.log("both", "fk_err_max_mm", left=round(1000 * self.fk_err[e.i, 0], 3),
                      right=round(1000 * self.fk_err[e.i, 1], 3),
                      cap_ratio_speed_acc=np.round(self.cap_ratio[e.i], 3).tolist())
        # cap monitor on the commanded joints (what the recorder stores as the action)
        h1, h2 = self.cmd_hist
        if h1 is not None:
            for k, sd in enumerate(SIDES):
                o = OFF[sd]
                vcap, acap = self.caps[sd]
                v = np.abs(out[:, o:o + 6] - h1[:, o:o + 6]) * 30
                self.cap_ratio[:, k, 0] = np.maximum(self.cap_ratio[:, k, 0], (v / vcap).max(1))
                if h2 is not None:
                    acc = np.abs(out[:, o:o + 6] - 2 * h1[:, o:o + 6] + h2[:, o:o + 6]) * 900
                    self.cap_ratio[:, k, 1] = np.maximum(self.cap_ratio[:, k, 1], (acc / acap).max(1))
        self.cmd_hist = [out.copy(), h1]
        return out

    def write_log(self, rec):
        if self._log_path is None:
            return
        with open(self._log_path, "a") as fh:
            fh.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")

    def program(self, env, side):
        raise NotImplementedError

    # ---------------------------------------------------------------- IK helpers
    def ik(self, env, side, p_env, R, seed=None, free_axis=None, extra_seeds=True):
        """IK for the pad centre at p_env with link_6 rotation R: local DLS from the seed, then (extra_seeds) the
        vectorised many-seed solve, keeping the solution closest to the seed. Returns q or None."""
        a = env.arm[side]
        p = np.asarray(p_env, np.float64) - a.base
        seed = a.q_cmd if seed is None else np.asarray(seed, np.float64)
        q, ep, er = K.ik(p, R, seed, limits=a.limits, free_axis=free_axis, iters=120)
        if ep < 2e-3 and er < 2.5e-2:
            return q
        if not extra_seeds:
            return None
        return K.ik_global(p, R, seed=seed, limits=a.limits, free_axis=free_axis)

    _bank = {}

    def seed_bank(self, side):
        if side not in self._bank:
            rng = np.random.default_rng(12345 if side == "left" else 54321)
            lo, hi = K.LIMITS[:, 0], K.LIMITS[:, 1]
            sgn = 1.0 if side == "left" else -1.0
            fixed = [np.array([0.0, 1.0, 1.0, -0.5, 0.0, 0.0]), np.array([sgn * 0.6, 1.2, 1.0, -0.6, 0.0, 0.0]),
                     np.array([-sgn * 0.6, 1.2, 1.0, -0.6, 0.0, 0.0]), np.array([0.0, 1.6, 1.4, -0.2, 0.0, 0.0]),
                     np.array([0.0, 0.8, 0.6, 0.6, 0.0, 0.0])]
            self._bank[side] = fixed + [rng.uniform(lo * 0.8, hi * 0.8) for _ in range(6)]
        return self._bank[side]

    def ik_search(self, env, side, p_env, candidates, seed=None, max_dq=None, free_axis=None):
        """candidates: iterable of (R, tag) in preference order. Returns (q, R, tag) of the first feasible one whose
        joint distance from the seed is <= max_dq (if given), preferring the smallest joint motion among the first
        feasible preference tier (ties within 0.3 rad)."""
        a = env.arm[side]
        seed = a.q_cmd if seed is None else seed
        found = []
        for R, tag in candidates:
            fa = free_axis(R) if callable(free_axis) else free_axis
            q = self.ik(env, side, p_env, R, seed=seed, free_axis=fa)
            if q is None:
                continue
            dq = float(np.abs(q - seed).max())
            if max_dq is not None and dq > max_dq:
                continue
            found.append((dq, q, R, tag))
            if len(found) >= 2:
                break
        if not found:
            return None
        found.sort(key=lambda x: x[0])
        return found[0][1], found[0][2], found[0][3]

    # ---------------------------------------------------------------- motion primitives (generators)
    def hold(self, env, side, ticks):
        for _ in range(int(ticks)):
            yield

    def _cap_time(self, side, dqds, d2qds2):
        """Shortest min-jerk duration T with peak |q'| s' <= v_cap and |q''| s'^2 + |q'| |s''| <= a_cap per joint
        (min-jerk: max s' = 1.875/T, max s'' = 5.7735/T^2), both at CAP_MARGIN of the teleop p95 caps."""
        vcap, acap = self.caps[side]
        vcap, acap = vcap * CAP_MARGIN, acap * CAP_MARGIN
        d1 = np.abs(dqds).max(0)
        t_v = float((1.875 * d1 / vcap).max())
        t_a = float(np.sqrt(5.7735 * d1 / acap).max())   # path-curvature term is left to _play's exact check
        return max(t_v, t_a)

    def _traj(self, side, q_prev, S, Q, T):
        """Min-jerk time scaling of the joint path Q (at path parameters S) starting at rest at q_prev, lengthened
        until the discrete commanded speed/acc stay under the caps. Returns (traj (n,6), ss (n,))."""
        vcap, acap = self.caps[side]
        for _ in range(25):
            n = max(1, int(math.ceil(T * 30)))
            ss = np.array([minjerk(k / n) for k in range(1, n + 1)])
            traj = np.stack([np.interp(ss, S, Q[:, j]) for j in range(6)], 1)
            full = np.concatenate([q_prev[None], q_prev[None], traj, traj[-1:], traj[-1:]])
            v = np.abs(np.diff(full, axis=0)) * 30
            acc = np.abs(np.diff(full, n=2, axis=0)) * 900
            if (v <= vcap * CAP_MARGIN).all() and (acc <= acap * CAP_MARGIN).all():
                break
            T *= 1.08
        return traj, ss

    def cart_path(self, env, side, q_start, p_goal, R_goal, free_axis=None, step=0.004):
        """Joint samples of a straight pad-centre line from FK(q_start) to (p_goal, R_goal) (sequential IK), or None."""
        a = env.arm[side]
        T0 = K.fk(q_start)
        p0 = T0[:3, :3] @ K.PAD + T0[:3, 3] + a.base
        R0 = T0[:3, :3]
        dist = float(np.linalg.norm(np.asarray(p_goal) - p0))
        ang = float(np.linalg.norm(K.rot_to_vec(np.asarray(R_goal) @ R0.T)))
        m = int(max(4, math.ceil(dist / step), math.ceil(ang / 0.02))) + 1
        Q = [np.asarray(q_start, float)]
        for sk in np.linspace(0, 1, m)[1:]:
            q, ep, er = K.ik(p0 + sk * (np.asarray(p_goal) - p0) - a.base, slerp_R(R0, R_goal, sk), Q[-1],
                             limits=a.limits, free_axis=free_axis, iters=60)
            if ep > 5e-3 or er > 5e-2 or np.abs(q - Q[-1]).max() > 0.25:
                return None
            Q.append(q)
        return np.asarray(Q)

    def plan_path(self, env, side, segments, t_min=0.0, smooth=6, q_start=None):
        """Blended joint path through `segments` (joint-sample arrays or target configurations) from q_start (default:
        the current command), lightly smoothed (end points kept), time-scaled once under the caps.
        Returns (traj (n,6), ss) or None. Its duration is len(traj)/30 s (used for ETAs)."""
        a = env.arm[side]
        pts = [np.asarray(a.q_cmd if q_start is None else q_start, float).copy()]
        for seg in segments:
            if seg is None:
                return None
            seg = np.asarray(seg, float)
            if seg.ndim == 1:   # joint-linear segment to a configuration
                n = max(2, int(math.ceil(np.abs(seg - pts[-1]).max() / 0.02)))
                seg = pts[-1] + np.linspace(0, 1, n + 1)[1:, None] * (seg - pts[-1])
            else:
                seg = seg[1:] if np.allclose(seg[0], pts[-1], atol=1e-6) else seg
            pts.extend(list(seg))
        Q = np.asarray(pts)
        if len(Q) < 2:
            return None
        for _ in range(smooth):
            Q[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
        vcap, _ = self.caps[side]
        dS = np.abs(np.diff(Q, axis=0) / vcap).max(1)
        S = np.concatenate([[0.0], np.cumsum(dS)])
        if S[-1] < 1e-9:
            return None
        S = S / S[-1]
        keep = np.concatenate([[True], np.diff(S) > 1e-9])
        S, Q = S[keep], Q[keep]
        d1 = np.gradient(Q, S, axis=0)
        T = max(t_min / env.speed, self._cap_time(side, d1, None))
        return self._traj(side, Q[0], S, Q, T)

    def play_traj(self, env, side, plan, g_goal=None, close_lead_s=None):
        """Emit a planned (traj, ss) motion (from plan_path). close_lead_s (v4): start the normal 1.0 s gripper close
        that long before the motion ends (it finishes after arrival); the arm does not stand still while closing."""
        a = env.arm[side]
        traj, ss = plan
        g0 = a.g_cmd
        n = len(traj)
        if close_lead_s is None:
            for k in range(n):
                a.q_cmd = traj[k].copy()
                if g_goal is not None:
                    a.g_cmd = g0 + ss[k] * (g_goal - g0)
                yield
            return
        ng = max(1, int(math.ceil(1.0 * 30 / max(env.speed, 0.5))))
        start = max(0, n - int(round(close_lead_s * 30)))
        if not a.holding:
            a.hold_start = env.tick + start
        a.holding = True
        for k in range(max(n, start + ng)):
            if k < n:
                a.q_cmd = traj[k].copy()
            if k >= start:
                a.g_cmd = g0 + minjerk((k - start + 1) / ng) * (0.0 - g0)
            yield

    def path_move(self, env, side, segments, t_min=0.0, g_goal=None, smooth=6, close_lead_s=None):
        """v4: one blended min-jerk motion through several segments (no stop between them); see plan_path."""
        plan = self.plan_path(env, side, segments, t_min=t_min, smooth=smooth)
        if plan is None:
            return
        yield from self.play_traj(env, side, plan, g_goal=g_goal, close_lead_s=close_lead_s)

    def grip_then_move(self, env, side, g_goal, q_goal, overlap=0.5, T_grip=None):
        """Gripper ramp (same timing as grip()) with a joint move that starts `overlap` of the way through it (v4:
        e.g. leave while the fingers finish opening). The joint move obeys the caps as joint_move does."""
        a = env.arm[side]
        g0 = a.g_cmd
        a.holding = g_goal < 0.5
        if T_grip is None:
            T_grip = 1.0 if g_goal < g0 else 0.9
        ng = max(1, int(math.ceil(T_grip * 30 / max(env.speed, 0.5))))
        q0 = a.q_cmd.copy()
        q_goal = np.clip(np.asarray(q_goal, np.float64), a.limits[:, 0], a.limits[:, 1])
        dq = q_goal - q0
        T = max(0.5 / env.speed, 1.875 * float(np.abs(dq).max()) / (self.vmax * env.speed),
                self._cap_time(side, dq[None], None))
        traj, _ = self._traj(side, q0, np.array([0.0, 1.0]), np.stack([q0, q_goal]), T)
        start = int(round(overlap * ng))
        for k in range(max(ng, start + len(traj))):
            if k < ng:
                a.g_cmd = g0 + minjerk((k + 1) / ng) * (g_goal - g0)
            if k >= start:
                a.q_cmd = traj[k - start].copy()
            yield

    def _play(self, env, side, S, Q, T, g_goal=None, abort=None):
        """Emit the joint path Q (samples at path parameters S in [0,1], Q[0] = current command) over a min-jerk
        time scaling of duration T; lengthen T until the discrete commanded speed/acc stay under the caps."""
        a = env.arm[side]
        traj, ss = self._traj(side, a.q_cmd.copy(), S, Q, T)
        n = len(traj)
        g0 = a.g_cmd
        for k in range(n):
            a.q_cmd = traj[k].copy()
            if g_goal is not None:
                a.g_cmd = g0 + ss[k] * (g_goal - g0)
            yield
            if abort is not None and abort():
                return False
        return True

    def joint_move(self, env, side, q_goal, vmax=None, tmin=0.5, g_goal=None, duration=None):
        """Min-jerk joint move; `duration` (s) stretches it (slower, never faster than the caps allow)."""
        a = env.arm[side]
        q0 = a.q_cmd.copy()
        q_goal = np.clip(np.asarray(q_goal, np.float64), a.limits[:, 0], a.limits[:, 1])
        dq = q_goal - q0
        sp = self.sp(env, side)
        v = (vmax or self.vmax) * sp
        T = max(tmin / sp, 1.875 * float(np.abs(dq).max()) / v, self._cap_time(side, dq[None], None),
                duration or 0.0)
        yield from self._play(env, side, np.array([0.0, 1.0]), np.stack([q0, q_goal]), T, g_goal=g_goal)

    def cart_move(self, env, side, p_goal, R_goal=None, vlin=0.12, tmin=0.4, free_axis=None, g_goal=None,
                  abort=None):
        """Straight-line pad-centre move (env frame) with rotation slerp. The joint path is solved first (dense
        sequential IK), then time-scaled (min-jerk) so the commanded joints respect the teleop speed/acc caps.
        Returns (via StopIteration value) True if every path sample solved."""
        a = env.arm[side]
        T0 = K.fk(a.q_cmd)
        p0 = T0[:3, :3] @ K.PAD + T0[:3, 3] + a.base
        R0 = T0[:3, :3]
        R_goal = R0 if R_goal is None else R_goal
        p_goal = np.asarray(p_goal, np.float64)
        dist = float(np.linalg.norm(p_goal - p0))
        ang = float(np.linalg.norm(K.rot_to_vec(R_goal @ R0.T)))
        m = int(max(8, math.ceil(dist / 0.004), math.ceil(ang / 0.02))) + 1
        S = np.linspace(0.0, 1.0, m)
        Q = [a.q_cmd.copy()]
        ok = True
        for sk in S[1:]:
            q, ep, er = K.ik(p0 + sk * (p_goal - p0) - a.base, slerp_R(R0, R_goal, sk), Q[-1], limits=a.limits,
                             free_axis=free_axis, iters=60)
            if ep > 5e-3 or er > 5e-2:
                ok = False
            if np.abs(q - Q[-1]).max() > 0.25:   # IK branch jump: stop the path here
                ok = False
                S = S[:len(Q)]
                break
            Q.append(q)
        Q = np.asarray(Q)
        if len(Q) < 2:
            return False
        S = S / S[-1]
        if len(Q) >= 7:  # light smoothing of the IK path (endpoints kept): removes per-sample IK noise / kinks
            Qs = Q.copy()
            for _ in range(3):
                Qs[1:-1] = 0.25 * Qs[:-2] + 0.5 * Qs[1:-1] + 0.25 * Qs[2:]
            Q = Qs
        d1 = np.gradient(Q, S, axis=0)
        d2 = np.gradient(d1, S, axis=0)
        sp = self.sp(env, side)
        T = max(tmin / sp, 1.875 * dist / (vlin * sp), 1.875 * ang / (0.8 * sp), self._cap_time(side, d1, d2))
        done = yield from self._play(env, side, S, Q, T, g_goal=g_goal, abort=abort)
        return ok and done

    def transfer(self, env, side, q_goal, z_min=None, vmax=None, duration=None):
        """Joint-space min-jerk transfer (smooth, cap-respecting). If the pad would dip below z_min on the way,
        go through an intermediate configuration lifted to z_min first."""
        a = env.arm[side]
        q0 = a.q_cmd.copy()
        if z_min is not None:
            ss = np.linspace(0, 1, 21)
            z = np.array([a.pad_env(q0 + s_ * (q_goal - q0))[2] for s_ in ss])
            if z.min() < z_min - 0.005:
                k = int(np.argmin(z))
                qm = q0 + ss[k] * (q_goal - q0)
                Tm = K.fk(qm)
                pm = a.pad_env(qm)
                pm[2] = z_min + 0.01
                qv = self.ik(env, side, pm, Tm[:3, :3], seed=qm, extra_seeds=False)
                if qv is not None:
                    yield from self.joint_move(env, side, qv, vmax=vmax, duration=None if duration is None else duration / 2)
                    duration = None if duration is None else duration / 2
        yield from self.joint_move(env, side, q_goal, vmax=vmax, duration=duration)

    def sp(self, env, side):
        """Effective speed scale: the per-episode jitter, but never slower than nominal while holding an object."""
        return max(env.speed, 1.0) if env.arm[side].holding else env.speed

    def grip(self, env, side, g_goal, T=None):
        a = env.arm[side]
        if g_goal < 0.5 and not a.holding:
            a.hold_start = env.tick
        a.holding = g_goal < 0.5
        g0 = a.g_cmd
        if T is None:
            T = 1.0 if g_goal < g0 else 0.9
        n = max(1, int(math.ceil(T * 30 / max(env.speed, 0.5))))
        for k in range(1, n + 1):
            a.g_cmd = g0 + minjerk(k / n) * (g_goal - g0)
            yield

    def settle(self, env, side, p_target, R_target, ticks=6, tol=0.003, max_iter=2):
        """Wait for tracking, then correct a steady-state pad error by re-targeting (integral-like)."""
        a = env.arm[side]
        yield from self.hold(env, side, ticks)
        for _ in range(max_iter):
            err = np.asarray(p_target) - a.pad_env()
            if np.linalg.norm(err) < tol:
                return
            p_cmd = a.pad_env(a.q_cmd) + err
            q = self.ik(env, side, p_cmd, R_target, seed=a.q_cmd, extra_seeds=False)
            if q is None:
                return
            yield from self.joint_move(env, side, q, vmax=0.3, tmin=0.25)
            yield from self.hold(env, side, ticks)

    # ---------------------------------------------------------------- v4 scheduling helpers
    def cap_cost(self, side, q0, q1):
        """Shortest capped min-jerk duration (s) of a joint move q0 -> q1."""
        return self._cap_time(side, (np.asarray(q1) - np.asarray(q0))[None], None)

    def fastest_ik(self, env, side, p_env, candidates, seed=None, order_weight=0.05, max_eval=None):
        """Evaluate every candidate rotation (R, tag) and return (q, R, tag) with the shortest capped move time from
        `seed` (plus a small penalty on later candidates), or None."""
        a = env.arm[side]
        seed = a.q_cmd if seed is None else seed
        best = None
        for k, (R, tag) in enumerate(candidates[:max_eval] if max_eval else candidates):
            q = self.ik(env, side, p_env, R, seed=seed)
            if q is None:
                continue
            cost = self.cap_cost(side, seed, q) + order_weight * k
            if best is None or cost < best[0]:
                best = (cost, q, R, tag)
        return None if best is None else best[1:]

    def bin_slack(self, env, pts):
        """Smallest clearance (m) of world points from the bin walls / rim and the table: points over the bin's outer
        footprint must be inside the inner opening (above the floor) or above the rim; elsewhere above the table."""
        b = env.bin
        bp, yaw, op = np.asarray(b["pos"], float), float(b["yaw"]), b["opening"]
        c, s_ = math.cos(-yaw), math.sin(-yaw)
        d = np.asarray(pts, float) - bp
        xb, yb, zb = c * d[:, 0] - s_ * d[:, 1], s_ * d[:, 0] + c * d[:, 1], d[:, 2]
        hx, hy = op["outer_half_xy_m"]
        ih = op["inner_half_m"]
        ix, iy = min(ih["+x"][1], ih["-x"][1]), min(ih["+y"][1], ih["-y"][1])
        rim, floor = float(op["rim_z_m"]), float(op["floor_z_m"])
        over_bin = (np.abs(xb) <= hx) & (np.abs(yb) <= hy)
        in_open = np.minimum(ix - np.abs(xb), iy - np.abs(yb))          # >0: inside the opening (xy)
        slack_rim = zb - rim
        slack_inside = np.minimum(in_open, zb - floor)
        slack_over = np.maximum(slack_rim, slack_inside)
        slack_out = zb + (bp[2] - env.table_z) + 0.025                  # off the bin: may rest on the table
        slack = np.where(over_bin, slack_over, slack_out)
        return float(slack.min())

    def rigid_path_slack(self, env, side, q0, q1, pts, n=16):
        """Clearance of points carried rigidly by the gripper along the joint interpolation q0 -> q1."""
        a = env.arm[side]
        T0 = K.fk(q0)
        T0[:3, 3] += a.base
        inv0 = np.linalg.inv(T0)
        P = np.c_[np.asarray(pts, float), np.ones(len(pts))]
        worst = np.inf
        for s_ in np.linspace(0, 1, n):
            T = K.fk(np.asarray(q0) + s_ * (np.asarray(q1) - np.asarray(q0)))
            T[:3, 3] += a.base
            worst = min(worst, self.bin_slack(env, (T @ inv0 @ P.T).T[:, :3]))
        return worst

    def carry(self, env, side, q_goal, pts, margin=0.012, max_lift=0.25):
        """Joint-space carry of a held object (points `pts`, world) to q_goal. If the rigidly carried object would cut
        a bin wall or the table on the way, lift straight up first (smallest lift that clears)."""
        a = env.arm[side]
        q0 = a.q_cmd.copy()
        if self.rigid_path_slack(env, side, q0, q_goal, pts) >= margin:
            yield from self.joint_move(env, side, q_goal)
            return True
        T0 = K.fk(q0)
        p0 = a.pad_env(q0)
        for dz in np.arange(0.04, max_lift + 1e-6, 0.03):
            qv = self.ik(env, side, p0 + np.array([0, 0, dz]), T0[:3, :3], seed=q0, extra_seeds=False,
                         free_axis=T0[:3, 0])
            if qv is None:
                continue
            pts_v = pts + np.array([0, 0, dz])
            if (self.rigid_path_slack(env, side, q0, qv, pts) >= margin and
                    self.rigid_path_slack(env, side, qv, q_goal, pts_v) >= margin):
                yield from self.joint_move(env, side, qv)
                yield from self.joint_move(env, side, q_goal)
                return True
        env.log(side, "carry_no_clear_path")
        yield from self.transfer(env, side, q_goal, z_min=float(np.max(pts[:, 2])))
        return False

    def lower_to(self, env, side, p_end, R, pts, free_axis=None, vlin=0.16, margin=0.004):
        """Lower a held object into the bin: one joint-space min-jerk move (shortest under the caps) if the rigidly
        carried object stays clear of the walls on the way, else a straight Cartesian move."""
        a = env.arm[side]
        q = self.ik(env, side, p_end, R, seed=a.q_cmd, free_axis=free_axis, extra_seeds=False)
        if q is not None and self.rigid_path_slack(env, side, a.q_cmd, q, pts) >= margin:
            yield from self.joint_move(env, side, q)
            return True
        ok = yield from self.cart_move(env, side, p_end, R, vlin=vlin, free_axis=free_axis)
        return ok

    def zone_acquire(self, env, side, name="zone", timeout_s=60.0):
        """Bin-zone mutex: wait (without holding the zone) until it is free, then take it. If both arms hold objects,
        the one that started holding first goes first. Returns waited ticks."""
        n = 0
        other = "right" if side == "left" else "left"
        mine, theirs = env.arm[side], env.arm[other]

        def blocked():
            if env.flags.get(name) not in (None, side):
                return True
            return (theirs.holding and mine.holding and theirs.hold_start is not None and mine.hold_start is not None
                    and theirs.hold_start < mine.hold_start and not env.flags.get(f"{other}_placed_current"))
        while blocked() and n < timeout_s * 30:
            n += 1
            yield
        env.flags[name] = side
        return n

    def zone_release(self, env, side, name="zone"):
        if env.flags.get(name) == side:
            env.flags[name] = None

    def wait_flag(self, env, side, name, timeout_s=60.0):
        n = int(timeout_s * 30)
        for _ in range(n):
            if env.flags.get(name):
                return True
            yield
        return False

    # ---------------------------------------------------------------- v5: strict one arm at a time
    # The user (2026-11-17): "one arm a time ... we never have both arms work on different objects in the demo".
    # An env runs an ordered step list; step k belongs to one arm. That arm waits (still: its command does not
    # change) until env.flags["turn"] == k, does pick -> place -> retract (and returns to its rest pose when the next
    # step is the other arm's), then hands the turn on. The idle arm never moves while the other one works.
    def turn_take(self, env, side, k):
        n = 0
        while env.flags.get("turn", 0) != k:
            n += 1
            yield
        env.flags["active"] = side
        env.log(side, "turn_start", k=k, waited_s=round(n / 30, 2))

    def turn_pass(self, env, side, k):
        env.flags["active"] = None
        env.flags["turn"] = k + 1
        env.log(side, "turn_end", k=k)

    def rest(self, env, side, q_rest=None):
        """Return to the rest (start) pose, lifted first if the pad would dip on the way."""
        a = env.arm[side]
        q_rest = env.q_park[side] if q_rest is None else q_rest
        if np.abs(np.asarray(q_rest) - a.q_cmd).max() > 1e-4:
            yield from self.transfer(env, side, q_rest, z_min=a.pad_env(a.q_cmd)[2])
        env.log(side, "at_rest")
