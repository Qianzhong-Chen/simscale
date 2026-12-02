"""Code-as-policy core for the matched-eval runner (pim-scenario): per-env, per-arm generator programs that emit smooth
30 Hz absolute joint + gripper targets, the way a teleoperator's leader arm would.

A scene expert subclasses `CapExpert` and implements `program(env, side)`, a generator that drives one arm of one
env. Each `yield` advances one 30 Hz tick; the program sets the arm's command (`arm.q_cmd`, `arm.g_cmd`) through the
motion primitives below. Both arms run concurrently and coordinate through `env.flags`.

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
sys.path.insert(0, "/home/david_chen/yamlab/src/mvp_dish/policy_improve/common/recorder")
import kinematics as K  # noqa: E402
from expert_api import Expert  # noqa: E402

SIDES = ("left", "right")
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

    # ---------------------------------------------------------------- runner interface
    def reset(self, scenes, info):
        super().reset(scenes, info)
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.debug_dir / f"cap_log_{time.strftime('%Y%m%d_%H%M%S')}_{id(self) % 10000}.jsonl"
        self.envs = [Env(self, i, s, info) for i, s in enumerate(scenes)]
        self.fk_err = np.zeros((len(scenes), 2))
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
                      right=round(1000 * self.fk_err[e.i, 1], 3))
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

    def joint_move(self, env, side, q_goal, vmax=None, tmin=0.5, g_goal=None):
        a = env.arm[side]
        q0 = a.q_cmd.copy()
        q_goal = np.clip(np.asarray(q_goal, np.float64), a.limits[:, 0], a.limits[:, 1])
        g0 = a.g_cmd
        v = (vmax or self.vmax) * env.speed
        T = max(tmin / env.speed, 1.875 * float(np.abs(q_goal - q0).max()) / v)
        n = max(1, int(math.ceil(T * 30)))
        for k in range(1, n + 1):
            s = minjerk(k / n)
            a.q_cmd = q0 + s * (q_goal - q0)
            if g_goal is not None:
                a.g_cmd = g0 + s * (g_goal - g0)
            yield

    def cart_move(self, env, side, p_goal, R_goal=None, vlin=0.12, tmin=0.4, free_axis=None, g_goal=None,
                  abort=None):
        """Straight-line pad-centre move (env frame) with rotation slerp; IK every tick from the last command.
        Returns (via StopIteration value) True if every waypoint solved."""
        a = env.arm[side]
        T0 = K.fk(a.q_cmd)
        p0 = T0[:3, :3] @ K.PAD + T0[:3, 3] + a.base
        R0 = T0[:3, :3]
        R_goal = R0 if R_goal is None else R_goal
        p_goal = np.asarray(p_goal, np.float64)
        dist = float(np.linalg.norm(p_goal - p0))
        ang = float(np.linalg.norm(K.rot_to_vec(R_goal @ R0.T)))
        T = max(tmin / env.speed, 1.875 * dist / (vlin * env.speed), 1.875 * ang / (0.8 * env.speed))
        n = max(1, int(math.ceil(T * 30)))
        g0 = a.g_cmd
        ok = True
        for k in range(1, n + 1):
            s = minjerk(k / n)
            p = p0 + s * (p_goal - p0)
            R = slerp_R(R0, R_goal, s)
            q, ep, er = K.ik(p - a.base, R, a.q_cmd, limits=a.limits, free_axis=free_axis, iters=30)
            if ep > 5e-3 or er > 5e-2:
                ok = False
            step = q - a.q_cmd
            m = np.abs(step).max()
            if m > 0.06:  # never jump: keep within a teleop-like per-tick change
                step *= 0.06 / m
            a.q_cmd = a.q_cmd + step
            if g_goal is not None:
                a.g_cmd = g0 + s * (g_goal - g0)
            yield
            if abort is not None and abort():
                return False
        return ok

    def grip(self, env, side, g_goal, T=None):
        a = env.arm[side]
        g0 = a.g_cmd
        if T is None:
            T = 1.0 if g_goal < g0 else 0.9
        n = max(1, int(math.ceil(T * 30 / max(env.speed, 0.5))))
        for k in range(1, n + 1):
            a.g_cmd = g0 + minjerk(k / n) * (g_goal - g0)
            yield

    def settle(self, env, side, p_target, R_target, ticks=8, tol=0.003, max_iter=2):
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

    def wait_flag(self, env, side, name, timeout_s=60.0):
        n = int(timeout_s * 30)
        for _ in range(n):
            if env.flags.get(name):
                return True
            yield
        return False
