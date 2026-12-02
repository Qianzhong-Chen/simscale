"""In-process expert (code-as-policy) interface for record_runner.py: `--policy py:<module>:<Class>`.

The runner calls, in the Isaac process, with numpy arrays only (no torch, no Isaac handles):

    expert = Class(**json.loads(args.expert_args))      # once, after the scene is built and settled
    expert.reset(scenes, info)                           # once, before tick 0
    for tick in range(...):                              # 30 Hz policy ticks
        targets = expert.act(tick, state, priv)          # (n, 14) float, every tick, for ALL n envs
        apply(targets)                                   # same clamp as for the VLA (see below)
        4 x PROBE_SUBSTEPS physics steps; verifier every 3rd tick

Return value of act(): absolute targets per env, layout [L j1..j6, L gripper, R j1..j6, R gripper];
joints in rad, gripper normalised (1 = open, 0 = closed; the runner maps it to the finger slide
OPEN * clip(g, 0, 1), OPEN = -0.0475 m). Rows of finished envs (priv["running"][i] False) are ignored.
The runner applies exactly the VLA path's limits: joint limits, then +-0.08 rad per tick around the measured
joint position, and +-5 mm per tick around each measured finger. So an expert must produce smooth 30 Hz
targets (as a teleoperator's leader arm would); big jumps are rate-limited and show up in sim_state.npz
`clamped`.

`scenes`: list of the n scene dicts (env-frame positions; objects[j]["instance_id"/"asset_id"/"position_m"/
"yaw_rad"/"local_bounds_m"], bin["position_m"/"yaw_rad"/"local_bounds_m"/"opening"], table_z_m, source...).

`info` (static):
    num_envs, dt (1/30), physics_dt, env_origins (n,3) world, joint_names (J,), finger_open_m (-0.0475),
    joint_limits (n,2,J,2) [arm][joint][lo,hi], initial_state (n,14) (the state at tick 0),
    time_limits_s (n,), arm_base_pos (n,2,3) env frame, camera_config (dict or None)

`state`: (n,14) float32, exactly the VLA's proprio state (gripper = clip(q[left_finger]/OPEN, 0, 1)).

`priv` (privileged sim state at the start of the tick, before this tick's action; env frame, quats wxyz):
    tick, t (s), running (n,) bool
    joint_pos, joint_vel (n,2,J)              both arms, joint_names order (fingers in m)
    link6_pose (n,2,7)                         [x,y,z,qw,qx,qy,qz] per arm
    objects: list of n dicts {ids, assets, pos (K,3), quat (K,4), lin_vel (K,3), ang_vel (K,3)}
    bins:    list of n dicts {asset_id, pos (3,), quat (4,), yaw, local_bounds_m, opening (dict or None)}
    verdict: list of n latest verifier verdicts (dict or None; per-object checks under "objects")

No camera images are passed (experts act on privileged state). Experts must not touch the simulator.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np


class Expert:
    """Base class; subclass and override reset() and act()."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def reset(self, scenes: list[dict], info: dict) -> None:
        self.scenes, self.info = scenes, info

    def act(self, tick: int, state: np.ndarray, priv: dict) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        """Identity written to each episode's metadata (sim.policy)."""
        return {"class": f"{type(self).__module__}.{type(self).__qualname__}", "kwargs": self.kwargs}


def load_expert(spec: str, kwargs_json: str | None = None) -> Expert:
    """spec = 'py:<module.path>:<Class>' or 'py:/abs/path/file.py:<Class>'."""
    if not spec.startswith("py:"):
        raise ValueError(f"expert spec must start with 'py:': {spec}")
    target, _, cls_name = spec[3:].rpartition(":")
    if not target or not cls_name:
        raise ValueError(f"expert spec must be py:<module>:<Class>: {spec}")
    if target.endswith(".py"):
        path = Path(target)
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    cls = getattr(module, cls_name)
    expert = cls(**(json.loads(kwargs_json) if kwargs_json else {}))
    for name in ("reset", "act"):
        if not callable(getattr(expert, name, None)):
            raise TypeError(f"{spec} has no {name}()")
    return expert


def module_file(spec: str) -> str | None:
    target = spec[3:].rpartition(":")[0]
    if target.endswith(".py"):
        return target
    try:
        return importlib.util.find_spec(target).origin
    except Exception:
        return None
