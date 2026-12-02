"""Trivial expert to prove the --policy py:... path: hold the initial arm pose, cycle both grippers.

    --policy py:/home/david_chen/yamlab/src/mvp_dish/policy_improve/common/recorder/test_expert.py:HoldToggleExpert
    --expert-args '{"period_s": 2.0}'

Gripper command: open (1.0) for the first half of each period, closed (0.0) for the second half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_api import Expert  # noqa: E402


class HoldToggleExpert(Expert):
    def __init__(self, period_s: float = 2.0):
        super().__init__(period_s=period_s)
        self.period_s = float(period_s)

    def reset(self, scenes, info):
        super().reset(scenes, info)
        self.hold = np.asarray(info["initial_state"], dtype=np.float32).copy()
        self.dt = float(info["dt"])

    def act(self, tick, state, priv):
        out = self.hold.copy()
        phase = (tick * self.dt) % self.period_s
        out[:, [6, 13]] = 1.0 if phase < self.period_s / 2 else 0.0
        return out
