"""CPU stand-in for serve_batched_policy.py, for timing Isaac without a GPU policy (planning smoke test).

Speaks the batched OpenPI websocket protocol the matched runner expects. Every env gets the same open-loop
trajectory: its first-call state plus a sinusoid on joint1 (base yaw) and joint5 (wrist) of both arms, indexed
by absolute control tick, so a dense and a sparse run command identical motion and their observations at the
same tick can be compared. Saves env-0 observations (3 RGB + state) for every call to --dump-dir.

    ~/openpi/.venv/bin/python fake_policy_server.py --port 8124 --chunk-steps 10 --dump-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

HORIZON = 50
CONTROL_HZ = 30.0
CAMERAS = ("top_camera-images-rgb", "left_camera-images-rgb", "right_camera-images-rgb")


class OpenLoopPolicy:
    def __init__(self, chunk_steps: int, dump_dir: Path | None, amp1: float, amp5: float, period_s: float):
        self.chunk_steps = chunk_steps
        self.dump_dir = dump_dir
        self.amp1, self.amp5, self.period_s = amp1, amp5, period_s
        self.calls = 0
        self.q0 = None
        self.log = []

    def infer(self, request):
        obs = request["batch"]
        n = len(obs)
        state = np.stack([np.asarray(o["state"], dtype=np.float32) for o in obs])
        if self.q0 is None or self.q0.shape[0] != n:
            self.q0, self.calls = state.copy(), 0
        ticks = self.calls * self.chunk_steps + np.arange(HORIZON)
        phase = 2 * np.pi * ticks / CONTROL_HZ / self.period_s
        actions = np.repeat(self.q0[:, None, :], HORIZON, axis=1)
        for offset in (0, 7):
            actions[:, :, offset + 0] += self.amp1 * np.sin(phase)
            actions[:, :, offset + 4] += self.amp5 * np.sin(phase)
        if self.dump_dir is not None:
            np.savez_compressed(self.dump_dir / f"call_{self.calls:04d}.npz", state=state[0],
                                **{key.split("-")[0]: np.asarray(obs[0][key]) for key in CAMERAS})
        self.log.append({"call": self.calls, "tick": int(ticks[0]), "wall": time.time(), "n": n})
        if self.dump_dir is not None:
            (self.dump_dir / "calls.json").write_text(json.dumps(self.log))
        self.calls += 1
        return {"actions": actions.astype(np.float32),
                "policy_timing": {"infer_ms": 0.0, "batch_size": n, "microbatches": [n],
                                  "model_batch_sizes": [n]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8124)
    parser.add_argument("--chunk-steps", type=int, required=True)
    parser.add_argument("--dump-dir", type=Path)
    parser.add_argument("--amp1", type=float, default=0.15, help="joint1 amplitude, rad")
    parser.add_argument("--amp5", type=float, default=0.40, help="joint5 amplitude, rad")
    parser.add_argument("--period-s", type=float, default=4.0)
    args = parser.parse_args()
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
    policy = OpenLoopPolicy(args.chunk_steps, args.dump_dir, args.amp1, args.amp5, args.period_s)
    metadata = {"batched_vla_protocol": 1, "batch_plan_protocol": 1, "microbatch_size": "auto",
                "max_microbatch_size": "request_size", "policy": "fake_open_loop_sinusoid (pim-online-rl smoke)"}
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
