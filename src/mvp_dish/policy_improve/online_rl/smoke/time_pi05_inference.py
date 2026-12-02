"""Time pi05 (dish 10k checkpoint) chunk inference on this GPU at several batch sizes and denoising-step counts.

Loads the policy directly (no server), builds synthetic observations in the matched runner's format
(3 x 480x640 RGB + 14-D state + prompt) and times, per batch: input transforms (CPU), the jitted
sample_actions call (GPU, block_until_ready), and output transforms. Writes one JSON.

    EXP=/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45
    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
    PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src ~/openpi/.venv/bin/python time_pi05_inference.py --out <json>
"""
from __future__ import annotations

import argparse
import json
import socket
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.training import config as _config

CONFIG = "pi05_yam_delivery_variable_dish_full"
CKPT = "/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000"
PROMPT = "place the mixed dishes into the plastic bin"
# median real first-frame state of the 27 matched episodes (jam_matched_10k_sam3d_r5/initial_joints.json)
START = [-0.197795, 0.47055, 0.967231, -0.71355, -0.291638, -0.316052, 0.997318,
         0.196269, 0.370985, 1.075952, -0.850118, 0.122644, 0.414473, 0.988443]


def make_obs(rng: np.random.Generator) -> dict:
    state = np.asarray(START, np.float32) + rng.normal(0, 0.02, 14).astype(np.float32)
    obs = {"state": state, "prompt": PROMPT}
    for key in ("top_camera", "left_camera", "right_camera"):
        obs[f"{key}-images-rgb"] = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    return obs


def peak_gb() -> float | None:
    stats = jax.devices()[0].memory_stats() or {}
    value = stats.get("peak_bytes_in_use")
    return None if value is None else round(value / 2**30, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16, 30, 48])
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 2], help="denoising steps K")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    t_load = time.perf_counter()
    policy = policy_config.create_trained_policy(_config.get_config(CONFIG), CKPT)
    load_s = time.perf_counter() - t_load
    rng = np.random.default_rng(0)
    results = {"host": socket.gethostname(), "device": str(jax.devices()[0]), "config": CONFIG,
               "checkpoint": CKPT, "load_s": round(load_s, 1), "runs": []}
    print(json.dumps({k: results[k] for k in ("device", "load_s")}), flush=True)
    for steps in args.steps:
        for batch in args.batches:
            policy._sample_kwargs = {"num_steps": steps}
            rows = []
            for rep in range(args.repeats + 1):  # first call compiles
                observations = [make_obs(rng) for _ in range(batch)]
                t0 = time.perf_counter()
                inputs = [policy._input_transform(jax.tree.map(lambda x: x, o)) for o in observations]
                merged = jax.tree.map(lambda *v: np.stack(v), *inputs)
                tensors = jax.tree.map(jnp.asarray, merged)
                t1 = time.perf_counter()
                policy._rng, key = jax.random.split(policy._rng)
                actions = policy._sample_actions(key, model_lib.Observation.from_dict(tensors),
                                                 **policy._sample_kwargs)
                actions = np.asarray(jax.block_until_ready(actions))
                t2 = time.perf_counter()
                states = np.asarray(tensors["state"])
                outs = [policy._output_transform({"state": states[i], "actions": actions[i]})
                        for i in range(batch)]
                t3 = time.perf_counter()
                rows.append({"input_ms": (t1 - t0) * 1e3, "model_ms": (t2 - t1) * 1e3,
                             "output_ms": (t3 - t2) * 1e3})
            assert outs[0]["actions"].shape[-1] == 14, outs[0]["actions"].shape
            timed = rows[1:]
            run = {"num_steps": steps, "batch": batch, "compile_call_ms": round(rows[0]["model_ms"]),
                   **{f"{k}_median": round(statistics.median(r[k] for r in timed), 1)
                      for k in ("input_ms", "model_ms", "output_ms")},
                   "peak_gb": peak_gb()}
            run["model_ms_per_sample"] = round(run["model_ms_median"] / batch, 1)
            run["total_ms_median"] = round(run["input_ms_median"] + run["model_ms_median"] + run["output_ms_median"], 1)
            results["runs"].append(run)
            print(json.dumps(run), flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
