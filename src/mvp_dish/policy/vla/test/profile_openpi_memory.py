"""Measure live and reserved GPU memory for one OpenPI inference batch.

Run each batch size in a fresh process from the OpenPI checkout with
XLA_PYTHON_CLIENT_PREALLOCATE=false. This uses the configured model's three
224x224 image inputs and 200-token prompt, without an Isaac simulation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time

import jax
import jax.numpy as jnp

from openpi.policies import policy_config
from openpi.training import config


CONFIG = "pi05_yam_delivery_variable_dish_full"
CHECKPOINT = "/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000"


def process_mib() -> int | None:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in output.splitlines():
        pid, memory = (part.strip() for part in line.split(",", 1))
        if int(pid) == os.getpid():
            return int(memory)
    return None


def snapshot(stage: str) -> None:
    gc.collect()
    device = jax.devices()[0]
    print(
        json.dumps(
            {
                "stage": stage,
                "pid": os.getpid(),
                "batch_size": ARGS.batch_size,
                "nvidia_smi_mib": process_mib(),
                "jax_allocator": device.memory_stats(),
            }
        ),
        flush=True,
    )


def main() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError("This probe requires the GPU backend")
    snapshot("before_model")
    train_config = config.get_config(CONFIG)
    policy = policy_config.create_trained_policy(train_config, CHECKPOINT)
    snapshot("after_model")

    spec, _ = train_config.model.inputs_spec(batch_size=ARGS.batch_size)
    obs = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), spec)
    obs = obs.replace(
        image_masks={key: jnp.ones((ARGS.batch_size,), dtype=jnp.bool_) for key in spec.image_masks},
        tokenized_prompt_mask=jnp.ones((ARGS.batch_size, spec.tokenized_prompt.shape[1]), dtype=jnp.bool_),
    )
    snapshot("after_inputs")
    for iteration in range(2):
        policy._rng, rng = jax.random.split(policy._rng)
        start = time.perf_counter()
        actions = policy._sample_actions(rng, obs)
        actions.block_until_ready()
        print(json.dumps({"stage": f"timing_{iteration + 1}",
                          "inference_ms": round((time.perf_counter() - start) * 1000, 1)}), flush=True)
        snapshot(f"after_inference_{iteration + 1}")
        del actions
        snapshot(f"after_release_{iteration + 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(4, 8), required=True)
    ARGS = parser.parse_args()
    main()
