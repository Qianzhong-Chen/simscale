"""Serve the usual OpenPI checkpoint with an additional batched VLA request.

Run this script from the OpenPI checkout with ``uv run --no-sync``. Ordinary
single-observation clients still use the stock OpenPI protocol.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import socket
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
import tyro

OPENPI_SCRIPTS = Path(__file__).resolve().parents[5] / "openpi" / "scripts"
if not OPENPI_SCRIPTS.is_dir():
    OPENPI_SCRIPTS = Path.home() / "openpi" / "scripts"
# Serve a checkpoint whose config lives on another openpi revision: point OPENPI_SCRIPTS (and
# PYTHONPATH for openpi/openpi_client) at an exported source tree of that revision.
OPENPI_SCRIPTS = Path(os.environ.get("OPENPI_SCRIPTS", OPENPI_SCRIPTS))
sys.path.insert(0, str(OPENPI_SCRIPTS))
import serve_policy  # noqa: E402
from openpi.models import model as model_lib  # noqa: E402
from openpi.serving.websocket_policy_server import WebsocketPolicyServer  # noqa: E402


@dataclasses.dataclass
class Args(serve_policy.Args):
    microbatch_size: int = 0
    """Maximum observations per model call; 0 (default) uses the full request size."""


class BatchedPolicy:
    def __init__(self, policy, microbatch_size: int = 0):
        if microbatch_size < 0:
            raise ValueError("microbatch-size must be nonnegative; 0 means automatic")
        self.policy = policy
        self.microbatch_size = microbatch_size

    def infer(self, request):
        if "batch" not in request:
            return self.policy.infer(request)
        observations = request["batch"]
        if not isinstance(observations, list) or not observations:
            raise ValueError("batch must be a nonempty list of observations")
        maximum = self.microbatch_size or len(observations)
        model_batch_size = min(len(observations), maximum)
        batches = [observations[i:i+model_batch_size]
                   for i in range(0, len(observations), model_batch_size)]
        # Pad the last call with a duplicate input. This keeps every model call
        # in the request at one JAX shape without adding dummy results.
        pieces = []
        infer_ms = 0.0
        for batch in batches:
            padded = batch + [batch[-1]] * (model_batch_size - len(batch))
            result = self._infer_one(padded)
            pieces.append(result["actions"][:len(batch)])
            infer_ms += result["infer_ms"]
        return {"actions": np.concatenate(pieces),
                "policy_timing": {"infer_ms": infer_ms,
                                  "batch_size": len(observations),
                                  "microbatches": [len(part) for part in batches],
                                  "model_batch_sizes": [model_batch_size] * len(batches)}}

    def _infer_one(self, observations):
        p = self.policy
        # Apply normalization and image/prompt transforms independently: many
        # OpenPI transforms intentionally operate on a single observation.
        inputs = [p._input_transform(jax.tree.map(lambda x: x, obs)) for obs in observations]
        merged = jax.tree.map(lambda *values: np.stack(values), *inputs)
        if p._is_pytorch_model:
            tensors = jax.tree.map(
                lambda x: torch.from_numpy(np.asarray(x)).to(p._pytorch_device), merged
            )
            sample_arg = p._pytorch_device
        else:
            tensors = jax.tree.map(jnp.asarray, merged)
            p._rng, sample_arg = jax.random.split(p._rng)
        start = time.monotonic()
        actions = p._sample_actions(sample_arg, model_lib.Observation.from_dict(tensors), **p._sample_kwargs)
        if p._is_pytorch_model:
            actions = actions.detach().cpu().numpy()
            states = tensors["state"].detach().cpu().numpy()
        else:
            actions = np.asarray(actions)
            states = np.asarray(tensors["state"])
        elapsed_ms = (time.monotonic() - start) * 1000
        outputs = [p._output_transform({"state": states[i], "actions": actions[i]})
                   for i in range(len(observations))]
        return {"actions": np.stack([o["actions"] for o in outputs]),
                "infer_ms": elapsed_ms}


def main():
    args = tyro.cli(Args)
    if args.record:
        raise ValueError("--record is not supported by the batched server")
    if args.microbatch_size < 0:
        raise ValueError("microbatch-size must be nonnegative; 0 means automatic")
    policy = serve_policy.create_policy(args)
    metadata = dict(policy.metadata)
    metadata["batched_vla_protocol"] = 1
    metadata["batch_plan_protocol"] = 1
    metadata["microbatch_size"] = args.microbatch_size or "auto"
    metadata["max_microbatch_size"] = args.microbatch_size or "request_size"
    logging.info("Serving batched policy on %s:%s", socket.gethostname(), args.port)
    WebsocketPolicyServer(BatchedPolicy(policy, args.microbatch_size), host="0.0.0.0", port=args.port,
                          metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
