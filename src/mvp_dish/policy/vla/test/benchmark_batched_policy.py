"""Time repeated batched OpenPI requests with the mixed-dish input shapes.

Run from the OpenPI checkout after starting serve_batched_policy.py. The first
request warms JAX compilation and is excluded from the reported medians.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--observations", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.observations < 1 or args.repeats < 1:
        parser.error("observations and repeats must be positive")

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    observation = {
        "state": np.zeros(14, dtype=np.float32),
        "prompt": "place the mixed dishes into the plastic bin",
        "top_camera-images-rgb": rgb,
        "left_camera-images-rgb": rgb,
        "right_camera-images-rgb": rgb,
    }
    payload = msgpack_numpy.Packer().pack({"batch": [observation] * args.observations})
    rows = []
    with connect(f"ws://{args.host}:{args.port}", compression=None, max_size=None,
                 ping_interval=None) as websocket:
        metadata = msgpack_numpy.unpackb(websocket.recv())
        for index in range(args.repeats + 1):
            start = time.perf_counter()
            websocket.send(payload)
            response = websocket.recv()
            elapsed_ms = (time.perf_counter() - start) * 1000
            if isinstance(response, str):
                raise RuntimeError(response)
            result = msgpack_numpy.unpackb(response)
            if np.asarray(result["actions"]).shape != (args.observations, 50, 14):
                raise ValueError(f"unexpected actions shape: {np.asarray(result['actions']).shape}")
            if index:
                rows.append({
                    "roundtrip_ms": round(elapsed_ms, 1),
                    "server_infer_ms": round(result["server_timing"]["infer_ms"], 1),
                    "model_infer_ms": round(result["policy_timing"]["infer_ms"], 1),
                    "model_batch_sizes": result["policy_timing"]["model_batch_sizes"],
                })
    print(json.dumps({
        "observations": args.observations,
        "microbatch_size": metadata["microbatch_size"],
        "max_microbatch_size": metadata["max_microbatch_size"],
        "payload_mib": round(len(payload) / 2**20, 1),
        "repeats": args.repeats,
        "median_roundtrip_ms": round(statistics.median(row["roundtrip_ms"] for row in rows), 1),
        "median_server_infer_ms": round(statistics.median(row["server_infer_ms"] for row in rows), 1),
        "median_model_infer_ms": round(statistics.median(row["model_infer_ms"] for row in rows), 1),
        "calls": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
