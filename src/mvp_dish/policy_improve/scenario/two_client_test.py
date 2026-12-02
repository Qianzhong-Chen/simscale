"""Check that the shared batched policy server on :8121 serves two clients at once (pim-scenario).

Opens two websocket connections, each sends 3 batched requests concurrently (batch sizes 3 and 2, real-shaped
observations), checks every reply has actions of shape (batch, >=50, 14) and a constant batch plan per client.
    ~/miniforge3/envs/yam_lab/bin/python two_client_test.py [--port 8121]
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np

import sys
CLIENT_SRC = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45/packages/openpi-client/src")
sys.path.insert(0, str(CLIENT_SRC))
from openpi_client import msgpack_numpy  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

PROMPT = "place the mixed dishes into the plastic bin"


def obs(rng) -> dict:
    img = lambda: rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)  # noqa: E731
    state = np.array([-0.2, 0.47, 0.99, -0.7, -0.3, -0.33, 0.99, 0.2, 0.39, 1.12, -0.87, 0.13, 0.43, 0.99],
                     dtype=np.float32)
    return {"state": state, "prompt": PROMPT, "top_camera-images-rgb": img(),
            "left_camera-images-rgb": img(), "right_camera-images-rgb": img()}


def client(name: str, batch: int, port: int, out: dict) -> None:
    rng = np.random.default_rng(batch)
    packer = msgpack_numpy.Packer()
    res = []
    with connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None, open_timeout=30) as ws:
        meta = msgpack_numpy.unpackb(ws.recv())
        for _ in range(3):
            t0 = time.time()
            ws.send(packer.pack({"batch": [obs(rng) for _ in range(batch)]}))
            r = ws.recv()
            if isinstance(r, str):
                raise RuntimeError(r)
            p = msgpack_numpy.unpackb(r)
            res.append({"shape": np.asarray(p["actions"]).shape, "plan": p.get("policy_timing", {}),
                        "wall_s": round(time.time() - t0, 2)})
    out[name] = {"meta_batched": meta.get("batched_vla_protocol"), "replies": res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8121)
    a = ap.parse_args()
    out: dict = {}
    th = [threading.Thread(target=client, args=(n, b, a.port, out)) for n, b in (("A", 3), ("B", 2))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = True
    for n, b in (("A", 3), ("B", 2)):
        r = out.get(n)
        if not r:
            ok = False
            print(n, "no result")
            continue
        for x in r["replies"]:
            print(n, x["shape"], x["plan"].get("batch_size"), x["plan"].get("model_batch_sizes"), x["wall_s"], "s")
            ok &= x["shape"][0] == b and x["shape"][2] == 14 and x["shape"][1] >= 50
        plans = {str((x["plan"].get("batch_size"), x["plan"].get("model_batch_sizes"))) for x in r["replies"]}
        ok &= len(plans) == 1
    print("TWO_CLIENTS_OK" if ok else "TWO_CLIENTS_FAIL")


if __name__ == "__main__":
    main()
