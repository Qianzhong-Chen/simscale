"""Action parity of a JAX openpi checkpoint and its PyTorch conversion (same observations, same noise).

Loads the JAX policy, infers `--n` observations with fixed noise, frees it, then does the same with the PyTorch
policy, and reports the action differences in normalised-std units. Run it for a known-good pair (10k) as the baseline:
the new conversion should differ from its JAX source about as much as 10k does from its own.
Observations: the station's start joint state (+ small seeded perturbations), seeded random 480x640 camera images,
the runner's prompt. GPU: one model at a time (JAX with platform allocator, no preallocation).

    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform PYTHONPATH=<openpi export>/src:... \
    python parity_check.py --jax-ckpt <dir with params/> --pt-ckpt <dir with model.safetensors> --out <json>
On us05 the 5090 needs a cu128 torch (~/venvs/online_rl) while JAX runs from ~/openpi/.venv: --stage jax there, then
--stage pt in the torch venv (same --out, --n, --seed).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

PROMPT = "place the mixed dishes into the plastic bin"


def observations(n: int, station: Path, seed: int) -> list[dict]:
    j = json.loads((station / "initial_joints.json").read_text())
    base = np.array(j["left"] + [j["left_gripper"]] + j["right"] + [j["right_gripper"]], dtype=np.float32)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        state = base + rng.normal(0, 0.05, base.shape).astype(np.float32)
        obs = {"state": state, "prompt": PROMPT}
        for cam in ("top_camera", "left_camera", "right_camera"):
            obs[f"{cam}-images-rgb"] = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        out.append(obs)
    return out


def run(config_name: str, ckpt: str, obs: list[dict], noise: np.ndarray, device: str | None) -> np.ndarray:
    from openpi.policies import policy_config
    from openpi.training import config as train_config_lib
    pol = policy_config.create_trained_policy(train_config_lib.get_config(config_name), ckpt, pytorch_device=device)
    acts = np.stack([pol.infer(dict(o), noise=noise[i].copy())["actions"] for i, o in enumerate(obs)])
    del pol
    gc.collect()
    return acts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_yam_delivery_variable_dish_full")
    ap.add_argument("--jax-ckpt", required=True)
    ap.add_argument("--pt-ckpt", required=True)
    ap.add_argument("--station", default="/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/online_rl/"
                                        "lambda_stage/station")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=("both", "jax", "pt"), default="both",
                    help="jax: save JAX actions to <out>.jax.npz; pt: load them, run PyTorch, compare (two venvs)")
    args = ap.parse_args()
    obs = observations(args.n, Path(args.station), args.seed)
    noise = np.random.default_rng(args.seed + 1).standard_normal((args.n, 50, 32)).astype(np.float32)
    t0 = time.monotonic()
    npz = Path(args.out + ".jax.npz")
    if args.stage in ("both", "jax"):
        a_jax = run(args.config, args.jax_ckpt, obs, noise, None)
        np.savez(npz, actions=a_jax)
        if args.stage == "jax":
            print(f"saved {npz}")
            return
        import jax
        jax.clear_caches()
        gc.collect()
    else:
        a_jax = np.load(npz)["actions"]
    a_pt = run(args.config, args.pt_ckpt, obs, noise, "cuda")
    d = np.abs(a_jax - a_pt)
    scale = a_jax.reshape(-1, a_jax.shape[-1]).std(axis=0) + 1e-6          # per-joint action spread
    res = {"jax_ckpt": args.jax_ckpt, "pt_ckpt": args.pt_ckpt, "n": args.n, "shape": list(a_jax.shape),
           "max_abs": float(d.max()), "mean_abs": float(d.mean()),
           "mean_abs_over_joint_std": float((d / scale).mean()), "max_abs_over_joint_std": float((d / scale).max()),
           "first_step_mean_abs": float(d[:, 0].mean()), "wall_s": time.monotonic() - t0}
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
