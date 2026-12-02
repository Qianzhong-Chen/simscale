"""Compare sim state/action distributions with the 10k checkpoint's norm stats (which are NOT recomputed).

Reproduces openpi's training view from the raw YAM episodes:
  state[t]   = [L joint 6, L gripper, R joint 6, R gripper]
  actions[t] = 50-frame chunk of absolute targets a[t..t+49] (clamped at episode end, as LeRobot does),
               then DeltaActions(make_bool_mask(6,-1,6,-1)): joints minus state[t], grippers absolute.
Quantile normalisation maps q01 -> -1 and q99 -> +1. Reports per-dim sim p01/p99, the normalised p01/p99,
and the share of values outside [-1, 1] (real is ~2% by construction) and outside [-1.5, 1.5].
Runs the same code on the real raw episodes as a check that it reproduces the 10k stats.
"""
import argparse
import json
import os

import numpy as np

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
H = 50
DIMS = [f"L_j{i}" for i in range(1, 7)] + ["L_grip"] + [f"R_j{i}" for i in range(1, 7)] + ["R_grip"]
MASK = np.array([True] * 6 + [False] + [True] * 6 + [False])


def load_ep(p):
    lj = np.load(f"{p}/left-joint_pos.npy").reshape(-1, 6)
    rj = np.load(f"{p}/right-joint_pos.npy").reshape(-1, 6)
    lg = np.load(f"{p}/left-gripper_pos.npy").reshape(-1, 1)
    rg = np.load(f"{p}/right-gripper_pos.npy").reshape(-1, 1)
    al = np.load(f"{p}/action-left-pos.npy").reshape(-1, 7)
    ar = np.load(f"{p}/action-right-pos.npy").reshape(-1, 7)
    state = np.concatenate([lj, lg, rj, rg], 1).astype(np.float32)
    act = np.concatenate([al, ar], 1).astype(np.float32)
    return state, act


def chunks(state, act, stride):
    T = len(state)
    t0 = np.arange(0, T, stride)
    idx = np.minimum(t0[:, None] + np.arange(H)[None, :], T - 1)
    a = act[idx]  # (n, H, 14)
    a[..., MASK] -= state[t0][:, None, MASK]
    return state[t0], a.reshape(-1, 14)


def collect(paths, stride):
    S, A = [], []
    for p in paths:
        s, a = chunks(*load_ep(p), stride)
        S.append(s)
        A.append(a)
    return np.concatenate(S), np.concatenate(A)


def report(x, q01, q99):
    n = 2 * (x - q01) / np.maximum(q99 - q01, 1e-6) - 1
    return {
        "p01": np.quantile(x, 0.01, axis=0).round(4).tolist(),
        "p99": np.quantile(x, 0.99, axis=0).round(4).tolist(),
        "norm_p01": np.quantile(n, 0.01, axis=0).round(3).tolist(),
        "norm_p99": np.quantile(n, 0.99, axis=0).round(3).tolist(),
        "frac_out_1": (np.abs(n) > 1).mean(0).round(4).tolist(),
        "frac_out_1p5": (np.abs(n) > 1.5).mean(0).round(4).tolist(),
        "n": int(len(x)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest_r3_combined.json (all sim episodes)")
    ap.add_argument("--sim-root", required=True)
    ap.add_argument("--real-raw", default=None)
    ap.add_argument("--norm-stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    ns = json.load(open(a.norm_stats))["norm_stats"]
    q = {k: (np.array(ns[k]["q01"][:14], np.float32), np.array(ns[k]["q99"][:14], np.float32)) for k in ("state", "actions")}
    man = json.load(open(a.manifest))
    setdirs = {"rs_vla_v1": "scenario/rs_vla_v1", "cap_085952_v2": "scenario/cap_085952_v2",
               "cap_091502_v2": "scenario/cap_091502_v2", "objrs_v1": "object/objrs_v1"}
    groups = {}
    for e in man["sim_episodes"]:
        d = e.get("path") or f"{a.sim_root}/{setdirs.get(e['set'], e['set'])}/{TASK}/{e['episode']}"
        if not os.path.isdir(d):  # flat cluster layout <root>/<set>/
            d = f"{a.sim_root}/{e['set']}/{TASK}/{e['episode']}"
        groups.setdefault(e["set"], []).append(d)
    groups["sim_all"] = [p for g in list(groups.values()) for p in g]
    if a.real_raw:
        groups["real_raw"] = sorted(f"{a.real_raw}/{d}" for d in os.listdir(a.real_raw) if d.startswith("episode_"))
    out = {"norm_stats": a.norm_stats, "dims": DIMS, "q01": {k: v[0].round(4).tolist() for k, v in q.items()},
           "q99": {k: v[1].round(4).tolist() for k, v in q.items()}, "groups": {}}
    for g, paths in groups.items():
        s, act = collect(paths, a.stride)
        out["groups"][g] = {"episodes": len(paths), "state": report(s, *q["state"]), "actions": report(act, *q["actions"])}
        print(g, len(paths), "state out>1", np.round(out["groups"][g]["state"]["frac_out_1"], 3).tolist())
        print(g, len(paths), "act   out>1", np.round(out["groups"][g]["actions"]["frac_out_1"], 3).tolist())
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
