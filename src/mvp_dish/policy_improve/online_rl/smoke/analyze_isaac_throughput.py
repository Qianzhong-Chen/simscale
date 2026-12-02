"""Summarize run_isaac_throughput.sh output: env control-ticks per wall second per render mode, and how far
sparse-rendered observations differ from dense-rendered ones at the same control tick (same open-loop motion).

    python3 analyze_isaac_throughput.py <run_dir>    # writes <run_dir>/analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CAMS = ("top_camera", "left_camera", "right_camera")


def timing(mode_dir: Path) -> dict:
    summary = json.loads((mode_dir / "summary_result.json").read_text())
    t = summary["timings_s"]
    steps = summary["sim_step_counts"]
    calls = json.loads((mode_dir / "obs" / "calls.json").read_text())
    n = calls[0]["n"]
    ticks = calls[-1]["tick"] + (calls[1]["tick"] - calls[0]["tick"])  # approx ticks executed
    loop_wall = calls[-1]["wall"] - calls[0]["wall"]
    loop_ticks = calls[-1]["tick"] - calls[0]["tick"]
    return {"envs": n, "policy_calls": len(calls), "approx_ticks": ticks,
            "rendered_steps": steps["rendered"], "physics_only_steps": steps["physics_only"],
            "sim_render_step_ms": 1e3 * t["sim_render_step_s"] / max(steps["rendered"], 1),
            "sim_physics_only_step_ms": 1e3 * t["sim_physics_only_step_s"] / max(steps["physics_only"], 1),
            "sim_s": t["sim_s"], "policy_roundtrip_s": t["policy_roundtrip_s"],
            "reset_scene_s": t["reset_scene_s"], "evaluation_wall_s": t["evaluation_wall_s"],
            "video_write_s": t["video_write_s"],
            "loop_env_ticks_per_s": n * loop_ticks / loop_wall,
            "sim_only_env_ticks_per_s": n * loop_ticks / max(t["sim_s"] - t.get("reset_sim_overlap_s", 0), 1e-9)}


def compare(run: Path) -> dict:
    dense, sparse = run / "dense" / "obs", run / "sparse" / "obs"
    out = {}
    calls = sorted(set(p.name for p in dense.glob("call_*.npz")) & set(p.name for p in sparse.glob("call_*.npz")))
    for name in calls:
        a, b = np.load(dense / name), np.load(sparse / name)
        row = {"state_maxabs_diff": float(np.abs(a["state"] - b["state"]).max())}
        for cam in CAMS:
            d = np.abs(a[cam].astype(np.int16) - b[cam].astype(np.int16))
            row[cam] = {"mean_abs": round(float(d.mean()), 2), "frac_px_gt20": round(float((d.max(-1) > 20).mean()), 4)}
        out[name] = row
    return out


def main() -> None:
    run = Path(sys.argv[1])
    result = {"run": str(run)}
    for mode in ("dense", "sparse"):
        if (run / mode / "summary_result.json").exists():
            result[mode] = timing(run / mode)
    if all(m in result for m in ("dense", "sparse")):
        result["obs_dense_vs_sparse"] = compare(run)
        result["speedup_sim_only"] = result["sparse"]["sim_only_env_ticks_per_s"] / result["dense"]["sim_only_env_ticks_per_s"]
    (run / "analysis.json").write_text(json.dumps(result, indent=1))
    brief = {k: v for k, v in result.items() if k != "obs_dense_vs_sparse"}
    print(json.dumps(brief, indent=1))
    if "obs_dense_vs_sparse" in result:
        for name, row in list(result["obs_dense_vs_sparse"].items())[::5]:
            print(name, json.dumps(row))


if __name__ == "__main__":
    main()
