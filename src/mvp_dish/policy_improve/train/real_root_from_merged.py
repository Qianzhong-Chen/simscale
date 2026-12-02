"""Reconstruct the real training set (Qianzhong-Chen/1013_delivery_variable_dish, original episode_index 0..89, the
10k's training copy schema) from the real episodes inside a merged pim dataset, so builds can run off-cluster.
Parquet/videos are copied (real columns byte-identical, as verify_dataset checked at build time); episode_index and
the global index are rewritten to the original numbering. Each episode's state/actions are checked against the raw
real recording (sorted raw folder k == episode k, per the training copy's conversion_manifest).
  python real_root_from_merged.py <merged dataset> <raw real task dir> <out dir>
"""
import json
import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CAMS = ["left_camera-images-rgb", "right_camera-images-rgb", "top_camera-images-rgb"]
src, raw_dir, out = sys.argv[1:4]
if os.path.exists(out):
    sys.exit(f"{out} exists")
tmp = out + ".partial"
shutil.rmtree(tmp, ignore_errors=True)
prov = [json.loads(line) for line in open(f"{src}/meta/pim_provenance.jsonl")]
stats = {d["episode_index"]: d["stats"] for d in map(json.loads, open(f"{src}/meta/episodes_stats.jsonl"))}
real = {p["real_episode_index"]: p for p in prov if p["origin"] == "real" and p.get("repeat", 0) == 0}
assert sorted(real) == list(range(90)), sorted(real)[:5]
raws = sorted(d for d in os.listdir(raw_dir) if d.startswith("episode_"))
assert len(raws) == 90, len(raws)
os.makedirs(f"{tmp}/meta")
eps, eps_stats, g, maxdiff = [], [], 0, 0.0
for k in range(90):
    j = real[k]["episode_index"]
    t = pq.read_table(f"{src}/data/chunk-000/episode_{j:06d}.parquet")
    T = t.num_rows
    cols = {c: t.column(c) for c in t.column_names}
    cols["episode_index"] = pa.array(np.full(T, k, np.int64))
    cols["index"] = pa.array(np.arange(g, g + T, dtype=np.int64))
    t2 = pa.Table.from_arrays([cols[c] for c in t.column_names], schema=t.schema)
    rd = f"{raw_dir}/{raws[k]}"
    raw_state = np.concatenate([np.load(f"{rd}/left-joint_pos.npy").reshape(-1, 6), np.load(f"{rd}/left-gripper_pos.npy").reshape(-1, 1),
                                np.load(f"{rd}/right-joint_pos.npy").reshape(-1, 6), np.load(f"{rd}/right-gripper_pos.npy").reshape(-1, 1)], 1)
    raw_act = np.concatenate([np.load(f"{rd}/action-left-pos.npy").reshape(-1, 7), np.load(f"{rd}/action-right-pos.npy").reshape(-1, 7)], 1)
    st = np.asarray(t.column("state").to_pylist(), np.float32)
    ac = np.asarray(t.column("actions").to_pylist(), np.float32)
    assert len(raw_state) == T, (k, len(raw_state), T)
    d = max(np.abs(st - raw_state.astype(np.float32)).max(), np.abs(ac - raw_act.astype(np.float32)).max())
    maxdiff = max(maxdiff, float(d))
    assert d < 1e-6, (k, d)
    os.makedirs(f"{tmp}/data/chunk-000", exist_ok=True)
    pq.write_table(t2, f"{tmp}/data/chunk-000/episode_{k:06d}.parquet")
    for cam in CAMS:
        os.makedirs(f"{tmp}/videos/chunk-000/{cam}", exist_ok=True)
        shutil.copyfile(f"{src}/videos/chunk-000/{cam}/episode_{j:06d}.mp4", f"{tmp}/videos/chunk-000/{cam}/episode_{k:06d}.mp4")
    s = dict(stats[j])
    s["episode_index"] = {"min": [k], "max": [k], "mean": [float(k)], "std": [0.0], "count": [T]}
    s["index"] = {"min": [g], "max": [g + T - 1], "mean": [g + (T - 1) / 2], "std": stats[j]["index"]["std"], "count": [T]}
    eps.append({"episode_index": k, "tasks": ["place the mixed dishes into the plastic bin"], "length": T})
    eps_stats.append({"episode_index": k, "stats": s})
    g += T
info = json.load(open(f"{src}/meta/info.json"))
info.update(total_episodes=90, total_frames=g, total_videos=270, total_chunks=1, splits={"train": "0:90"})
json.dump(info, open(f"{tmp}/meta/info.json", "w"), indent=4)
shutil.copyfile(f"{src}/meta/tasks.jsonl", f"{tmp}/meta/tasks.jsonl")
with open(f"{tmp}/meta/episodes.jsonl", "w") as f:
    f.writelines(json.dumps(e) + "\n" for e in eps)
with open(f"{tmp}/meta/episodes_stats.jsonl", "w") as f:
    f.writelines(json.dumps(e) + "\n" for e in eps_stats)
json.dump({"source": src, "raw_check_dir": raw_dir, "episodes": 90, "frames": g, "max_abs_diff_vs_raw": maxdiff},
          open(f"{tmp}/meta/reconstructed_from.json", "w"), indent=1)
os.rename(tmp, out)
print(json.dumps({"episodes": 90, "frames": g, "max_abs_diff_vs_raw": maxdiff}))
