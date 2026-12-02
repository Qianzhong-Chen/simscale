"""Build one LeRobot v2.1 dataset per run: a real prefix (from the 10k's real training copy) + converted sim episodes.

Output schema = the real training copy's (dgx01 /nfs_data/david_chen/lerobot/Qianzhong-Chen/1013_delivery_variable_dish):
  state, actions: fixed_size_list<float32>[14]; timestamp float32 (= frame_index/30); frame_index, episode_index,
  index, task_index int64 scalars; source_timestamp float64 (real: robot clock; sim: the raw timestamp.npy).
The 30c9b45 converter writes list<double> and list-wrapped scalars without source_timestamp, so sim parquet is
rewritten into this schema. Values are checked against the raw sim npy (state, actions, length) before writing.

Real episodes are copied unchanged except episode_index/index renumbering. Videos are copied byte-for-byte.
meta/: info.json (real's, totals updated), tasks.jsonl (real's), episodes.jsonl, episodes_stats.jsonl
(numeric stats recomputed from the written table, image stats copied from the source episode),
pim_provenance.jsonl (origin per output episode), pim_manifest.json (the run manifest).
"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TASK_DIR = "place_the_mixed_dishes_into_the_plastic_bin"
TASK = "place the mixed dishes into the plastic bin"
CAMS = ["left_camera-images-rgb", "right_camera-images-rgb", "top_camera-images-rgb"]
SET_DIRS = {"rs_vla_v1": "scenario/rs_vla_v1", "cap_085952_v2": "scenario/cap_085952_v2",
            "cap_091502_v2": "scenario/cap_091502_v2", "objrs_v1": "object/objrs_v1"}
COLS = ["state", "actions", "timestamp", "frame_index", "episode_index", "index", "task_index", "source_timestamp"]


def load_jsonl(p):
    return [json.loads(line) for line in open(p)]


def ep_paths(root, i, chunks_size=1000):
    c = i // chunks_size
    return (f"{root}/data/chunk-{c:03d}/episode_{i:06d}.parquet",
            {cam: f"{root}/videos/chunk-{c:03d}/{cam}/episode_{i:06d}.mp4" for cam in CAMS})


def stats_of(table):
    out = {}
    for col in COLS:
        arr = table.column(col).to_pylist()
        x = np.asarray(arr, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        out[col] = {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
                    "std": x.std(0).tolist(), "count": [int(len(x))]}
    # keep integer columns integer-valued like the real file
    for col in ["frame_index", "episode_index", "index", "task_index"]:
        for k in ("min", "max"):
            out[col][k] = [int(v) for v in out[col][k]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--real-root", required=True)
    ap.add_argument("--sim-lerobot", required=True, help="dir holding sim_<set>/ converted datasets")
    ap.add_argument("--sim-raw", required=True, help="dir holding <set>/<task>/episode_* raw (or the scenario/object tree)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    tmp = a.out + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(f"{tmp}/meta")

    real_info = json.load(open(f"{a.real_root}/meta/info.json"))
    real_stats = {d["episode_index"]: d["stats"] for d in load_jsonl(f"{a.real_root}/meta/episodes_stats.jsonl")}
    real_len = {d["episode_index"]: d["length"] for d in load_jsonl(f"{a.real_root}/meta/episodes.jsonl")}
    schema = pq.read_schema(ep_paths(a.real_root, 0)[0])
    assert [f.name for f in schema] == COLS, [f.name for f in schema]

    # sim: every converted batch dataset <sim-lerobot>/<batch>/sim_<set>/ lists its episodes (index order) in pim_source.json
    import glob
    sim_index, sim_stats = {}, {}
    for f in sorted(glob.glob(f"{a.sim_lerobot}/*/sim_*/meta/pim_source.json")):
        src = json.load(open(f))
        root = os.path.dirname(os.path.dirname(f))
        conv = load_jsonl(f"{root}/meta/episodes.jsonl")
        assert len(conv) == len(src["episodes"]), (root, len(conv), len(src["episodes"]))
        st = {d["episode_index"]: d["stats"] for d in load_jsonl(f"{root}/meta/episodes_stats.jsonl")}
        for i, n in enumerate(src["episodes"]):
            assert (src["set"], n) not in sim_index, f"duplicate {n}"
            sim_index[(src["set"], n)] = (root, i)
            sim_stats[(src["set"], n)] = st[i]
    missing = [(e["set"], e["episode"]) for e in man["sim_episodes"] if (e["set"], e["episode"]) not in sim_index]
    assert not missing, f"{len(missing)} manifest episodes not converted, e.g. {missing[:3]}"

    man_paths = {(e["set"], e["episode"]): e["path"] for e in man["sim_episodes"] if e.get("path")}

    def raw_dir(s, n):
        if (s, n) in man_paths:
            return man_paths[(s, n)]
        for cand in (f"{a.sim_raw}/{s}/{TASK_DIR}/{n}", f"{a.sim_raw}/{SET_DIRS.get(s, s)}/{TASK_DIR}/{n}"):
            if os.path.isdir(cand):
                return cand
        raise FileNotFoundError(f"raw {s}/{n}")

    # output order: real prefix first (in the seeded order), then sim (by set, then name)
    items = [("real", r, None) for r in man["real_episode_indices"]]
    items += [("sim", e["set"], e["episode"]) for e in sorted(man["sim_episodes"], key=lambda e: (e["set"], e["episode"]))]
    prov, eps, ep_stats = [], [], []
    gidx = 0
    seen_real = {}
    for j, (origin, k, name) in enumerate(items):
        out_pq, out_vid = ep_paths(tmp, j)
        os.makedirs(os.path.dirname(out_pq), exist_ok=True)
        if origin == "real":
            src_pq, src_vid = ep_paths(a.real_root, k)
            t = pq.read_table(src_pq)
            assert t.num_rows == real_len[k]
            T = t.num_rows
            src_stats = real_stats[k]
            seen_real[k] = seen_real.get(k, 0) + 1
            p = {"origin": "real", "real_episode_index": k, "repeat": seen_real[k] - 1}
            cols = {c: t.column(c) for c in COLS}
        else:
            root, ci = sim_index[(k, name)]
            src_pq, src_vid = ep_paths(root, ci)
            d = pq.read_table(src_pq).to_pydict()
            rd = raw_dir(k, name)
            st = np.asarray(d["state"], np.float64)
            ac = np.asarray(d["actions"], np.float64)
            raw_state = np.concatenate([np.load(f"{rd}/left-joint_pos.npy").reshape(-1, 6),
                                        np.load(f"{rd}/left-gripper_pos.npy").reshape(-1, 1),
                                        np.load(f"{rd}/right-joint_pos.npy").reshape(-1, 6),
                                        np.load(f"{rd}/right-gripper_pos.npy").reshape(-1, 1)], 1)
            raw_act = np.concatenate([np.load(f"{rd}/action-left-pos.npy").reshape(-1, 7),
                                      np.load(f"{rd}/action-right-pos.npy").reshape(-1, 7)], 1)
            ts = np.load(f"{rd}/timestamp.npy").reshape(-1).astype(np.float64)
            T = len(st)
            assert T == len(raw_state) == len(ts), (name, T, len(raw_state), len(ts))
            assert np.abs(st - raw_state).max() < 1e-6 and np.abs(ac - raw_act).max() < 1e-6, f"value mismatch {name}"
            fi = np.arange(T, dtype=np.int64)
            cols = {"state": pa.array(st.astype(np.float32).tolist(), schema.field("state").type),
                    "actions": pa.array(ac.astype(np.float32).tolist(), schema.field("actions").type),
                    "timestamp": pa.array((fi / 30.0).astype(np.float32), pa.float32()),
                    "frame_index": pa.array(fi), "episode_index": pa.array(fi * 0), "index": pa.array(fi * 0),
                    "task_index": pa.array(fi * 0), "source_timestamp": pa.array(ts, pa.float64())}
            src_stats = sim_stats[(k, name)]
            p = {"origin": "sim", "set": k, "source_episode": name}
        cols["episode_index"] = pa.array(np.full(T, j, np.int64))
        cols["index"] = pa.array(np.arange(gidx, gidx + T, dtype=np.int64))
        cols["task_index"] = pa.array(np.zeros(T, np.int64))
        table = pa.Table.from_arrays([cols[c] for c in COLS], schema=schema)
        pq.write_table(table, out_pq)
        for cam in CAMS:
            os.makedirs(os.path.dirname(out_vid[cam]), exist_ok=True)
            shutil.copyfile(src_vid[cam], out_vid[cam])
        s = stats_of(table)
        for cam in CAMS:
            s[cam] = src_stats[cam]
        ep_stats.append({"episode_index": j, "stats": s})
        eps.append({"episode_index": j, "tasks": [TASK], "length": T})
        prov.append(dict(p, episode_index=j, frames=T, index_start=gidx))
        gidx += T

    n = len(items)
    info = dict(real_info)
    info.update(total_episodes=n, total_frames=gidx, total_videos=3 * n, total_chunks=(n + 999) // 1000,
                splits={"train": f"0:{n}"})
    json.dump(info, open(f"{tmp}/meta/info.json", "w"), indent=4)
    shutil.copyfile(f"{a.real_root}/meta/tasks.jsonl", f"{tmp}/meta/tasks.jsonl")
    with open(f"{tmp}/meta/episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in eps)
    with open(f"{tmp}/meta/episodes_stats.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in ep_stats)
    with open(f"{tmp}/meta/pim_provenance.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in prov)
    shutil.copyfile(a.manifest, f"{tmp}/meta/pim_manifest.json")
    sim_f = sum(p["frames"] for p in prov if p["origin"] == "sim")
    summ = {"episodes": n, "frames": gidx, "sim_frames": sim_f, "real_frames": gidx - sim_f,
            "sim_share": round(sim_f / gidx, 4), "manifest_sha256": hashlib.sha256(open(a.manifest, "rb").read()).hexdigest()}
    json.dump(summ, open(f"{tmp}/meta/pim_summary.json", "w"), indent=1)
    os.rename(tmp, a.out)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
