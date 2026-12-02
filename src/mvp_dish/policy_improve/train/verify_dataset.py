"""Verify a merged pim run dataset against its sources (CPU, read-only).

Checks: info totals; contiguous episode_index/index; timestamp == frame_index/30; real episodes byte-equal in
state/actions/source_timestamp to the real training copy; sim episodes equal to the raw npy; every video
has as many frames (ffprobe packet count) as parquet rows and is 224x224; one task string.
"""
import argparse
import json
import subprocess

import numpy as np
import pyarrow.parquet as pq

CAMS = ["left_camera-images-rgb", "right_camera-images-rgb", "top_camera-images-rgb"]
TASK_DIR = "place_the_mixed_dishes_into_the_plastic_bin"


def pqp(root, i):
    return f"{root}/data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet"


def vid(root, i, cam):
    return f"{root}/videos/chunk-{i // 1000:03d}/{cam}/episode_{i:06d}.mp4"


def probe(p):
    o = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                 "stream=nb_read_packets,width,height", "-of", "csv=p=0", p], text=True).strip()
    w, h, n = o.split(",")
    return int(w), int(h), int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--real-root", required=True)
    ap.add_argument("--sim-raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    info = json.load(open(f"{a.root}/meta/info.json"))
    prov = [json.loads(line) for line in open(f"{a.root}/meta/pim_provenance.jsonl")]
    tasks = open(f"{a.root}/meta/tasks.jsonl").read().strip().splitlines()
    mp = {}
    try:
        mp = {(e["set"], e["episode"]): e["path"] for e in json.load(open(f"{a.root}/meta/pim_manifest.json"))["sim_episodes"] if e.get("path")}
    except FileNotFoundError:
        pass
    errs, g = [], 0
    for p in prov:
        j = p["episode_index"]
        t = pq.read_table(pqp(a.root, j)).to_pydict()
        T = len(t["frame_index"])
        if T != p["frames"]:
            errs.append(f"{j}: rows {T} != {p['frames']}")
        if t["episode_index"] != [j] * T or t["index"] != list(range(g, g + T)) or t["frame_index"] != list(range(T)):
            errs.append(f"{j}: index columns")
        if np.abs(np.asarray(t["timestamp"]) - np.arange(T) / 30).max() > 1e-4:
            errs.append(f"{j}: timestamp")
        if p["origin"] == "real":
            s = pq.read_table(pqp(a.real_root, p["real_episode_index"])).to_pydict()
            for c in ("state", "actions", "source_timestamp", "timestamp", "frame_index"):
                if s[c] != t[c]:
                    errs.append(f"{j}: real column {c} differs")
        else:
            rd = mp.get((p["set"], p["source_episode"])) or f"{a.sim_raw}/{p['set']}/{TASK_DIR}/{p['source_episode']}"
            raw = np.concatenate([np.load(f"{rd}/left-joint_pos.npy").reshape(-1, 6), np.load(f"{rd}/left-gripper_pos.npy").reshape(-1, 1),
                                  np.load(f"{rd}/right-joint_pos.npy").reshape(-1, 6), np.load(f"{rd}/right-gripper_pos.npy").reshape(-1, 1)], 1)
            if np.abs(np.asarray(t["state"]) - raw.astype(np.float32)).max() > 1e-6:
                errs.append(f"{j}: sim state != raw")
        for cam in CAMS:
            w, h, n = probe(vid(a.root, j, cam))
            if (w, h, n) != (224, 224, T):
                errs.append(f"{j}: {cam} {w}x{h} {n} frames vs {T} rows")
        g += T
    if info["total_frames"] != g or info["total_episodes"] != len(prov):
        errs.append("info totals")
    if len(tasks) != 1 or "place the mixed dishes into the plastic bin" not in tasks[0]:
        errs.append("tasks.jsonl")
    res = {"root": a.root, "episodes": len(prov), "frames": g, "errors": errs[:50], "n_errors": len(errs), "pass": not errs}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("episodes", "frames", "n_errors", "pass")}), errs[:5])


if __name__ == "__main__":
    main()
