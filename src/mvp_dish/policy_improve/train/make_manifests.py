"""Build the frozen data manifests for the pim fine-tunes R0-R3 (half sim / half real by robot frames).

- Real: one seeded random ordering of the 90 episodes of Qianzhong-Chen/1013_delivery_variable_dish
  (LeRobot episode_index, lengths from meta/episodes.jsonl). Each run takes the shortest prefix of that
  ordering whose frames reach the run's sim frames, so R1 c R2 c R3 (nested). If the target exceeds all
  real frames, the ordering wraps around (episodes from the start of the ordering appear twice).
  R0 (real only) uses every real episode exactly once.
- Sim: every episode_* folder in each set's task folder (never _dev/, quarantine/, raw/), cross-checked
  against the set's episodes.jsonl (kept + written + verifier pass) and the npy lengths.

Usage:
  python make_manifests.py --sim-root <dir holding scenario/... and object/... sets> \
      --real-meta <lerobot real set>/meta --out <dir> [--seed 20261117]
"""
import argparse
import datetime
import hashlib
import json
import os
import random

import numpy as np

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
SETS = {
    "rs_vla_v1": "scenario/rs_vla_v1",
    "cap_085952_v2": "scenario/cap_085952_v2",
    "cap_091502_v2": "scenario/cap_091502_v2",
    "objrs_v1": "object/objrs_v1",
}
RUNS = {
    "r3_combined": ["rs_vla_v1", "cap_085952_v2", "cap_091502_v2", "objrs_v1"],
    "r0_real": [],
    "r1_scenario": ["rs_vla_v1", "cap_085952_v2", "cap_091502_v2"],
    "r2_object": ["objrs_v1"],
}
NPY = ["left-joint_pos.npy", "right-joint_pos.npy", "left-gripper_pos.npy", "right-gripper_pos.npy",
       "action-left-pos.npy", "action-right-pos.npy", "timestamp.npy"]
MP4 = ["top_camera-images-rgb.mp4", "left_camera-images-rgb.mp4", "right_camera-images-rgb.mp4"]


def load_set(root, rel):
    base = os.path.join(root, rel)
    if not os.path.isdir(base):  # flat layout on the cluster: <root>/<set name>/
        base = os.path.join(root, os.path.basename(rel))
    task = os.path.join(base, TASK)
    man = {}
    mf = os.path.join(base, "episodes.jsonl")
    if os.path.exists(mf):
        for line in open(mf):
            r = json.loads(line)
            man[r["episode"]] = r
    eps, problems = [], []
    if not os.path.isdir(task):
        return eps, ["no task folder"]
    for d in sorted(x for x in os.listdir(task) if x.startswith("episode_")):
        p = os.path.join(task, d)
        missing = [f for f in NPY + MP4 + ["metadata.json"] if not os.path.exists(os.path.join(p, f))]
        if missing:
            problems.append(f"{d}: missing {missing}")
            continue
        lens = {f: np.load(os.path.join(p, f), mmap_mode="r").shape[0] for f in NPY}
        if len(set(lens.values())) != 1:
            problems.append(f"{d}: npy lengths differ {lens}")
            continue
        r = man.get(d, {})
        ok = bool(r.get("kept")) and bool(r.get("written")) and r.get("verifier_status") == "pass"
        if not ok:
            problems.append(f"{d}: manifest row not kept/written/pass ({ {k: r.get(k) for k in ('kept', 'written', 'verifier_status')} })")
            continue
        md = json.load(open(os.path.join(p, "metadata.json")))
        code = (md.get("sim") or {}).get("code") or {}
        commit = code.get("git_commit") or code.get("git_commit_backfilled")
        if md.get("task_name") != "place the mixed dishes into the plastic bin":
            problems.append(f"{d}: task_name {md.get('task_name')!r}")
            continue
        eps.append({
            "episode": d, "frames": int(lens["timestamp.npy"]), "source": r.get("source"),
            "scene_id": r.get("scene_id"), "base_scene": r.get("base_scene"), "seed": r.get("seed"),
            "verifier_status": r.get("verifier_status"), "time_to_pass_s": r.get("time_to_pass_s"),
            "collect_commit": commit, "collect_dirty": code.get("git_dirty"),
            "metadata_sha256": hashlib.sha256(open(os.path.join(p, "metadata.json"), "rb").read()).hexdigest()[:16],
        })
    return eps, problems


def real_prefix(order, lengths, target):
    """Shortest prefix of the (wrapping) ordering whose frames reach target."""
    out, total, i = [], 0, 0
    while total < target:
        e = order[i % len(order)]
        out.append(e)
        total += lengths[e]
        i += 1
    return out, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", required=True)
    ap.add_argument("--real-meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--yamlab-commit", default=None, help="workstation yamlab HEAD at freeze (default: git lookup)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lengths = {}
    for line in open(os.path.join(a.real_meta, "episodes.jsonl")):
        r = json.loads(line)
        lengths[r["episode_index"]] = r["length"]
    eps_sha = hashlib.sha256(open(os.path.join(a.real_meta, "episodes.jsonl"), "rb").read()).hexdigest()
    real_total = sum(lengths.values())
    order = sorted(lengths)
    random.Random(a.seed).shuffle(order)
    json.dump({"repo_id": "Qianzhong-Chen/1013_delivery_variable_dish", "episodes_jsonl_sha256": eps_sha,
               "seed": a.seed, "rng": "python random.Random(seed).shuffle(sorted(episode_index))",
               "order": order, "lengths": {str(k): lengths[k] for k in order}, "total_frames": real_total},
              open(os.path.join(a.out, f"real_order_seed{a.seed}.json"), "w"), indent=1)

    sets, problems = {}, {}
    for name, rel in SETS.items():
        sets[name], problems[name] = load_set(a.sim_root, rel)

    import subprocess
    try:
        yamlab_commit = a.yamlab_commit or subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        yamlab_commit = None
    summary = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "seed": a.seed, "yamlab_commit": yamlab_commit,
               "real_total_frames": real_total, "real_total_h": round(real_total / 30 / 3600, 3),
               "sets": {k: {"episodes": len(v), "frames": sum(e["frames"] for e in v),
                            "hours": round(sum(e["frames"] for e in v) / 30 / 3600, 3),
                            "problems": problems[k]} for k, v in sets.items()},
               "runs": {}}
    for run, set_names in RUNS.items():
        sim = [dict(e, set=s) for s in set_names for e in sets[s]]
        sim_frames = sum(e["frames"] for e in sim)
        if run == "r0_real":
            real, real_frames = list(order), real_total
        else:
            real, real_frames = real_prefix(order, lengths, sim_frames)
        man = {"run": run, "seed": a.seed, "yamlab_commit": yamlab_commit, "created": summary["created"], "sim_sets": set_names, "sim_episodes": sim, "sim_frames": sim_frames,
               "real_episode_indices": real, "real_prefix_len": len(real), "real_frames": real_frames,
               "real_wraps": len(real) > len(order),
               "sim_share": round(sim_frames / max(1, sim_frames + real_frames), 4)}
        json.dump(man, open(os.path.join(a.out, f"manifest_{run}.json"), "w"), indent=1)
        summary["runs"][run] = {k: man[k] for k in ("sim_sets", "sim_frames", "real_prefix_len", "real_frames",
                                                    "real_wraps", "sim_share")}
        summary["runs"][run]["sim_episodes"] = len(sim)
        summary["runs"][run]["collect_commits"] = sorted({str(e.get("collect_commit"))[:7] for e in sim})
        summary["runs"][run]["sim_h"] = round(sim_frames / 108000, 3)
        summary["runs"][run]["real_h"] = round(real_frames / 108000, 3)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
