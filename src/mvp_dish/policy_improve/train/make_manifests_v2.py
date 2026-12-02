"""v2 run manifests from an explicit episode spec (no folder scans): only the episodes the producers froze
(scan_gate-passed) are used. Same real ordering and nested-prefix rule as v1 (seed 20261117).

spec JSON:
  {"tag": "v2_withcap", "seed": 20261117,
   "provenance": {...free-form: source manifest paths + sha256...},
   "sets": {"<set name>": {"episodes": ["episode_<uuid>", ...]}            (under <sim-root>/<set>/<task>/)
                          or {"paths": ["/abs/.../<task>/episode_<uuid>", ...]}, ...},   (absolute, any root)
   "runs": {"r1_scenario": ["<set>", ...], "r3_combined": [...], "r2_object": [...]}}
  A run can also be {"sets": [...], "balance": [[sets], [sets]]} (repeat the smaller group to equal frames) or
  {"sets": [...], "real": "all"} (every real episode once, no prefix matching; mix set later by sampling weights).

Every listed episode must exist under <sim-root>/<set>/place_the_mixed_dishes_into_the_plastic_bin/ (flat dgx01
layout) with all 7 npy + 3 mp4 + metadata.json, equal npy lengths, the exact task string, and a kept/written/pass
row in that set's episodes.jsonl. Paths under superseded*/quarantine/_dev/raw are refused. Any problem -> exit 1.
  python make_manifests_v2.py --spec spec.json --sim-root <dir> --real-meta <real lerobot>/meta --out <dir>
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import subprocess
import sys

import numpy as np

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
NPY = ["left-joint_pos.npy", "right-joint_pos.npy", "left-gripper_pos.npy", "right-gripper_pos.npy",
       "action-left-pos.npy", "action-right-pos.npy", "timestamp.npy"]
MP4 = ["top_camera-images-rgb.mp4", "left_camera-images-rgb.mp4", "right_camera-images-rgb.mp4"]
BAD_PARTS = ("superseded", "quarantine", "/_dev/", "/raw/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--sim-root", required=True)
    ap.add_argument("--real-meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yamlab-commit", default=None)
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    seed = spec.get("seed", 20261117)
    os.makedirs(a.out, exist_ok=True)
    spec_sha = hashlib.sha256(open(a.spec, "rb").read()).hexdigest()

    lengths = {}
    for line in open(os.path.join(a.real_meta, "episodes.jsonl")):
        r = json.loads(line)
        lengths[r["episode_index"]] = r["length"]
    real_total = sum(lengths.values())
    order = sorted(lengths)
    random.Random(seed).shuffle(order)
    json.dump({"repo_id": "Qianzhong-Chen/1013_delivery_variable_dish", "seed": seed,
               "rng": "python random.Random(seed).shuffle(sorted(episode_index))", "order": order,
               "lengths": {str(k): lengths[k] for k in order}, "total_frames": real_total},
              open(os.path.join(a.out, f"real_order_seed{seed}.json"), "w"), indent=1)

    problems, sets = [], {}
    rows_cache = {}

    def rows_for(base):
        # per-episode recorder rows: <set>/episodes.jsonl, or <set>/record/episodes.jsonl (alphanist collections)
        if base not in rows_cache:
            rows_cache[base] = {}
            for mf in (os.path.join(base, "episodes.jsonl"), os.path.join(base, "record", "episodes.jsonl")):
                if os.path.exists(mf):
                    for line in open(mf):
                        r = json.loads(line)
                        rows_cache[base].setdefault(r["episode"], r)
        return rows_cache[base]

    for s, sd in spec["sets"].items():
        if "paths" in sd:
            items = [(os.path.basename(x.rstrip("/")), x.rstrip("/")) for x in sd["paths"]]
        else:
            items = [(n, os.path.join(a.sim_root, s, TASK, n)) for n in sd["episodes"]]
        sd["episodes"] = [n for n, _ in items]
        eps = []
        for n, p in items:
            if os.path.basename(os.path.dirname(p)) != TASK:
                problems.append(f"{s}/{n}: path {p} is not <set>/{TASK}/<episode>")
                continue
            rows = rows_for(os.path.dirname(os.path.dirname(p)))
            real = os.path.realpath(p)
            if any(b in real for b in BAD_PARTS):
                problems.append(f"{s}/{n}: path {real} is superseded/quarantine/_dev/raw")
                continue
            missing = [f for f in NPY + MP4 + ["metadata.json"] if not os.path.exists(os.path.join(p, f))]
            if missing:
                problems.append(f"{s}/{n}: missing {missing}")
                continue
            lens = {f: np.load(os.path.join(p, f), mmap_mode="r").shape[0] for f in NPY}
            if len(set(lens.values())) != 1:
                problems.append(f"{s}/{n}: npy lengths differ {lens}")
                continue
            r = rows.get(n)
            if not r:  # fall back to the episode's own recorder metadata (kept + verifier pass)
                sim_md = (json.load(open(os.path.join(p, "metadata.json"))).get("sim") or {})
                if sim_md.get("kept") and sim_md.get("verifier_status") == "pass":
                    r = dict(sim_md, written=True)
            if not r or not (r.get("kept") and r.get("written", True) and r.get("verifier_status") == "pass"):
                problems.append(f"{s}/{n}: episodes.jsonl row missing or not kept/written/pass")
                continue
            md = json.load(open(os.path.join(p, "metadata.json")))
            if md.get("task_name") != "place the mixed dishes into the plastic bin":
                problems.append(f"{s}/{n}: task_name {md.get('task_name')!r}")
                continue
            code = (md.get("sim") or {}).get("code") or {}
            eps.append({"episode": n, "path": p, "frames": int(lens["timestamp.npy"]), "source": r.get("source"),
                        "scene_id": r.get("scene_id"), "base_scene": r.get("base_scene"), "seed": r.get("seed"),
                        "verifier_status": r.get("verifier_status"), "time_to_pass_s": r.get("time_to_pass_s"),
                        "collect_commit": code.get("git_commit") or code.get("git_commit_backfilled"),
                        "gate": {k: v for k, v in r.items() if any(t in k.lower() for t in ("scan", "black", "gate", "bin_colour", "bin_color"))},
                        "metadata_sha256": hashlib.sha256(open(os.path.join(p, "metadata.json"), "rb").read()).hexdigest()[:16]})
        if len(eps) != len(sd["episodes"]) or len(set(sd["episodes"])) != len(sd["episodes"]):
            problems.append(f"{s}: {len(eps)} usable of {len(sd['episodes'])} listed (or duplicates)")
        sets[s] = eps
    if problems:
        print("\n".join(problems[:50]), file=sys.stderr)
        sys.exit(f"{len(problems)} problems; no manifests written")

    try:
        ycommit = a.yamlab_commit or subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        ycommit = None
    created = datetime.datetime.now().isoformat(timespec="seconds")
    summary = {"created": created, "tag": spec.get("tag"), "spec_sha256": spec_sha, "provenance": spec.get("provenance"),
               "seed": seed, "yamlab_commit": ycommit, "real_total_frames": real_total,
               "real_total_h": round(real_total / 108000, 3),
               "sets": {k: {"episodes": len(v), "frames": sum(e["frames"] for e in v), "hours": round(sum(e["frames"] for e in v) / 108000, 3)} for k, v in sets.items()},
               "runs": {}}
    for run, rdef in spec["runs"].items():
        # rdef: [sets] or {"sets": [...], "balance": [[group A sets], [group B sets]]}. With "balance", the smaller
        # group's episodes are repeated (whole episodes, seeded order, wrapping) until its frames reach the larger
        # group's, so the groups get equal robot time (e.g. 1/4 RS + 1/4 expert + 1/2 real).
        set_names = rdef["sets"] if isinstance(rdef, dict) else rdef
        sim = [dict(e, set=s) for s in set_names for e in sets[s]]
        balance_info = None
        if isinstance(rdef, dict) and rdef.get("balance"):
            ga, gb = ([dict(e, set=s) for s in grp for e in sets[s]] for grp in rdef["balance"])
            fa, fb = sum(e["frames"] for e in ga), sum(e["frames"] for e in gb)
            small, big_frames = (ga, fb) if fa < fb else (gb, fa)
            order_s = list(range(len(small)))
            random.Random(seed + 1).shuffle(order_s)
            extra, tot, i = [], sum(e["frames"] for e in small), 0
            while tot < big_frames:
                e = dict(small[order_s[i % len(order_s)]], repeat=1 + i // len(order_s))
                extra.append(e)
                tot += e["frames"]
                i += 1
            sim = sim + extra
            balance_info = {"group_a_sets": rdef["balance"][0], "group_b_sets": rdef["balance"][1],
                            "group_a_frames": fa, "group_b_frames": fb, "repeated_episodes": len(extra),
                            "balanced_frames_each": max(fa, fb), "repeated_group": "a" if fa < fb else "b"}
        sim_frames = sum(e["frames"] for e in sim)
        # "real": "all": every real episode once (round 3, 2026-11-20: unique episodes, mix by sampling weights)
        all_real = isinstance(rdef, dict) and rdef.get("real") == "all"
        real, total, i = (list(order), real_total, 0) if all_real else ([], 0, 0)
        while not all_real and total < sim_frames:
            e = order[i % len(order)]
            real.append(e)
            total += lengths[e]
            i += 1
        man = {"run": run, "tag": spec.get("tag"), "seed": seed, "yamlab_commit": ycommit, "created": created,
               "spec_sha256": spec_sha, "sim_sets": set_names, "balance": balance_info, "sim_episodes": sim, "sim_frames": sim_frames,
               "real_episode_indices": real, "real_prefix_len": len(real), "real_frames": total,
               "real_wraps": len(real) > len(order), "sim_share": round(sim_frames / max(1, sim_frames + total), 4)}
        json.dump(man, open(os.path.join(a.out, f"manifest_{run}.json"), "w"), indent=1)
        summary["runs"][run] = {"sim_sets": set_names, "sim_episodes": len(sim), "sim_frames": sim_frames,
                                "sim_h": round(sim_frames / 108000, 3), "real_prefix_len": len(real), "real_frames": total,
                                "real_h": round(total / 108000, 3), "real_wraps": man["real_wraps"],
                                "real_repeats": max(0, len(real) - len(order)), "sim_share": man["sim_share"],
                                "balance": balance_info}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary["runs"], indent=1))


if __name__ == "__main__":
    main()
