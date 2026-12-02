"""Freeze the object training manifest objrs_v2 (pim-object, 2026-11-17): the clean objrs_v1 episodes plus the
re-collected black-bin batch, every set scan_gate-passed.

    python3 make_objrs_v2_manifest.py --out <new json> \
        --set objrs_v1_full=<local objrs_v1 dir>:<its scan_gate report>:<dgx01 set dir> \
        --set objrs_v1_recollect=<local recollect dir>:<its scan_gate report>:<dgx01 set dir> [--exclude-file <ids.json>]

Each --set is <set name>=<local record dir>:<scan_gate.json>:<absolute dgx01 folder holding that set>; episode paths in
the manifest are <dgx01 set dir>/<task>/<episode>. An episode is listed only if its
exported folder exists, episodes.jsonl says kept + written + verifier pass, export_log's latest entry exported it, and
its set's scan_gate verdict is PASS with the episode not flagged. Refuses an existing --out. The sha256 of the written
file is printed (record it as the freeze id).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from collections import Counter

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
FPS = 30.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--exclude-file")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; manifests are frozen, write a new file")
    exclude = set(json.load(open(a.exclude_file))) if a.exclude_file else set()
    eps, sets = [], {}
    for spec in a.set:
        name, rest = spec.split("=", 1)
        rec, gate, dgx = rest.split(":", 2)
        g = json.load(open(gate))
        if g.get("verdict") != "PASS":
            sys.exit(f"{name}: scan_gate verdict {g.get('verdict')} ({gate})")
        flagged = {r.get("episode") for r in g.get("flagged", [])}
        rows = {}
        for line in open(os.path.join(rec, "episodes.jsonl")):
            r = json.loads(line)
            rows[r["episode"]] = r
        exported = {}
        for line in open(os.path.join(rec, "export_log.jsonl")):
            r = json.loads(line)
            exported[r["episode"]] = bool(r.get("exported"))
        task = os.path.join(rec, TASK)
        n_set = 0
        for d in sorted(x for x in os.listdir(task) if x.startswith("episode_")):
            r = rows.get(d)
            if d in exclude or d in flagged:
                continue
            if not (r and r.get("kept") and r.get("written") and r.get("verifier_status") == "pass" and exported.get(d)):
                sys.exit(f"{name}/{d}: exported folder without a kept+written+pass+exported manifest row")
            sim = json.load(open(os.path.join(task, d, "metadata.json")))["sim"]
            frames = int(r["frames"])
            eps.append({"set": name, "episode": d, "path": f"{dgx}/{TASK}/{d}", "scene_id": sim.get("scene_id"),
                        "scene_set": sim.get("scene_set"), "target": sim.get("target"), "bin": sim["scene"]["bin"]["asset_id"],
                        "bin_usd": os.path.basename(sim["scene"]["bin"]["usd"]),
                        "tier": "single" if len(sim["scene"]["objects"]) == 1 else "mixed",
                        "frames": frames, "seed": sim.get("seed"), "recorded_at": sim.get("recorded_at"),
                        "defect_tags": sim.get("defect_tags", []), "render_check": (sim.get("render_check") or {}).get("bin_guard")})
            n_set += 1
        sets[name] = {"dgx01_dir": dgx, "local_dir": rec, "scan_gate": gate, "scan_gate_episodes": g.get("episodes"), "listed": n_set}
    frames = sum(e["frames"] for e in eps)
    by_obj = Counter(e["target"] for e in eps)
    by_tier = Counter((e["target"], e["tier"]) for e in eps)
    man = {"name": "objrs_v2_train_manifest", "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "by": "pim-object", "what": "object RS training episodes: clean objrs_v1 (black-bin batch excluded) + re-collected "
           "yieldcheck/obj1_b0 with v2 bins and the first-frame guard; every set scan_gate PASS",
           "dgx01_dirs": "per_set[*].dgx01_dir; each episode's path is absolute on dgx01", "task": TASK, "fps": FPS,
           "episodes_total": len(eps), "frames_total": frames, "sim_hours": round(frames / FPS / 3600, 3),
           "per_object": {o: {"total": by_obj[o], "single": by_tier[(o, "single")], "mixed": by_tier[(o, "mixed")]} for o in sorted(by_obj)},
           "per_set": sets, "excluded_ids": sorted(exclude), "episodes": eps}
    with open(a.out, "x") as fh:
        json.dump(man, fh, indent=1)
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    print(json.dumps({"out": a.out, "sha256": sha, "episodes": len(eps), "frames": frames, "sim_hours": man["sim_hours"],
                      "per_set": {k: v["listed"] for k, v in sets.items()}}))
    for o, v in man["per_object"].items():
        print(f"  {o:22s} {v['total']:3d}  single {v['single']:3d}  mixed {v['mixed']:3d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
