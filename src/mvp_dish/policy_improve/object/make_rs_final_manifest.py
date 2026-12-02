"""Final rejection-sampling (RS) training manifest (pim-object, 2026-11-19): VLA RS episodes only, no CaP / expert.

    python3 make_rs_final_manifest.py --out <new json> --f7 <F7_episodes_manifest_v4.json> \
        --objrs <objrs_v2_train_manifest.json> --combo <record dir>[:<scan_gate.json>] [--combo ...]

Sources:
  f7_rs_vla   the F7 (real-fail scene) manifest's episodes with source RS (its CaP episodes are left out);
  objrs_v2    every episode of the frozen object RS manifest, mapped from its dgx01 paths to the us05 record dirs
              (per_set[*].local_dir) and checked to exist there;
  rs_combo_v1 every episode of the given combo record dirs that is kept + written + verifier pass, exported by the
              latest export_log entry (validator v3.1), not flagged by that dir's scan_gate report (verdict must be
              PASS or FAIL-with-flags; the flagged ones are dropped), with metadata validator v3.1.
Every path is an absolute /nfs_us_2 path (NFS). Robot hours = frames / 30 / 3600. For each source: path(s), episode
count, frames, robot hours; rs_combo_v1 also by dish count and per dish (appearances in kept episodes).
`spec_sets` holds {set: {"paths": [...]}} for train/make_manifests_v2.py. Refuses an existing --out; prints the sha256.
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


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def hours(frames: int) -> float:
    return round(frames / FPS / 3600, 4)


def f7_rs(path: str) -> dict:
    m = json.load(open(path))
    eps = [e for sc in m["scenes"].values() for e in sc["episodes"] if e.get("source") == "RS"]
    bad = [e["path"] for e in eps if not (e.get("verifier") == "pass" and e.get("validator_v3_1_ok") and os.path.isdir(e["path"]))]
    if bad:
        sys.exit(f"f7: {len(bad)} RS episodes fail verifier/validator/exists, e.g. {bad[:2]}")
    frames = sum(int(e["frames"]) for e in eps)
    return {"from": path, "from_sha256": sha(path), "rule": "F7 manifest v4 episodes with source RS (CaP excluded)",
            "sets": sorted({e["set"] for e in eps}), "episodes": len(eps), "frames": frames, "robot_hours": hours(frames),
            "per_scene": dict(sorted(Counter(e["scene_id"].split("__")[0] for e in eps).items())),
            "paths": [e["path"] for e in eps]}


def objrs(path: str) -> dict:
    m = json.load(open(path))
    local = {name: s["local_dir"] for name, s in m["per_set"].items()}
    paths, frames, missing = [], 0, []
    for e in m["episodes"]:
        p = os.path.join(local[e["set"]], TASK, e["episode"])
        (paths if os.path.isdir(p) else missing).append(p)
        frames += int(e["frames"])
    if missing:
        sys.exit(f"objrs: {len(missing)} episodes missing on us05, e.g. {missing[:2]}")
    return {"from": path, "from_sha256": sha(path), "rule": "frozen objrs_v2 manifest, all episodes (us05 copies)",
            "sets": {n: {"us05_dir": d, "dgx01_dir": m["per_set"][n]["dgx01_dir"], "listed": m["per_set"][n]["listed"]}
                     for n, d in local.items()},
            "episodes": len(paths), "frames": frames, "robot_hours": hours(frames),
            "per_object": {o: v["total"] for o, v in m["per_object"].items()}, "paths": paths}


def combo(specs: list[str]) -> dict:
    paths, frames, by_n, per_dish, dirs, validators = [], 0, {}, Counter(), [], Counter()
    for spec in specs:
        rec, _, gate = spec.partition(":")
        gate = gate or os.path.join(rec, "scan_gate_final.json")
        g = json.load(open(gate))
        if g.get("verdict") not in ("PASS", "FAIL"):
            sys.exit(f"{rec}: scan_gate verdict {g.get('verdict')} ({gate})")
        if g.get("errors"):
            sys.exit(f"{rec}: scan_gate errors {g['errors']}")
        flagged = {r.get("episode") for r in g.get("flagged", [])}
        exported = {}
        for line in open(os.path.join(rec, "export_log.jsonl")):
            r = json.loads(line)
            exported[r["episode"]] = bool(r.get("exported"))
        n_dir, f_dir = 0, 0
        for line in open(os.path.join(rec, "episodes.jsonl")):
            r = json.loads(line)
            d = os.path.join(rec, TASK, r["episode"])
            if not (r.get("kept") and r.get("written") and r.get("verifier_status") == "pass"
                    and exported.get(r["episode"]) and os.path.isdir(d)) or r["episode"] in flagged:
                continue
            sim = json.load(open(os.path.join(d, "metadata.json")))["sim"]
            v = sim.get("validator") or {}
            ver = v.get("version") if isinstance(v, dict) else v
            validators[ver] += 1
            if ver != "v3.1":
                sys.exit(f"{d}: validator {ver}, not v3.1")
            n = str(len(sim["scene"]["objects"]))
            fr = int(r["frames"])
            b = by_n.setdefault(n, {"episodes": 0, "frames": 0})
            b["episodes"] += 1
            b["frames"] += fr
            per_dish.update(o["asset_id"] for o in sim["scene"]["objects"])
            paths.append(d)
            frames += fr
            n_dir += 1
            f_dir += fr
        dirs.append({"record_dir": rec, "scan_gate": gate, "scan_gate_verdict": g["verdict"],
                     "scan_gate_flagged": len(flagged), "episodes": n_dir, "robot_hours": hours(f_dir)})
    for b in by_n.values():
        b["robot_hours"] = hours(b["frames"])
    return {"rule": "kept + written + verifier pass, exported (validator v3.1), not scan_gate-flagged",
            "record_dirs": dirs, "episodes": len(paths), "frames": frames, "robot_hours": hours(frames),
            "by_n_dishes": dict(sorted(by_n.items())), "per_dish_appearances": dict(sorted(per_dish.items())),
            "validators": dict(validators), "paths": paths}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--f7", required=True)
    ap.add_argument("--objrs", required=True)
    ap.add_argument("--combo", action="append", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; manifests are frozen, write a new file")
    src = {"f7_rs_vla": f7_rs(a.f7), "objrs_v2": objrs(a.objrs), "rs_combo_v1": combo(a.combo)}
    allp = [p for s in src.values() for p in s["paths"]]
    if len(allp) != len(set(allp)):
        sys.exit("duplicate episode paths across sources")
    if any(not p.startswith("/nfs_") for p in allp):
        sys.exit("non-NFS path in manifest")
    frames = sum(s["frames"] for s in src.values())
    man = {"name": "rs_final_manifest", "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "by": "pim-object", "what": "final rejection-sampling training set: VLA RS episodes only (no CaP, no expert)",
           "policy": "pi05 10k (delivery_variable_dish_full_30k/10000), verifier pass", "task": TASK, "fps": FPS,
           "format": f"<set>/{TASK}/episode_<uuid>/ (1013 real-demo raw layout)",
           "totals": {"episodes": len(allp), "frames": frames, "robot_hours": hours(frames),
                      "by_source": {k: {"episodes": s["episodes"], "robot_hours": s["robot_hours"]} for k, s in src.items()}},
           "sources": src,
           "spec_sets": {k: {"paths": s["paths"]} for k, s in src.items()}}
    with open(a.out, "x") as fh:
        json.dump(man, fh, indent=1)
    print(json.dumps({"out": a.out, "sha256": sha(a.out), **man["totals"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
