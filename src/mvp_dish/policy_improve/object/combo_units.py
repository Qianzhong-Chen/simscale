"""Work units and tallies for a combo RS collection spread over several hosts (pim-object, 2026-11-18).

    python3 combo_units.py split <scene_set_dir> <plan_dir> [--unit-size 42]
        Splits the set's scenes (make_combo_scenes order: dish counts in turn, bins alternating per count cycle) into
        units of --unit-size scenes, each with the same number of scenes per dish count and per bin, written as
        <plan_dir>/queue/unit_NN.txt (one scene id per line) plus <plan_dir>/units.json. Refuses an existing queue.

    python3 combo_units.py tally <record_dir> --run <run_name> [--scan <scan_gate.json>]
        One JSON line for the rollouts of runs/<run_name> in <record_dir>: rollouts, verifier passes, exported
        episodes, scan-flagged episodes, and the scan-gated kept sim seconds (exported and not flagged), total and by
        dish count (scene id prefix combo<n>). No third-party imports (runs on any host's python3).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
FPS = 30.0


def split(set_dir: str, plan_dir: str, unit_size: int) -> int:
    queue = os.path.join(plan_dir, "queue")
    if os.path.exists(queue):
        sys.exit(f"{queue} exists")
    index = json.load(open(os.path.join(set_dir, "index.json")))
    cells = defaultdict(list)  # (n, bin) -> scene ids in seed order
    for sid, v in sorted(index.items(), key=lambda kv: kv[1]["seed"]):
        cells[(v["n_dishes"], v["bin"])].append(sid)
    n_cells = len(cells)
    if unit_size % n_cells:
        sys.exit(f"--unit-size {unit_size} is not a multiple of the {n_cells} (dish count, bin) cells")
    per = unit_size // n_cells
    n_units = min(len(v) for v in cells.values()) // per
    units = {}
    for u in range(n_units):
        units[f"unit_{u:02d}"] = [sid for key in sorted(cells) for sid in cells[key][u * per:(u + 1) * per]]
    left = sorted(set(index) - {s for ids in units.values() for s in ids})
    os.makedirs(queue)
    for name, ids in units.items():
        with open(os.path.join(queue, f"{name}.txt"), "x") as fh:
            fh.write("\n".join(ids) + "\n")
    with open(os.path.join(plan_dir, "units.json"), "x") as fh:
        json.dump({"scene_set": os.path.abspath(set_dir), "unit_size": unit_size, "per_cell": per,
                   "cells": [list(k) for k in sorted(cells)], "units": units, "not_in_units": left}, fh, indent=1)
    print(json.dumps({"units": len(units), "unit_size": unit_size, "per_cell": per, "not_in_units": len(left)}))
    return 0


def tally(rec: str, run: str, scan: str | None) -> int:
    flagged = set()
    if scan and os.path.exists(scan):
        flagged = {r.get("episode") for r in json.load(open(scan)).get("flagged", [])}
    rows = []
    for line in open(os.path.join(rec, "episodes.jsonl")):
        r = json.loads(line)
        if f"/runs/{run}/" in (r.get("batch_dir") or "") + "/":
            rows.append(r)
    task = os.path.join(rec, TASK)
    out = {"record_dir": rec, "run": run, "rollouts": len(rows), "passes": 0, "exported": 0, "scan_flagged": 0,
           "kept_s": 0.0, "by_n": {}}
    for r in rows:
        n = r["scene_id"].split("__")[0].replace("combo", "")
        b = out["by_n"].setdefault(n, {"rollouts": 0, "passes": 0, "kept": 0, "kept_s": 0.0})
        b["rollouts"] += 1
        if r.get("verifier_status") == "pass":
            out["passes"] += 1
            b["passes"] += 1
        if not os.path.isdir(os.path.join(task, r["episode"])):
            continue
        out["exported"] += 1
        if r["episode"] in flagged:
            out["scan_flagged"] += 1
            continue
        s = (r.get("frames") or 0) / FPS
        out["kept_s"] += s
        b["kept"] += 1
        b["kept_s"] += s
    out["kept_s"] = round(out["kept_s"], 1)
    for b in out["by_n"].values():
        b["kept_s"] = round(b["kept_s"], 1)
    print(json.dumps(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("set_dir")
    s.add_argument("plan_dir")
    s.add_argument("--unit-size", type=int, default=42)
    t = sub.add_parser("tally")
    t.add_argument("record_dir")
    t.add_argument("--run", required=True)
    t.add_argument("--scan")
    a = ap.parse_args()
    if a.cmd == "split":
        return split(a.set_dir, a.plan_dir, a.unit_size)
    return tally(a.record_dir, a.run, a.scan)


if __name__ == "__main__":
    sys.exit(main())
