"""Summarise a CaP run (record_drive run dir): verifier verdict per env, per-object checks, time-to-pass, and the
expert's phase log. CPU only.

    ~/miniforge3/envs/yam_lab/bin/python summarize_run.py <record_dir>/runs/<run_name> [--events] [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--events", action="store_true", help="print the expert phase log per env")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    logs = {}
    for f in sorted(glob.glob(str(args.run / "cap_debug" / "*.jsonl"))):
        batch_events = [json.loads(line) for line in open(f)]
        logs[f] = batch_events
    rows = []
    for batch in sorted(p for p in args.run.iterdir() if p.is_dir() and (p / "summary_result.json").exists()):
        scenes = json.loads((args.run / f"{batch.name}_scenes.json").read_text())["scenes"]
        for ep in sorted(batch.glob("episode_*")):
            i = int(ep.name.split("_")[1])
            res = json.loads((ep / "result.json").read_text())
            ver = res["verifier"]
            objs = {}
            for chk in ver.get("objects") or []:
                bad = {k: v.get("status") for k, v in (chk.get("checks") or {}).items() if v.get("status") != "pass"}
                orient = (chk.get("checks") or {}).get("functional_orientation", {}).get("note", "")
                objs[chk.get("asset")] = {"status": chk.get("status"), "not_pass": bad, "orient": orient}
            src = scenes[i].get("source") or {}
            rows.append({"batch": batch.name, "env": i, "scene": src.get("scene_id"),
                         "status": ver["status"], "finish": res["finish_reason"],
                         "elapsed_s": round(res["elapsed_sim_s"], 1), "objects": objs})
    for r in rows:
        print(f"{r['batch']} env {r['env']:2d} {r['scene']}: {r['status']:7s} {r['finish']:14s} t={r['elapsed_s']}s")
        for oid, o in r["objects"].items():
            print(f"      {oid}: {json.dumps(o)[:300]}")
    n_pass = sum(r["status"] == "pass" for r in rows)
    times = [r["elapsed_s"] for r in rows if r["status"] == "pass"]
    print(f"PASS {n_pass}/{len(rows)}; time-to-pass median {np.median(times) if times else None} "
          f"max {max(times) if times else None}")
    if args.events:
        for f, evs in logs.items():
            print("==", Path(f).name)
            for ev in evs:
                if ev.get("event") in ("fk_err_max_mm", "reset"):
                    continue
                print("  ", {k: v for k, v in ev.items() if k != "tb"})
                if "tb" in ev:
                    print(ev["tb"])
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
