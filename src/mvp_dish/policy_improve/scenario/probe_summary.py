"""Summarise a pim-scenario probe run: per-target yield, numeric reproduction proxy, time-to-pass.

Yield (what the probe can apply without per-tick logs; the D4 drop/regrasp/tilt/clamp filters need the recorder):
  verifier pass, no rim_resting / wall_penetration flag, time-to-pass <= 30 s x (objects the policy must move),
  pre-placed objects moved <= 2 cm.
Numeric reproduction proxy (frame review confirms it):
  091502: a far-corner cup (orange_cup, green_cup) ends outside the bin having moved < 2 cm ("never attempted").
  083755: tumbler not in the bin at the end, or knocked over (tilt > 45 deg at the end) -- misses that recover
          are only visible on frames.
    ~/miniforge3/envs/yam_lab/bin/python probe_summary.py <probe run dir>/<set_name> [...]
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

CAP_PER_OBJECT_S = 30.0
PRE_MOVE_M = 0.02
FAR_CUPS = {"orange_cup", "green_cup"}


def tilt_deg(q_wxyz) -> float:
    w, x, y, z = q_wxyz
    up_z = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))


def summarise(run: Path) -> dict:
    rows = []
    for batch in sorted(p for p in run.iterdir() if p.is_dir() and (p / "summary_result.json").exists()):
        scenes = json.loads((run / f"{batch.name}_scenes.json").read_text())["scenes"]
        for i, sc in enumerate(scenes):
            ep = batch / f"episode_{i:02d}"
            if not (ep / "result.json").exists():
                continue
            r = json.loads((ep / "result.json").read_text())
            ver = r["verifier"]
            pre = {o["asset_id"] for o in sc["objects"] if "pim_prestate" in o}
            n_move = len(sc["objects"]) - len(pre)
            init, fin = r["initial_xyz_w_m"], r["final_xyz_w_m"]
            moved = [math.dist(a[:2], b[:2]) for a, b in zip(init, fin)]
            flags = set()
            for o in ver.get("objects", []):
                for c in o.get("checks", {}).values():
                    if isinstance(c, dict) and c.get("note"):
                        flags.add(c["note"])
            evid = json.loads((ep / "evidence.json").read_text()) if (ep / "evidence.json").exists() else {}
            passed = ver["status"] == "pass"
            ttp = r["elapsed_sim_s"] if passed else None
            pre_ok = all(moved[j] <= PRE_MOVE_M for j, o in enumerate(sc["objects"]) if o["asset_id"] in pre)
            kept = (passed and not ({"rim_resting", "wall_penetration"} & flags)
                    and ttp <= CAP_PER_OBJECT_S * n_move and pre_ok)
            never = [o["asset_id"] for j, o in enumerate(sc["objects"])
                     if o["asset_id"] in FAR_CUPS and moved[j] < 0.02]
            per_obj = {o.get("asset"): o.get("status") for o in ver.get("objects", [])}
            rows.append({"scene": sc["source"]["pim_scenario"]["base_scene"], "name": ep.as_posix(),
                         "seed": sc["source"]["pim_scenario"]["seed"], "status": ver["status"], "ttp": ttp,
                         "kept": kept, "pre_ok": pre_ok, "far_cup_never_moved": never, "per_object": per_obj,
                         "flags": sorted(flags), "finish": r["finish_reason"]})
    out = {}
    for scene in sorted({x["scene"] for x in rows}):
        rs = [x for x in rows if x["scene"] == scene]
        n = len(rs)
        ttps = [x["ttp"] for x in rs if x["ttp"] is not None]
        rep = sum(bool(x["far_cup_never_moved"]) for x in rs) if "091502" in scene else \
            sum(x["status"] != "pass" for x in rs)
        out[scene] = {"n": n, "pass": sum(x["status"] == "pass" for x in rs), "kept": sum(x["kept"] for x in rs),
                      "yield": round(sum(x["kept"] for x in rs) / n, 3) if n else None,
                      "repro_numeric": rep, "pre_moved": sum(not x["pre_ok"] for x in rs),
                      "ttp_median_s": round(statistics.median(ttps), 1) if ttps else None,
                      "ttp_all": sorted(round(t, 1) for t in ttps)}
    return {"run": str(run), "per_scene": out, "rows": rows}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        res = summarise(Path(arg))
        (Path(arg) / "probe_summary.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["per_scene"], indent=1))
