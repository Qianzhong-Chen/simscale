"""Per-object RS yield from an object-scene run (pim-object, planning phase).

Reads a run made by eval_matched.py on a make_object_scenes.py set (`<run>/<batch>_scenes.json` gives the env
order; `<batch>/episode_XX/{result,evidence}.json` the outcome) and writes `<run>/yield.json` + prints a table:
per target x bin: n, pass, unknown, Wilson 95% CI of the pass rate, median sim seconds to pass, how often the
target never moved (no grasp), and which verifier checks failed. Also pass rate by reach and by side.

    python3 analyze_yield.py /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/smoke/<run>/yield [out.json]
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rollouts(run: Path) -> list[dict]:
    rows = []
    for scenes_file in sorted(run.glob("*_scenes.json")):
        batch = scenes_file.name.removesuffix("_scenes.json")
        scenes = json.loads(scenes_file.read_text())["scenes"]
        for i, scene in enumerate(scenes):
            ep = run / batch / f"episode_{i:02d}"
            res_p, ev_p = ep / "result.json", ep / "evidence.json"
            src = scene["source"]
            t, b = scene["objects"][0], scene["bin"]
            reach = src.get("target_reach_m")
            if reach is None:  # matched scenes: compute from the arm bases (left/right, sim env-local)
                reach = min(math.dist(t["position_m"][:2], base) for base in ((0.2525, 0.305), (0.2525, -0.305)))
            row = {"batch": batch, "episode": i, "scene": src.get("scene_id") or src.get("episode_id"),
                   "target": src.get("target") or t["asset_id"], "bin": src.get("bin") or b["asset_id"],
                   "seed": src.get("seed"), "reach_m": round(reach, 3), "n_objects": len(scene["objects"]),
                   "status": "missing"}
            dy = t["position_m"][1] - b["position_m"][1]
            row["target_vs_bin"] = "left_of_bin" if dy > 0 else "right_of_bin"
            row["target_bin_dist_m"] = round(math.dist(t["position_m"][:2], b["position_m"][:2]), 3)
            if res_p.exists():
                res = json.loads(res_p.read_text())
                v = res["verifier"]
                row["status"] = v["status"]
                row["finish_reason"] = res.get("finish_reason")
                row["sim_s"] = res.get("elapsed_sim_s")
                obj = v["objects"][0]
                row["failed_checks"] = sorted(k for k, c in obj["checks"].items() if c["status"] != "pass")
                i0, f0 = res["initial_xyz_w_m"][0], res["final_xyz_w_m"][0]
                row["moved_m"] = round(math.dist(i0, f0), 3)
                row["final_dz_m"] = round(f0[2] - i0[2], 3)
            if ev_p.exists():
                ev = json.loads(ev_p.read_text()).get("object_0", {})
                row["centre_bin_frame_m"] = ev.get("centre_bin_frame_m")
                row["flags"] = ev.get("containment_flags")
            rows.append(row)
    return rows


def main() -> None:
    run = Path(sys.argv[1])
    rows = rollouts(run)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["target"], r["bin"])].append(r)
    table = []
    print(f"{'target':20s} {'bin':10s} n pass unk  rate  CI95        med_s  never_moved  failed_checks")
    for (target, bin_id), rs in sorted(cells.items()):
        n = len(rs)
        k = sum(r["status"] == "pass" for r in rs)
        unk = sum(r["status"] == "unknown" for r in rs)
        lo, hi = wilson(k, n)
        ts = sorted(r["sim_s"] for r in rs if r["status"] == "pass" and r.get("sim_s") is not None)
        med = ts[len(ts) // 2] if ts else None
        never = sum(r.get("moved_m", 1) < 0.01 for r in rs)
        fc = Counter(c for r in rs if r["status"] != "pass" for c in r.get("failed_checks", []))
        table.append({"target": target, "bin": bin_id, "n": n, "pass": k, "unknown": unk, "rate": k / n,
                      "wilson95": [lo, hi], "median_sim_s_to_pass": med, "never_moved": never,
                      "failed_checks": dict(fc)})
        print(f"{target:20s} {bin_id:10s} {n} {k:4d} {unk:3d}  {k / n:.2f}  [{lo:.2f},{hi:.2f}]  "
              f"{med if med is None else round(med, 1)!s:6s} {never:3d}          {dict(fc)}")
    by_target = defaultdict(list)
    for r in rows:
        by_target[r["target"]].append(r["status"] == "pass")
    factors = {}
    for name, key in (("reach", lambda r: "near(<0.40)" if (r["reach_m"] or 0) < 0.40 else
                       ("mid(0.40-0.55)" if r["reach_m"] < 0.55 else "far(>=0.55)")),
                      ("side", lambda r: r["target_vs_bin"])):
        c = defaultdict(lambda: [0, 0])
        for r in rows:
            c[key(r)][0] += r["status"] == "pass"
            c[key(r)][1] += 1
        factors[name] = {k: {"pass": v[0], "n": v[1]} for k, v in sorted(c.items())}
        print(name, {k: f"{v[0]}/{v[1]}" for k, v in sorted(c.items())})
    out = {"run": str(run), "rollouts": len(rows), "missing": sum(r["status"] == "missing" for r in rows),
           "per_cell": table, "per_target": {t: {"pass": sum(v), "n": len(v)} for t, v in sorted(by_target.items())},
           "factors": factors, "rows": rows}
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "yield.json"
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest, "| missing:", out["missing"])


if __name__ == "__main__":
    main()
