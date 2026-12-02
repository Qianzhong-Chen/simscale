"""S3 report for a s3_check.sh run: far-cup RS yield, reproduction of the 091502 cup failure, branch decision.

    python3 s3_report.py /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/object/s3/<run>

Writes <run>/s3_report.json and prints one line:
  * yield = verifier passes / generated far-cup rollouts (Wilson 95%), by cup and by reach band, plus median time-to-pass;
  * reproduction = share of far-cup failures whose cup NEVER MOVED (< 2 cm), the 091502 mode (real never approached
    the corner cups; sim baseline never moved them in 5/10 cup-instances), and today's 091502 cup outcomes;
  * branch = RS if yield >= 0.1, else CaP + RS (sweep/manager rule).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_yield import rollouts, wilson  # noqa: E402

CUPS = ("orange_cup", "green_cup")


def matched_cups(run: Path) -> dict:
    out = {"rollouts": 0, "episode_pass": 0, "cups": {}}
    for scenes_file in sorted(run.glob("*_scenes.json")):
        batch = scenes_file.name.removesuffix("_scenes.json")
        for i, scene in enumerate(json.loads(scenes_file.read_text())["scenes"]):
            res_p = run / batch / f"episode_{i:02d}" / "result.json"
            ev_p = run / batch / f"episode_{i:02d}" / "evidence.json"
            if not res_p.exists():
                continue
            res = json.loads(res_p.read_text())
            out["rollouts"] += 1
            out["episode_pass"] += res["verifier"]["status"] == "pass"
            ev = json.loads(ev_p.read_text()) if ev_p.exists() else {}
            for j, o in enumerate(scene["objects"]):
                if o["asset_id"] not in CUPS:
                    continue
                vo = next(x for x in res["verifier"]["objects"] if x["instance_id"] == o["instance_id"])
                moved = math.dist(res["initial_xyz_w_m"][j][:2], res["final_xyz_w_m"][j][:2])
                c = out["cups"].setdefault(o["asset_id"], {"n": 0, "placed": 0, "never_moved": 0})
                c["n"] += 1
                c["placed"] += vo["status"] == "pass"
                c["never_moved"] += moved < 0.02
    return out


def main() -> None:
    run = Path(sys.argv[1])
    rows = [r for r in rollouts(run / "farcup") if r["status"] != "missing"]
    n = len(rows)
    k = sum(r["status"] == "pass" for r in rows)
    fails = [r for r in rows if r["status"] != "pass"]
    never = sum(r.get("moved_m", 1.0) < 0.02 for r in fails)
    lo, hi = wilson(k, n)
    by = {}
    for key, fn in (("cup", lambda r: r["target"]),
                    ("reach", lambda r: "0.60-0.65" if r["reach_m"] < 0.65 else "0.65-0.70")):
        d = {}
        for r in rows:
            d.setdefault(fn(r), [0, 0])
            d[fn(r)][0] += r["status"] == "pass"
            d[fn(r)][1] += 1
        by[key] = {g: {"pass": a, "n": b, "rate": a / b} for g, (a, b) in sorted(d.items())}
    ttp = sorted(r["sim_s"] for r in rows if r["status"] == "pass" and r.get("sim_s"))
    m = matched_cups(run / "m091502")
    y = k / n if n else float("nan")
    branch = "RS" if y >= 0.1 else "CaP+RS"
    rep = {"run": str(run), "farcup_rollouts": n, "farcup_pass": k, "yield": y, "wilson95": [lo, hi],
           "by": by, "median_time_to_pass_s": ttp[len(ttp) // 2] if ttp else None,
           "failures": len(fails), "failures_never_moved": never,
           "reproduction_rate": never / len(fails) if fails else None,
           "failure_checks": {c: sum(c in r.get("failed_checks", []) for r in fails)
                              for c in ("inside_bin", "released", "stable", "functional_orientation", "supported")},
           "m091502_today": m, "branch": branch}
    (run / "s3_report.json").write_text(json.dumps(rep, indent=1))
    cups = ", ".join(f"{c} placed {v['placed']}/{v['n']} (never moved {v['never_moved']})" for c, v in m["cups"].items())
    print(f"S3 far-cup: yield {k}/{n} = {y:.2f} [{lo:.2f},{hi:.2f}] "
          f"(orange {by['cup'].get('orange_cup', {}).get('pass', 0)}/{by['cup'].get('orange_cup', {}).get('n', 0)}, "
          f"green {by['cup'].get('green_cup', {}).get('pass', 0)}/{by['cup'].get('green_cup', {}).get('n', 0)}; "
          f"reach 0.60-0.65 {by['reach'].get('0.60-0.65', {}).get('pass', 0)}/{by['reach'].get('0.60-0.65', {}).get('n', 0)}, "
          f"0.65-0.70 {by['reach'].get('0.65-0.70', {}).get('pass', 0)}/{by['reach'].get('0.65-0.70', {}).get('n', 0)}); "
          f"median time-to-pass {rep['median_time_to_pass_s']}; failures never-moved {never}/{len(fails)} "
          f"(091502 mode); 091502 today: episode {m['episode_pass']}/{m['rollouts']}, {cups}; branch {branch}")


if __name__ == "__main__":
    main()
