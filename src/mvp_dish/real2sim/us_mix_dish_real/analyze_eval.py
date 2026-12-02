"""Compare matched-scene simulation outcomes with the real jam-station outcomes.

Per real episode (scene): sim pass/fail/unknown over the repeats, time to verifier pass, objects
inside the bin at the end (verifier evidence), against the real label, duration and objects-in-bin
(metadata/real_outcomes.json). Aggregates by group (solo / success / fail) and by object identity.

    ~/miniforge3/envs/yam_lab/bin/python analyze_eval.py <run dir>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
# The verifier passes only after a 21-sample (every 3 ticks at 30 Hz) stable dwell; placement happened
# ~2.1 s before the recorded pass time. Real durations end when the operator stops the episode.
DWELL_S = 2.1


def load_rollouts(run: Path) -> list[dict]:
    rows = []
    for ep in sorted(run.glob("*/episode_*")):
        if not (ep / "result.json").exists():
            continue
        scene = json.loads((ep / "asset.json").read_text())
        result = json.loads((ep / "result.json").read_text())
        evidence = json.loads((ep / "evidence.json").read_text()) if (ep / "evidence.json").exists() else {}
        objs = scene["objects"]
        init = np.array(result["initial_xyz_w_m"])
        origin = (init - np.array([o["position_m"] for o in objs]))[:, :2].mean(0)
        b = scene["bin"]
        lo = np.array(b["position_m"][:2]) + b["local_bounds_m"][0][:2]
        hi = np.array(b["position_m"][:2]) + b["local_bounds_m"][1][:2]
        bin_top = b["position_m"][2] + b["local_bounds_m"][1][2]
        per_object = []
        for obj, check, fin in zip(objs, result["verifier"]["objects"], result["final_xyz_w_m"]):
            ev = evidence.get(obj["instance_id"], {})
            checks = {k: v["status"] for k, v in check["checks"].items()}
            center = np.array(fin[:2]) - origin
            center_in = bool(np.all(center >= lo) and np.all(center <= hi)) and fin[2] < bin_top + 0.05
            # Reviewed placement: the verifier's containment is 'unknown' (box overhang from a rim
            # leaning on / interpenetrating a thin bin wall) but the object rests, released and not
            # inverted, with its centre inside the bin.
            reviewed = checks["inside_bin"] == "pass" or (
                checks["inside_bin"] == "unknown" and center_in and checks.get("stable") == "pass"
                and checks.get("released") == "pass" and checks.get("functional_orientation") == "pass")
            per_object.append({"asset": obj["asset_id"], "status": checks["inside_bin"],
                               "inside_bin": bool(ev.get("inside_bin", False)), "center_in_bin": center_in,
                               "reviewed_in_bin": bool(reviewed), "verifier": checks})
        rows.append({"dir": str(ep), "batch": ep.parent.name,
                     "episode": scene["source"]["episode_id"].removeprefix("episode_20261116_"),
                     "group": scene["source"]["group"], "repeat": scene["source"].get("repeat"),
                     "status": result["verifier"]["status"], "finish": result["finish_reason"],
                     "elapsed_s": result["elapsed_sim_s"], "time_limit_s": result["time_limit_s"],
                     "objects": per_object, "n_objects": len(objs),
                     "in_bin": sum(o["inside_bin"] for o in per_object),
                     "reviewed_in_bin": sum(o["reviewed_in_bin"] for o in per_object),
                     "reviewed_success": all(o["reviewed_in_bin"] for o in per_object)})
    return rows


def main() -> None:
    run = Path(sys.argv[1])
    real = json.loads((ASSETS / "metadata/real_outcomes.json").read_text())["episodes"]
    manifest = {e["episode_id"].removeprefix("episode_20261116_"): e for e in
                json.loads((ASSETS / "metadata/source_manifest.json").read_text())["episodes"]}
    rows = load_rollouts(run)
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["episode"]].append(r)
    scenes = []
    for sid, rs in sorted(by_ep.items(), key=lambda kv: (["solo", "success", "fail"].index(kv[1][0]["group"]), kv[0])):
        n = len(rs)
        passes = [r for r in rs if r["status"] == "pass"]
        statuses = {s: sum(r["status"] == s for r in rs) for s in ("pass", "fail", "unknown", "error")}
        rl = real[sid]
        scenes.append({
            "episode": sid, "group": rs[0]["group"], "objects": [o["asset"] for o in rs[0]["objects"]],
            "real_success": rl["episode_success"], "real_objects_in_bin": rl["objects_in_bin"],
            "real_duration_s": manifest[sid]["duration_s"], "real_bin_moved": rl.get("bin_moved", False),
            "sim_rollouts": n, "sim_status": statuses, "sim_success_rate": len(passes) / n,
            # Real episodes end when the operator stops them (fail labels are censored at that time):
            # the matched comparison asks whether the sim policy finished within the real duration.
            "sim_success_within_real_time": sum(r["elapsed_s"] - DWELL_S <= manifest[sid]["duration_s"] for r in passes) / n,
            "sim_median_placement_s": (float(np.median([r["elapsed_s"] - DWELL_S for r in passes])) if passes else None),
            "sim_time_to_pass_s": [round(r["elapsed_s"], 1) for r in passes],
            "sim_mean_objects_in_bin": float(np.mean([r["in_bin"] for r in rs])),
            "sim_reviewed_success_rate": float(np.mean([r["reviewed_success"] for r in rs])),
            "sim_reviewed_object_fraction": float(np.mean([r["reviewed_in_bin"] / r["n_objects"] for r in rs])),
            "sim_object_fraction": float(np.mean([r["in_bin"] / r["n_objects"] for r in rs])),
            "time_limit_s": rs[0]["time_limit_s"],
        })
    groups = {}
    for g in ("solo", "success", "fail"):
        ss = [s for s in scenes if s["group"] == g]
        if not ss:
            continue
        groups[g] = {"scenes": len(ss), "sim_success_rate": float(np.mean([s["sim_success_rate"] for s in ss])),
                     "sim_success_within_real_time": float(np.mean([s["sim_success_within_real_time"] for s in ss])),
                     "sim_reviewed_success_rate": float(np.mean([s["sim_reviewed_success_rate"] for s in ss])),
                     "sim_reviewed_object_fraction": float(np.mean([s["sim_reviewed_object_fraction"] for s in ss])),
                     "real_success_rate": float(np.mean([s["real_success"] for s in ss])),
                     "sim_object_fraction": float(np.mean([s["sim_object_fraction"] for s in ss])),
                     "real_object_fraction": float(np.mean([s["real_objects_in_bin"] / len(s["objects"]) for s in ss])),
                     "scenes_sim_majority_pass": sum(s["sim_success_rate"] > 0.5 for s in ss)}
    # agreement: does the sim success rate separate real successes from real failures?
    pos = [s["sim_success_rate"] for s in scenes if s["real_success"]]
    neg = [s["sim_success_rate"] for s in scenes if not s["real_success"]]
    auc = (np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]) if pos and neg else None)
    pos_t = [s["sim_success_within_real_time"] for s in scenes if s["real_success"]]
    neg_t = [s["sim_success_within_real_time"] for s in scenes if not s["real_success"]]
    auc_t = (float(np.mean([(p > q) + 0.5 * (p == q) for p in pos_t for q in neg_t])) if pos_t and neg_t else None)
    agree = sum((s["sim_success_rate"] > 0.5) == s["real_success"] for s in scenes)
    agree_rev = sum((s["sim_reviewed_success_rate"] > 0.5) == s["real_success"] for s in scenes)
    pos_r = [s["sim_reviewed_success_rate"] for s in scenes if s["real_success"]]
    neg_r = [s["sim_reviewed_success_rate"] for s in scenes if not s["real_success"]]
    auc_r = (float(np.mean([(p > q) + 0.5 * (p == q) for p in pos_r for q in neg_r])) if pos_r and neg_r else None)
    multi = [s for s in scenes if len(s["objects"]) > 1]
    obj_corr = (float(np.corrcoef([s["sim_object_fraction"] for s in multi],
                                  [s["real_objects_in_bin"] / len(s["objects"]) for s in multi])[0, 1])
                if len(multi) > 2 else None)
    per_identity = defaultdict(lambda: [0, 0])
    for r in rows:
        for o in r["objects"]:
            per_identity[o["asset"]][0] += o["inside_bin"]
            per_identity[o["asset"]][1] += 1
    identity = {k: {"in_bin": v[0], "appearances": v[1], "rate": v[0] / v[1]} for k, v in sorted(per_identity.items())}
    summary = {"run": str(run), "rollouts": len(rows), "scenes": len(scenes), "groups": groups,
               "episode_agreement_majority": f"{agree}/{len(scenes)}",
               "episode_agreement_majority_reviewed": f"{agree_rev}/{len(scenes)}", "auc_reviewed": auc_r,
               "auc_sim_rate_real_success_vs_fail": auc, "auc_sim_within_real_time": auc_t, "multi_object_fraction_correlation": obj_corr,
               "per_identity_in_bin": identity, "per_scene": scenes}
    (run / "analysis.json").write_text(json.dumps(summary, indent=1))
    print(f"reviewed: majority agreement {agree_rev}/{len(scenes)}  AUC {auc_r}")
    print(f"rollouts {len(rows)}  scenes {len(scenes)}  majority agreement {agree}/{len(scenes)}  AUC {auc}  AUC(within real time) {auc_t}  obj-frac r {obj_corr}")
    for g, v in groups.items():
        print(g, {k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})
    print(f'{"episode":22s} {"grp":7s} {"real":5s} {"real_in":7s} {"real_s":6s} {"sim_rate":8s} {"<=real_t":8s} {"sim_in":6s} {"t_pass":20s} objects')
    for s in scenes:
        print(f'{s["episode"]:22s} {s["group"]:7s} {str(s["real_success"]):5s} {s["real_objects_in_bin"]}/{len(s["objects"])}     '
              f'{s["real_duration_s"]:5.1f}  {s["sim_success_rate"]:.2f}/{s["sim_reviewed_success_rate"]:.2f}  {s["sim_success_within_real_time"]:.2f}     {s["sim_mean_objects_in_bin"]:.1f}    '
              f'{str(s["sim_time_to_pass_s"]):20s} {s["objects"]} {s["sim_status"]}')
    print("per identity:", {k: f'{v["in_bin"]}/{v["appearances"]}' for k, v in identity.items()})


if __name__ == "__main__":
    main()
