"""Per-split eval summary (and checkpoint-vs-baseline gate line) for eval_dgx02.sh runs. CPU only, stdlib only.

    python3 eval_summary.py <eval_run_dir> [commit] [checkpoint]      -> writes <eval_run_dir>/summary.json, prints a line
    python3 eval_summary.py compare <ckpt_summary.json> <baseline_summary.json>   -> one-line report + real-gate verdict

Per split (e1, f7, f7h, obj): pass/fail/unknown/error, SR with Wilson 95% CI, time-to-pass (elapsed_sim_s of
verifier_pass episodes) median and p90 over passes, and "censored" median/p90 with every non-pass counted at its time
limit (the sim metric that tracks real: Spearman 0.82, against AUC 0.63 for pass/fail).
Real gate (lead/manager rule): PASS iff
  * no E1 regression: the checkpoint's E1 Wilson upper bound >= the baseline E1 SR (not significantly worse), and
  * F7 improves: F7 (t0 + held-out t1 pooled) SR > baseline, or censored median time-to-pass < baseline.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def pct(xs: list, q: float):
    if not xs:
        return None
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 2)


def split_stats(split_dir: str) -> dict:
    c = {"pass": 0, "fail": 0, "unknown": 0, "error": 0}
    ttp, cens, per_scene, missing = [], [], {}, 0
    for sf in sorted(glob.glob(f"{split_dir}/*_scenes.json")):
        batch = os.path.basename(sf)[: -len("_scenes.json")]
        scenes = json.load(open(sf))["scenes"]
        for i, sc in enumerate(scenes):
            rp = f"{split_dir}/{batch}/episode_{i:02d}/result.json"
            if not os.path.exists(rp):
                missing += 1
                continue
            r = json.load(open(rp))
            st = r["verifier"]["status"]
            c[st if st in c else "error"] += 1
            src = sc.get("source", {})
            sid = src.get("scene_id") or src.get("episode_id", "?")
            s = per_scene.setdefault(sid, [0, 0])
            s[1] += 1
            if st == "pass":
                s[0] += 1
                ttp.append(r["elapsed_sim_s"])
                cens.append(r["elapsed_sim_s"])
            else:
                cens.append(r.get("time_limit_s") or r["elapsed_sim_s"])
    n = sum(c.values())
    return dict(c, rollouts=n, missing=missing, sr=round(c["pass"] / n, 3) if n else None, wilson95=wilson(c["pass"], n),
                ttp_median=pct(ttp, 0.5), ttp_p90=pct(ttp, 0.9), ttp_cens_median=pct(cens, 0.5),
                ttp_cens_p90=pct(cens, 0.9), per_scene={k: f"{a}/{b}" for k, (a, b) in sorted(per_scene.items())},
                _ttp=ttp, _cens=cens)


def summarize(out: str, commit: str = "", ckpt: str = "") -> dict:
    summ = {"run": out, "commit": commit, "checkpoint": ckpt, "splits": {}}
    for split_dir in sorted(glob.glob(f"{out}/*/runs/*")):
        summ["splits"][os.path.basename(split_dir)] = split_stats(split_dir)
    f7 = [summ["splits"][k] for k in ("f7", "f7h") if k in summ["splits"]]
    if f7:  # pooled F7 (t0 + held-out t1) for the gate
        k = sum(s["pass"] for s in f7)
        n = sum(s["rollouts"] for s in f7)
        cens = sum((s["_cens"] for s in f7), [])
        summ["f7_pooled"] = {"pass": k, "rollouts": n, "sr": round(k / n, 3) if n else None, "wilson95": wilson(k, n),
                             "ttp_cens_median": pct(cens, 0.5), "ttp_median": pct(sum((s["_ttp"] for s in f7), []), 0.5)}
    for s in summ["splits"].values():
        s.pop("_ttp"), s.pop("_cens")
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    return summ


def line(summ: dict) -> str:
    return " | ".join(f"{k} {v['pass']}/{v['rollouts']} SR {v['sr']} {v['wilson95']} ttp med {v['ttp_median']} "
                      f"cens {v['ttp_cens_median']}" for k, v in summ["splits"].items())


def compare(ck: dict, base: dict) -> str:
    parts, ok_e1, ok_f7 = [], None, None
    for k, v in ck["splits"].items():
        b = base["splits"].get(k)
        if not b:
            parts.append(f"{k} {v['pass']}/{v['rollouts']} (no baseline)")
            continue
        parts.append(f"{k} SR {v['sr']} {v['wilson95']} vs {b['sr']} {b['wilson95']}, ttp med {v['ttp_median']} vs "
                     f"{b['ttp_median']} (cens {v['ttp_cens_median']} vs {b['ttp_cens_median']})")
    if "e1" in ck["splits"] and "e1" in base["splits"]:
        ok_e1 = ck["splits"]["e1"]["wilson95"][1] >= base["splits"]["e1"]["sr"]
    if "f7_pooled" in ck and "f7_pooled" in base:
        c, b = ck["f7_pooled"], base["f7_pooled"]
        ok_f7 = c["sr"] > b["sr"] or (c["ttp_cens_median"] is not None and b["ttp_cens_median"] is not None
                                       and c["ttp_cens_median"] < b["ttp_cens_median"])
        parts.append(f"F7 pooled SR {c['sr']} vs {b['sr']}, cens ttp {c['ttp_cens_median']} vs {b['ttp_cens_median']}")
    gate = "PASS" if ok_e1 and ok_f7 else ("FAIL" if ok_e1 is not None and ok_f7 is not None else "INCOMPLETE")
    return f"{os.path.basename(ck['run'])}: " + "; ".join(parts) + \
        f" | real gate {gate} (E1 no-regression {ok_e1}, F7 improves {ok_f7})"


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        print(compare(json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))))
    else:
        print(line(summarize(sys.argv[1], *(sys.argv[2:4]))))
