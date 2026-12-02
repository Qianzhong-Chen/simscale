"""RS yield of a recorder dir (common/recorder episodes.jsonl), per target object, bin and tier.

    python3 rs_yield.py <record_dir> [--run RUN_NAME] [--cap-sr 0.2]

Scene ids are <target>__<bin>__s<seed> (make_object_scenes.py); tier = mixed if the scene has > 1 object.
Prints one line per object (passes/rollouts, Wilson 95%, gray|crate, single|mixed, exported) and flags objects
at SR <= --cap-sr for CaP (user rule: CaP only for objects at SR <= 0.2). Writes <record_dir>/rs_yield.json.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--run", help="only rollouts whose batch_dir is under runs/<RUN>")
    ap.add_argument("--cap-sr", type=float, default=0.2)
    a = ap.parse_args()
    rows = [json.loads(x) for x in (a.record_dir / "episodes.jsonl").read_text().splitlines() if x.strip()]
    if a.run:
        rows = [r for r in rows if f"/runs/{a.run}/" in str(r.get("batch_dir", ""))]
    exported: dict[str, bool] = {}  # latest export_log status per episode (re-exports overwrite)
    log = a.record_dir / "export_log.jsonl"
    if log.exists():
        for x in log.read_text().splitlines():
            if x.strip():
                e = json.loads(x)
                exported[e["episode"]] = bool(e.get("exported"))
    stat = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    nobj_cache: dict[str, int] = {}
    for r in rows:
        sid = r["scene_id"]
        target, bin_id = sid.split("__")[:2]
        if sid not in nobj_cache:
            sc = Path(r["batch_dir"]).parent / (Path(r["batch_dir"]).name + "_scenes.json")
            if sc.exists():
                for s in json.loads(sc.read_text())["scenes"]:
                    nobj_cache[s["source"]["scene_id"]] = len(s["objects"])
        tier = "mixed" if nobj_cache.get(sid, 1) > 1 else "single"
        ok = r["verifier_status"] == "pass"
        for key in ("all", bin_id, tier, f"{tier}|{bin_id}"):
            stat[target][key][0] += ok
            stat[target][key][1] += 1
        stat[target]["exported"][0] += exported.get(r["episode"], False)
        stat[target]["exported"][1] += 1
    out, cap = {}, []
    tot_k = tot_n = 0
    for t in sorted(stat, key=lambda t: stat[t]["all"][0] / stat[t]["all"][1]):
        s = stat[t]
        k, n = s["all"]
        tot_k, tot_n = tot_k + k, tot_n + n
        lo, hi = wilson(k, n)
        sr = k / n
        out[t] = {key: {"pass": v[0], "n": v[1]} for key, v in s.items()} | {"sr": sr, "wilson95": [lo, hi]}
        if sr <= a.cap_sr:
            cap.append(t)
        f = lambda key: f"{s[key][0]}/{s[key][1]}" if key in s else "-"  # noqa: E731
        print(f"{t:20s} {k:3d}/{n:<3d} = {sr:.2f} [{lo:.2f},{hi:.2f}]  gray {f('gray_bin')}  crate {f('blue_crate')}"
              f"  single {f('single')}  mixed {f('mixed')}  exported {s['exported'][0]}"
              f"{'  -> CaP (SR <= %.1f)' % a.cap_sr if sr <= a.cap_sr else ''}")
    print(f"TOTAL {tot_k}/{tot_n} = {tot_k / max(tot_n, 1):.2f}; CaP objects: {cap or 'none'}")
    (a.record_dir / "rs_yield.json").write_text(json.dumps({"run": a.run, "objects": out, "cap_objects": cap,
                                                            "total": [tot_k, tot_n]}, indent=1))


if __name__ == "__main__":
    main()
