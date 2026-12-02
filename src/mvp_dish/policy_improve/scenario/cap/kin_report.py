"""CaP vs real-teleop commanded joint speed / acceleration (moving samples, |dq/dt| > 0.05 rad/s), per arm and joint,
using the lead's checker (scenario/teleop_kin_limits.py) on the exported episodes. CPU only.

    ~/miniforge3/envs/yam_lab/bin/python kin_report.py <record_dir> [--json out.json]
Prints p50 / p95 / max per joint and the range over joints, CaP next to teleop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scenario/
import teleop_kin_limits as tkl  # noqa: E402

REAL = json.loads(Path(tkl.OUT).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    cap = tkl.stats(str(args.record_dir / "place_the_mixed_dishes_into_the_plastic_bin"))
    out = {}
    for kind, key in (("speed rad/s", "speed_moving_p50_p95_p99_max"), ("acc rad/s^2", "acc_moving_p50_p95_p99_max")):
        print(f"== {kind}: joint  CaP[p50 p95 max]  teleop[p50 p95 max]")
        for s in ("left", "right"):
            for j in range(1, 7):
                c, r = cap[s][f"joint{j}"][key], REAL[s][f"joint{j}"][key]
                print(f"  {s:5s} j{j}  [{c[0]:.2f} {c[1]:.2f} {c[3]:.2f}]   [{r[0]:.2f} {r[1]:.2f} {r[3]:.2f}]")
            cs = [cap[s][f"joint{j}"][key] for j in range(1, 7)]
            rs = [REAL[s][f"joint{j}"][key] for j in range(1, 7)]
            summ = {"cap_p50": [min(x[0] for x in cs), max(x[0] for x in cs)],
                    "cap_p95": [min(x[1] for x in cs), max(x[1] for x in cs)],
                    "cap_max": [min(x[3] for x in cs), max(x[3] for x in cs)],
                    "teleop_p50": [min(x[0] for x in rs), max(x[0] for x in rs)],
                    "teleop_p95": [min(x[1] for x in rs), max(x[1] for x in rs)],
                    "teleop_max": [min(x[3] for x in rs), max(x[3] for x in rs)]}
            out[f"{s} {kind}"] = summ
            print(f"  {s:5s} range over joints: CaP p50 {summ['cap_p50']} p95 {summ['cap_p95']} max {summ['cap_max']}"
                  f" | teleop p50 {summ['teleop_p50']} p95 {summ['teleop_p95']} max {summ['teleop_max']}")
    if args.json:
        args.json.write_text(json.dumps({"summary": out, "cap": cap}, indent=1))


if __name__ == "__main__":
    main()
