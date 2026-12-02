"""Mock (CPU) scheduling metrics of a CaP expert: both-arms-moving share, hold p50/p90, approximate time-to-pass
(last object released + 2.2 s verifier dwell) and max ratio to the teleop caps. Uses mock_run.py (perfect tracking).

    ~/miniforge3/envs/yam_lab/bin/python mock_metrics.py --scenes <set dir> --n 10 --seconds 120 --expert expert_091502.py:Cap091502
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from teleop_match import stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--expert", default="expert_085952.py:Cap085952")
    ap.add_argument("--expert-args", default="{}")
    ap.add_argument("--n-objects", type=int, default=2)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        dump = Path(td) / "act.npy"
        out = subprocess.run([sys.executable, str(HERE / "mock_run.py"), "--scenes", args.scenes, "--n", str(args.n),
                              "--seconds", str(args.seconds), "--expert", args.expert, "--expert-args",
                              args.expert_args, "--dump", str(dump)], capture_output=True, text=True)
        A = np.load(dump)
    txt = out.stdout
    done, ratios = [], []
    for block in re.split(r"\n(?=env \d+ seed)", txt):
        m = re.match(r"env (\d+) seed", block)
        if not m:
            continue
        i = int(m.group(1))
        parked = [float(x) for x in re.findall(r"'t': ([\d.]+), 'arm': '\w+', 'event': '(?:\w*releas\w*|placed)'", block)]
        cr = re.search(r"cap_ratio\[L/R\]\[speed,acc\]=(\[\[.*?\]\])", block)
        ratios.append(float(np.max(json.loads(cr.group(1)))) if cr else float("nan"))
        # the verifier passes ~2.1 s after the last release once both grippers are clear (the arms may still be
        # parking then); 'released' is logged after the retreat, so the grippers are clear at that time
        done.append(max(parked) + 2.2 if len(parked) >= args.n_objects else float("nan"))
        errs = re.findall(r"'event': '(\w*(?:fail|error)\w*)'", block)
        if errs:
            print(f"env {i}: {errs}")
    # trim each env's actions at its approximate end
    acts = []
    for i, a in enumerate(A):
        T = int(done[i] * 30) if np.isfinite(done[i]) else len(a)
        acts.append(a[:T])
    r = stats(acts)
    print(f"both_arms_moving p50 {r['frac_time_both_arms_moving_per_ep'][1]}  hold p10/p50/p90 "
          f"{r['hold_s(close->open)'][:3]}  t_done median {np.nanmedian(done):.1f} max {np.nanmax(done):.1f} "
          f"(nan={int(np.isnan(done).sum())})  cap ratio max {np.nanmax(ratios):.3f}")
    print("t_done per env", [round(x, 1) for x in done])


if __name__ == "__main__":
    main()
