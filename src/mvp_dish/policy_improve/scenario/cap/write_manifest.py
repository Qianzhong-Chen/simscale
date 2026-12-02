"""Write <record_dir>/cap_manifest.json: every recorded rollout (episodes.jsonl, kept or not) with verdict, time-to-pass,
cap compliance (exported episodes), asset-defect tags and code version; the first N verifier passes within the teleop
caps (record order) are marked `in_first_n`. CPU only.

    ~/miniforge3/envs/yam_lab/bin/python write_manifest.py <record_dir> --scene <scene id> --defects crate_width,... [--n 10]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record_dir", type=Path)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--defects", default="")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    tmp = args.record_dir / ".cap_check.json"
    subprocess.run([sys.executable, str(HERE / "cap_check.py"), str(args.record_dir), "--json", str(tmp)], check=True,
                   capture_output=True)
    caps = {r["episode"]: r for r in json.loads(tmp.read_text())}
    tmp.unlink()
    rows, first = [], 0
    for line in (args.record_dir / "episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        ep = r.get("episode") or Path(r.get("raw_dir", "")).name
        c = caps.get(ep, {})
        ok = r.get("verifier_status") == "pass" and c.get("within_caps", False)
        row = {"episode": ep, "kept_exported": bool(r.get("kept")), "scene_id": r.get("scene_id"), "seed": r.get("seed"),
               "verifier_status": r.get("verifier_status"), "finish_reason": r.get("finish_reason"),
               "time_to_pass_s": r.get("time_to_pass_s"), "cap_ratio_max": c.get("max_ratio_to_cap"),
               "within_teleop_caps": c.get("within_caps"), "source": r.get("source"),
               "asset_defects": [d for d in args.defects.split(",") if d],
               # repo-relative expert spec (no /home paths in manifests) + the expert file's sha256
               "policy": str(r.get("policy", "")).split("/yamlab/", 1)[-1], "expert_sha256": c.get("expert_sha256"),
               "run": Path(r.get("batch_dir", "")).parent.name, "in_first_n": False}
        if ok and first < args.n:
            row["in_first_n"] = True
            first += 1
        rows.append(row)
    out = {"scene": args.scene, "source": "CaP", "n_rollouts": len(rows),
           "n_pass": sum(r["verifier_status"] == "pass" for r in rows),
           "n_pass_within_caps": sum(r["verifier_status"] == "pass" and bool(r["within_teleop_caps"]) for r in rows),
           "first_n": args.n, "asset_defects": [d for d in args.defects.split(",") if d],
           "caps": "scenario/teleop_kin_limits.json caps (real teleop moving-sample p95), every tick, no tolerance",
           "episodes": rows}
    (args.record_dir / "cap_manifest.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "episodes"}))


if __name__ == "__main__":
    main()
