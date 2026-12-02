"""Summarize a smoke_old_ckpts_v2.sh run: per checkpoint, batches finished, verifier counts and object motion in 3 s.

  python summarize_smoke.py /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/alphanist/smoke/<stamp>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(stamp: str) -> None:
    root = Path(stamp)
    out = {}
    for run in sorted(root.parent.glob(root.name + "_*")):
        tag = run.name[len(root.name) + 1:]
        rows, finished = [], []
        for half in sorted(run.glob("half_*")):
            ok = (half / "smoke" / "summary_result.json").exists()
            finished.append(f"{half.name}:{'ok' if ok else 'MISSING'}")
            scenes = json.loads((half / "smoke_scenes.json").read_text())["scenes"] if (half / "smoke_scenes.json").exists() else []
            for i, scene in enumerate(scenes):
                res = half / "smoke" / f"episode_{i:02d}" / "result.json"
                if not res.exists():
                    continue
                r = json.loads(res.read_text())
                a, b = np.array(r["initial_xyz_w_m"]), np.array(r["final_xyz_w_m"])
                disp = np.linalg.norm(b - a, axis=1)
                rows.append(dict(scene=scene["source"]["episode_id"][-19:], objects=len(disp),
                                 moved=int((disp > 0.01).sum()), lifted=int(((b - a)[:, 2] > 0.02).sum()),
                                 max_disp_cm=round(float(disp.max()) * 100, 1), status=r["verifier"]["status"],
                                 steps=r.get("policy_steps")))
        out[tag] = dict(batches=finished, rollouts=len(rows),
                        scenes_with_object_moved=sum(r["moved"] > 0 for r in rows),
                        scenes_with_object_lifted=sum(r["lifted"] > 0 for r in rows),
                        verifier=dict(zip(*np.unique([r["status"] for r in rows], return_counts=True)))
                        if rows else {}, per_scene=rows)
    for v in out.values():
        v["verifier"] = {str(k): int(c) for k, c in v["verifier"].items()}
    (root.parent / f"{root.name}_summary.json").write_text(json.dumps(out, indent=1))
    for tag, v in out.items():
        print(tag, v["batches"], "rollouts", v["rollouts"], "moved", v["scenes_with_object_moved"],
              "lifted", v["scenes_with_object_lifted"], v["verifier"])


if __name__ == "__main__":
    main(sys.argv[1])
