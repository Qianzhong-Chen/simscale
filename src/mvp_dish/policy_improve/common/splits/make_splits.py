"""Build the shared split registry splits/v1.json (sweep_plan_v2 D2). Owner: pim-object. Write-once.

  * F7 = the 7 real-fail matched scenes. Training data from them (or near-copies) only for pim-scenario; an unseen
    eval set (sim and real) for every other method.
  * E1 = a stratified half of the other 20 matched scenes: strata (solo|success) x (gray_bin|blue_crate), half of each
    stratum (10 total), drawn with a fixed seed, re-drawn (next seed) until every object class present in the 20
    (dishes, bowls, cups, tumblers) appears in both E1 and P. No method trains on E1.
  * P = the remaining 10 scenes: the training pool whose perturbations seed training states (object, AlphaNIST,
    online RL).
  * Near-copy rule (one checker, near_copy.py): reject a training state if any object of an identity lies within 6 cm
    of that identity's pose in a protected scene AND the bin (same type) is within 6 cm and 5 deg of that scene's bin.
    Protected = E1 + F7 for non-scenario methods, E1 for pim-scenario.
  * Seed namespaces per session; held-out eval perturbations 900000+.

    python3 make_splits.py            # writes /nfs_us_2/.../policy_improve/splits/v1.json (refuses to overwrite)
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

SCENES = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins")
OUT = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/splits/v1.json")
REAL_OUTCOMES = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/metadata/real_outcomes.json")
BASELINE = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/jam_matched_10k_27eps_5trials"
SEED = 20261116
E1_PER_STRATUM = {("solo", "gray_bin"): 3, ("solo", "blue_crate"): 4, ("success", "gray_bin"): 2,
                  ("success", "blue_crate"): 1}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; the registry is write-once (make v2 for changes)")
    index = json.loads((SCENES / "index.json").read_text())
    real = json.loads(REAL_OUTCOMES.read_text())["episodes"]
    meta = {}
    for sid, v in index.items():
        scene = json.loads((SCENES / f"{sid}.json").read_text())
        group = scene["source"]["group"]
        meta[sid] = {"category": group, "bin": scene["bin"]["asset_id"],
                     "objects": [o["asset_id"] for o in scene["objects"]],
                     "classes": sorted({o["asset_class"] for o in scene["objects"]}),
                     "real_success": real[sid]["episode_success"]}
    f7 = sorted(s for s, m in meta.items() if m["category"] == "fail")
    rest = sorted(s for s in meta if s not in f7)
    assert len(f7) == 7 and len(rest) == 20, (len(f7), len(rest))
    classes = set().union(*(meta[s]["classes"] for s in rest))
    for attempt in range(1000):
        rng = random.Random(SEED + attempt)
        e1 = []
        for (cat, b), k in E1_PER_STRATUM.items():
            stratum = sorted(s for s in rest if meta[s]["category"] == cat and meta[s]["bin"] == b)
            e1 += rng.sample(stratum, k)
        p = sorted(s for s in rest if s not in e1)
        ce = set().union(*(meta[s]["classes"] for s in e1))
        cp = set().union(*(meta[s]["classes"] for s in p))
        if ce == classes and cp == classes:
            break
    else:
        sys.exit("no balanced draw found")
    e1 = sorted(e1)
    reg = {
        "version": "v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "owner": "pim-object",
        "spec": "sweep_plan_v2.md section 2, D2",
        "scene_set": str(SCENES), "baseline_run": BASELINE,
        "F7": f7, "E1": e1, "P": p,
        "E1_procedure": {"strata": {f"{c}|{b}": k for (c, b), k in E1_PER_STRATUM.items()}, "seed": SEED + attempt,
                         "base_seed": SEED, "redraws": attempt,
                         "balance": "every object class of the 20 non-F7 scenes in both E1 and P"},
        "near_copy_rule": {"object_radius_m": 0.06, "bin_radius_m": 0.06, "bin_yaw_deg": 5.0,
                           "protected": {"default": ["E1", "F7"], "pim-scenario": ["E1"]},
                           "checker": "src/mvp_dish/policy_improve/common/splits/near_copy.py"},
        "seed_namespaces": {"pim-scenario": [100000, 199999], "pim-object": [200000, 299999],
                            "pim-alphanist": [300000, 399999], "pim-online-rl": [400000, 499999],
                            "eval_perturbations_all": [900000, None],
                            "note": "500000-899999 unassigned (pim-object's planning smoke sets used 500000+ and are "
                                    "never used for training or eval)"},
        "scenes": meta,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(reg, indent=1))
    print(json.dumps({"F7": f7, "E1": e1, "P": p, "seed": SEED + attempt}, indent=1))


if __name__ == "__main__":
    main()
