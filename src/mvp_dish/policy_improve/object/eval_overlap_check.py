"""Held-out eval vs training overlap check (lead's EVAL_PREP rule, 2026-11-17). Writes a JSON report and prints a summary.

    python3 eval_overlap_check.py <report.json>

Eval sets:   F7 t0 (the 7 matched real-fail start states), F7 held-out t1 variants (scenario/scenes/f7_heldout_eval_t1_v1,
             eval seeds 900000+), object held-out (object/scenes/objrs_eval_v2, eval seeds 900000+).
Training:    every training manifest (episodes.jsonl of rs_vla_v1, cap_085952_v1/v2, cap_091502_v1/v2, objrs_v1) and the
             start-state scenes those rollouts came from (runs/*/<batch>_scenes.json), kept AND not-kept rollouts.
Checks:
  1. identity: no eval (scene_id, base_scene, tier, seed) / no eval seed appears in any training manifest;
  2. exact t0: no training start state equals an F7 matched start state (same bin type, every object identity at the
     same xy within 1 mm and the bin within 1 mm) -> any hit is excluded from F7 t0 eval;
  3. near-copy rate (D2 rule, 6 cm / 6 cm / 5 deg), reported only: F7 t1 variants are 3 cm perturbations of the same
     matched scene by design, so train and eval t1 variants of one scene are near-copies; the held-out property for F7
     is fresh seeds/variants, not distance. The object held-out set must have 0 near-copies of object training scenes.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

A = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish")
P = A / "policy_improve"
# Training sets are collected data and live under yamlab_output (user rule 2026-11-17); a set not moved yet is read
# from its old yamlab_assets path. Eval scenes stay under yamlab_assets (inputs).
PO = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common/splits"))
from near_copy import load_protected, near_copy  # noqa: E402

TRAIN_SETS = ["scenario/rs_vla_v1", "scenario/cap_085952_v1", "scenario/cap_085952_v2", "scenario/cap_091502_v1",
              "scenario/cap_091502_v2", "object/objrs_v1"]


def same_state(a: dict, b: dict, tol: float = 0.001) -> bool:
    if a["bin"]["asset_id"] != b["bin"]["asset_id"]:
        return False
    if math.dist(a["bin"]["position_m"][:2], b["bin"]["position_m"][:2]) > tol:
        return False
    oa = sorted((o["asset_id"], *o["position_m"][:2]) for o in a["objects"])
    ob = sorted((o["asset_id"], *o["position_m"][:2]) for o in b["objects"])
    return len(oa) == len(ob) and all(x[0] == y[0] and math.dist(x[1:], y[1:]) <= tol for x, y in zip(oa, ob))


def main() -> None:
    reg = json.loads((P / "splits/v1.json").read_text())
    matched_dir = A / "us_mix_dish_real/reset_scenes_sam3d_bins"
    f7_t0 = {s: json.loads((matched_dir / f"{s}.json").read_text()) for s in reg["F7"]}
    f7_t1 = {Path(f).stem: json.loads(Path(f).read_text())
             for f in sorted(glob.glob(str(P / "scenario/scenes/f7_heldout_eval_t1_v1/*__t1_s*.json")))}
    obj = {Path(f).stem: json.loads(Path(f).read_text())
           for f in sorted(glob.glob(str(P / "object/scenes/objrs_eval_v2/*__s*.json")))}

    train_rows, train_scenes = [], {}
    for s in TRAIN_SETS:
        d = PO / s if (PO / s).exists() else P / s
        if (d / "episodes.jsonl").exists():
            train_rows += [dict(json.loads(x), _set=s) for x in (d / "episodes.jsonl").read_text().splitlines() if x.strip()]
        for f in glob.glob(str(d / "runs/*/*_scenes.json")):
            for sc in json.loads(Path(f).read_text())["scenes"]:
                src = sc.get("source", {})
                key = src.get("scene_id") or src.get("pim_scenario", {}).get("base_scene", "?") + f"_s{sc.get('seed')}"
                train_scenes[f"{s}:{key}:{src.get('repeat', 0)}"] = sc
    train_ids = {r.get("scene_id") for r in train_rows}
    train_seeds = {r.get("seed") for r in train_rows if r.get("seed") is not None}

    def seed_of(sid: str, sc: dict) -> int:
        return int(sc.get("seed") or sid.rsplit("_s", 1)[-1])

    rep = {"train_sets": TRAIN_SETS, "train_rollouts": len(train_rows), "train_start_states": len(train_scenes),
           "train_seed_range": [min(train_seeds), max(train_seeds)] if train_seeds else None}
    for name, ev in (("f7_t1_heldout", f7_t1), ("object_heldout", obj)):
        id_hits = sorted(s for s in ev if s in train_ids)
        seed_hits = sorted(s for s, sc in ev.items() if seed_of(s, sc) in train_seeds)
        rep[name] = {"scenes": len(ev), "seed_range": [min(seed_of(s, c) for s, c in ev.items()),
                                                         max(seed_of(s, c) for s, c in ev.items())],
                     "identity_hits": id_hits, "seed_hits": seed_hits}
    # exact t0 states in training
    t0_hits = {s: sorted(k for k, sc in train_scenes.items() if same_state(sc, base)) for s, base in f7_t0.items()}
    rep["f7_t0"] = {"scenes": len(f7_t0), "t0_in_training": {s: v[:5] for s, v in t0_hits.items() if v},
                    "eval_ok": sorted(s for s, v in t0_hits.items() if not v)}
    # near-copy rates (reported)
    prot = load_protected(session="pim-object")
    train_prot = {"rule": prot["rule"], "scenes": train_scenes}
    obj_train = {k: v for k, v in train_scenes.items() if k.startswith("object/")}
    rep["near_copy"] = {
        "f7_t1_vs_scenario_training": sum(bool(near_copy(sc, {"rule": prot["rule"], "scenes": {
            k: v for k, v in train_scenes.items() if k.startswith("scenario/")}})) for sc in f7_t1.values()),
        "object_heldout_vs_object_training": sum(bool(near_copy(sc, {"rule": prot["rule"], "scenes": obj_train}))
                                                 for sc in obj.values()),
        "object_heldout_vs_all_training": sum(bool(near_copy(sc, train_prot)) for sc in obj.values()),
    }
    ok = (not rep["f7_t1_heldout"]["identity_hits"] and not rep["f7_t1_heldout"]["seed_hits"]
          and not rep["object_heldout"]["identity_hits"] and not rep["object_heldout"]["seed_hits"]
          and rep["near_copy"]["object_heldout_vs_object_training"] == 0)
    rep["verdict"] = "PASS" if ok else "FAIL"
    Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("train_rollouts", "train_start_states", "train_seed_range", "verdict")}))
    print("f7_t1:", rep["f7_t1_heldout"]["scenes"], rep["f7_t1_heldout"]["seed_range"], "id hits",
          len(rep["f7_t1_heldout"]["identity_hits"]), "seed hits", len(rep["f7_t1_heldout"]["seed_hits"]))
    print("object:", rep["object_heldout"]["scenes"], rep["object_heldout"]["seed_range"], "id hits",
          len(rep["object_heldout"]["identity_hits"]), "seed hits", len(rep["object_heldout"]["seed_hits"]))
    print("f7 t0 in training:", rep["f7_t0"]["t0_in_training"] or "none", "| t0 eval ok:", len(rep["f7_t0"]["eval_ok"]))
    print("near-copy:", rep["near_copy"])


if __name__ == "__main__":
    main()
