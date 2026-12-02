"""Equivalence check of the fast scene authoring (GPU, small scene).

    # build the same 16-env scene with the original path and with the fast path, then compare:
    python check_authoring.py dump --mode old --out <dir>/old.json
    python check_authoring.py dump --mode new --out <dir>/new.json
    python check_authoring.py compare <dir>/old.json <dir>/new.json --out <dir>/authoring_diff.json

old = stock MultiUsdFileCfg (one template per env) + the per-env Usd-level loop; new = one template per distinct
USD (fast_spawn.py) + record/replay (stage_batch.py). The dump has, per env (paths rewritten to /ENV):
  * composed: for both arms' fingers, the object and the bin, every prim's applied API schemas, every
    physics:/physx attribute value, every material:binding relationship (targets and strength), and the same for
    each bound material prim;
  * specs: every spec the root layer holds under the env, with all its fields.
The comparison asserts both are identical and writes the (expected empty) differences as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy", HERE.parents[3]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ROOTS = ("LeftArm/arm/left_finger", "LeftArm/arm/right_finger", "RightArm/arm/left_finger", "RightArm/arm/right_finger",
         "PolicyPlate", "PolicyBin")


def value_text(value):
    if isinstance(value, float):
        return round(value, 7)
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def composed(stage, env: str) -> dict:
    from pxr import Sdf, Usd
    out, materials = {}, set()
    generic = lambda p: str(Sdf.Path(p).ReplacePrefix(Sdf.Path(env), Sdf.Path("/ENV")))

    def record(prim):
        row = {"schemas": sorted(prim.GetAppliedSchemas()), "type": str(prim.GetTypeName())}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if name.startswith(("physics:", "physx")):
                row[name] = value_text(attr.Get())
        for rel in prim.GetRelationships():
            if rel.GetName().startswith("material:binding"):
                targets = rel.GetTargets()
                row[rel.GetName()] = {"targets": [generic(t) for t in targets],
                                      "strength": rel.GetMetadata("bindMaterialAs")}
                materials.update(str(t) for t in targets)
        out[generic(prim.GetPath())] = row

    for root in ROOTS:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{env}/{root}")):
            record(prim)
    for path in sorted(materials):
        record(stage.GetPrimAtPath(path))
    return out


def dump(args):
    from anj.assignment import load_config
    config = load_config(args.config)
    env_cfg = config["env"]
    pairs = len(env_cfg["_assets"]["pairs"])
    env_cfg.update(num_envs=args.num_envs, slot_pair_indices=[(7 * i) % pairs for i in range(args.num_envs)],
                   fast_authoring=args.mode == "new")
    if args.spawn_mode:  # timing probe, e.g. per_env_timed = the stock one-template-per-env spawn with timings
        env_cfg["spawn_mode"] = args.spawn_mode
    from anj.env import AnJDishEnv
    env = AnJDishEnv(env_cfg, config["curriculum"], load_bank=False, allow_unprepared=True, sample_observations=False)
    if args.timing_only:
        print("ANJ_AUTHORING_TIMING " + json.dumps({"num_envs": args.num_envs, "spawn_mode": args.spawn_mode,
                                                    "timings": env.timings}), flush=True)
        return
    from anj import stage_batch  # imports pxr: only after Isaac's AppLauncher (inside the env) has set it up
    import isaaclab.sim as sim_utils
    stage = sim_utils.get_current_stage()
    layer = stage.GetRootLayer()
    result = {"mode": args.mode, "num_envs": args.num_envs, "slot_pair_indices": env_cfg["slot_pair_indices"],
              "timings": env.timings, "envs": {}}
    for i in range(args.num_envs):
        root = f"/World/envs/env_{i}"
        result["envs"][str(i)] = {"composed": composed(stage, root),
                                  "specs": stage_batch.canonical(layer, root, root)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, default=str) + "\n")
    print("ANJ_AUTHORING_DUMP " + json.dumps({"out": str(args.out), "timings": env.timings}), flush=True)


def diff_dicts(a: dict, b: dict, prefix: str = "") -> list:
    out = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            out.append({"key": prefix + key, "old": a.get(key, "<missing>"), "new": b.get(key, "<missing>")})
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            out += diff_dicts(a[key], b[key], prefix + key + " / ")
        elif a[key] != b[key]:
            out.append({"key": prefix + key, "old": a[key], "new": b[key]})
    return out


def compare(args):
    old, new = (json.loads(Path(p).read_text()) for p in (args.old, args.new))
    if old["slot_pair_indices"] != new["slot_pair_indices"]:
        raise SystemExit("the two dumps used different scenes")
    diffs = {env: diff_dicts(old["envs"][env], new["envs"][env]) for env in old["envs"]}
    counts = {"envs": len(diffs), "composed_prims": sum(len(v["composed"]) for v in old["envs"].values()),
              "specs": sum(len(v["specs"]) for v in old["envs"].values()),
              "bindings": sum(1 for v in old["envs"].values() for row in v["composed"].values()
                              if "material:binding:physics" in row),
              "differences": sum(len(v) for v in diffs.values())}
    Path(args.out).write_text(json.dumps({"counts": counts, "differences": {k: v for k, v in diffs.items() if v},
                                          "timings": {"old": old["timings"], "new": new["timings"]}}, indent=1) + "\n")
    print("ANJ_AUTHORING_COMPARE " + json.dumps(counts), flush=True)
    if counts["differences"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--mode", choices=("old", "new"), required=True)
    d.add_argument("--num-envs", type=int, default=16)
    d.add_argument("--config", type=Path, default=HERE / "config/anj_v1.yaml")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--spawn-mode", choices=("unique", "per_env_timed", "stock"))
    d.add_argument("--timing-only", action="store_true", help="build and print timings, no dump")
    c = sub.add_parser("compare")
    c.add_argument("old", type=Path)
    c.add_argument("new", type=Path)
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "dump":
        dump(args)
    else:
        compare(args)


if __name__ == "__main__":
    import os
    import traceback
    code = 0
    try:
        main()
    except SystemExit as exit_:
        code = exit_.code if isinstance(exit_.code, int) else 1
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
