"""Round-3 sampling-weight files for the unique-episode dataset (alphanist/ft_round3_spec.md, 2026-11-20).

Groups come from the dataset's meta/pim_provenance.jsonl: real = origin real; expert = sim set an_j_1hour;
rs = every other sim set (the rs_final_manifest sets). One file per mix, meta/pim_weights_<mix>.json, in the format
openpi DataConfig.sample_weights reads: {"groups": [{"name", "share", "episodes"}]} plus informational fields.
Shares are by robot time; openpi draws frames with replacement at weight share / frames of the group.
  python make_r3_weights.py <dataset root>
"""
import json
import sys

RS_SETS = {"rs_vla_v1_recollect", "rs_vla_v1", "objrs_v1", "objrs_v1_recollect", "whimsy", "us05"}
EXPERT_SETS = {"an_j_1hour"}
MIXES = {  # file suffix -> shares real / rs / expert
    "r50_rs25_x25": (0.5, 0.25, 0.25),   # A stage 1, C
    "r50_x50": (0.5, 0.0, 0.5),          # A stage 2
    "r25_rs375_x375": (0.25, 0.375, 0.375),  # B stage 1
    "r25_x75": (0.25, 0.0, 0.75),        # B stage 2
}
EXPECTED = {"real": (90, 261251), "rs": (503, 495397), "expert": (1195, 108716)}  # episodes, frames (spec table)


def main():
    root = sys.argv[1]
    groups = {"real": [], "rs": [], "expert": []}
    frames = {"real": 0, "rs": 0, "expert": 0}
    for line in open(f"{root}/meta/pim_provenance.jsonl"):
        p = json.loads(line)
        if p["origin"] == "real":
            g = "real"
        elif p.get("set") in EXPERT_SETS:
            g = "expert"
        elif p.get("set") in RS_SETS:
            g = "rs"
        else:
            sys.exit(f"episode {p['episode_index']}: unknown set {p.get('set')!r}")
        if p.get("repeat", 0):
            sys.exit(f"episode {p['episode_index']} is a repeat; round 3 uses unique episodes")
        groups[g].append(p["episode_index"])
        frames[g] += p["frames"]
    got = {g: (len(groups[g]), frames[g]) for g in groups}
    if got != EXPECTED:
        sys.exit(f"groups {got} != spec {EXPECTED}")
    out = {}
    for mix, shares in MIXES.items():
        doc = {"mix": mix, "by": "robot time (frames at 30 Hz)",
               "groups": [{"name": g, "share": s, "episodes": groups[g], "frames": frames[g],
                           "hours": round(frames[g] / 108000, 3)} for g, s in zip(("real", "rs", "expert"), shares)]}
        path = f"{root}/meta/pim_weights_{mix}.json"
        json.dump(doc, open(path, "w"), indent=1)
        out[mix] = {g["name"]: g["share"] for g in doc["groups"]}
    print(json.dumps({"groups": {g: {"episodes": n, "frames": f, "hours": round(f / 108000, 3)} for g, (n, f) in got.items()},
                      "mixes": out}, indent=1))


if __name__ == "__main__":
    main()
