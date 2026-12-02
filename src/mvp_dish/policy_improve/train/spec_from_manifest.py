"""Turn producer manifests (objrs_v2_train_manifest.json, F7 manifest v3 variants) into a make_manifests_v2 spec.

Every string in a manifest that looks like ".../<set>/place_the_mixed_dishes_into_the_plastic_bin/episode_<uuid>" is
taken as one episode; the set is the folder above the task dir. A path that does not exist here is resolved by
(set, episode) under --root candidates (dgx01 copies of workstation paths). Episodes are deduplicated per manifest.
Nothing else (no globbing) decides membership. Writes the spec and prints per-set counts.
  python spec_from_manifest.py --tag v2_object --out spec.json \
      --run r2_object=objrs_v2_train_manifest.json [--run r3_combined=f7_v3_with_cap.json+objrs_v2_train_manifest.json] \
      --root /nfs_exp/.../data/sim_raw_s3 --root /nfs_data/.../sim_raw_s3 [--select-key default_set]
"""
import argparse
import hashlib
import json
import os
import re
import sys

TASK = "place_the_mixed_dishes_into_the_plastic_bin"
PAT = re.compile(r"^(.*/)?([^/]+)/" + TASK + r"/(episode_[^/]+)/?$")


def walk(x, out):
    if isinstance(x, dict):
        for v in x.values():
            walk(v, out)
    elif isinstance(x, list):
        for v in x:
            walk(v, out)
    elif isinstance(x, str):
        m = PAT.match(x)
        if m:
            out.append((m.group(2), m.group(3), x.rstrip("/")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True, help="run=manifest[+manifest...]")
    ap.add_argument("--root", action="append", default=[])
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--balance", action="append", default=[], help="run name whose 2 manifests get equal robot time")
    a = ap.parse_args()
    sets, runs, prov, problems = {}, {}, {}, []
    cache = {}
    for spec_run in a.run:
        run, mans = spec_run.split("=", 1)
        run_sets = []
        for mf in mans.split("+"):
            if mf not in cache:
                found = []
                walk(json.load(open(mf)), found)
                seen, items = set(), []
                for s, ep, p in found:
                    if (s, ep) in seen:
                        continue
                    seen.add((s, ep))
                    rp = p if os.path.isdir(p) else next((f"{r}/{s}/{TASK}/{ep}" for r in a.root
                                                          if os.path.isdir(f"{r}/{s}/{TASK}/{ep}")), None)
                    if rp is None:
                        problems.append(f"{mf}: {s}/{ep} not found here (listed as {p})")
                        continue
                    items.append((s, ep, rp))
                cache[mf] = items
                prov[mf] = {"sha256": hashlib.sha256(open(mf, "rb").read()).hexdigest(), "episodes": len(items)}
            for s, ep, rp in cache[mf]:
                sets.setdefault(s, {"paths": []})
                if rp not in sets[s]["paths"]:
                    sets[s]["paths"].append(rp)
                if s not in run_sets:
                    run_sets.append(s)
        if run in a.balance:
            mlist = mans.split("+")
            assert len(mlist) == 2, "--balance needs exactly 2 manifests for the run"
            groups = [sorted({s for s, _, _ in cache[m]}) for m in mlist]
            runs[run] = {"sets": run_sets, "balance": groups}
        else:
            runs[run] = run_sets
    if problems:
        print("\n".join(problems[:40]), file=sys.stderr)
        sys.exit(f"{len(problems)} episodes could not be resolved; no spec written")
    json.dump({"tag": a.tag, "seed": a.seed, "provenance": prov, "sets": sets, "runs": runs}, open(a.out, "w"), indent=1)
    print(json.dumps({"sets": {k: len(v["paths"]) for k, v in sets.items()}, "runs": runs, "provenance": prov}, indent=1))


if __name__ == "__main__":
    main()
