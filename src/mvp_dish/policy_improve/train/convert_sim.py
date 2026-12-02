"""Convert the manifest's sim episodes to LeRobot with the openpi 30c9b45 converter, in incremental batches.

For each sim set, episodes not converted by an earlier batch are staged as symlinks and converted into
<out>/<batch>/sim_<set>/ (converter index = position in the sorted staged names), and
<out>/<batch>/sim_<set>/meta/pim_source.json records {set, batch, episodes (in index order)}.
CPU only (libx264 forced, no encoder benchmark, CUDA hidden), never pushes to the Hub.

  python convert_sim.py --manifest manifest_r3_combined.json --sim-root <tree with scenario/ and object/> \
      --out <lerobot_sim dir> --batch b0 --python <venv python> --converter <.../scripts/yam_data/convert_yam_data.py>
"""
import argparse
import glob
import json
import os
import subprocess

TASK_DIR = "place_the_mixed_dishes_into_the_plastic_bin"
SET_DIRS = {"rs_vla_v1": "scenario/rs_vla_v1", "cap_085952_v2": "scenario/cap_085952_v2",
            "cap_091502_v2": "scenario/cap_091502_v2", "objrs_v1": "object/objrs_v1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sim-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--converter", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    done = set()
    for f in glob.glob(f"{a.out}/*/sim_*/meta/pim_source.json"):
        d = json.load(open(f))
        done |= {(d["set"], n) for n in d["episodes"]}
    paths = {(e["set"], e["episode"]): e["path"] for e in man["sim_episodes"] if e.get("path")}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_LEROBOT_HOME=a.out)
    for s in sorted({e["set"] for e in man["sim_episodes"]}):
        names = sorted(e["episode"] for e in man["sim_episodes"] if e["set"] == s and (s, e["episode"]) not in done)
        if not names:
            print(f"{s}: nothing new")
            continue
        repo = f"{a.batch}/sim_{s}"
        if os.path.exists(f"{a.out}/{repo}"):
            raise SystemExit(f"{a.out}/{repo} exists; use a new batch tag")
        stage = f"{a.out}/_stage/{a.batch}/{s}"
        os.makedirs(stage)
        for n in names:
            src = paths.get((s, n))
            if not src:
                for cand in (f"{a.sim_root}/{SET_DIRS.get(s, s)}/{TASK_DIR}/{n}", f"{a.sim_root}/{s}/{TASK_DIR}/{n}"):
                    if os.path.isdir(cand):
                        src = cand
                        break
            assert src, f"missing raw {s}/{n}"
            os.symlink(src, f"{stage}/{n}")
        log = f"{a.out}/_stage/{a.batch}/convert_{s}.log"
        cmd = ["nice", "-n", "10", a.python, a.converter, "--yam-data-path", stage, "--repo-name", repo,
               "--language-instruction", "place the mixed dishes into the plastic bin", "--fps", "30",
               "--resize-size", "224", "--action-space", "abs_joint", "--encoder-name", "libx264",
               "--no-benchmark-encoders", "--max-workers", str(a.workers), "--no-push-to-hub"]
        with open(log, "w") as lf:
            rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        info = json.load(open(f"{a.out}/{repo}/meta/info.json"))
        assert rc == 0 and info["total_episodes"] == len(names), (s, rc, info["total_episodes"], len(names))
        json.dump({"set": s, "batch": a.batch, "episodes": names, "converter": a.converter},
                  open(f"{a.out}/{repo}/meta/pim_source.json", "w"), indent=1)
        print(f"{s}: converted {len(names)} episodes, {info['total_frames']} frames -> {a.out}/{repo}")


if __name__ == "__main__":
    main()
