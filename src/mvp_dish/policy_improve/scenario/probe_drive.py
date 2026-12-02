"""Matched-eval driver on the NEW baseline instrument (pim-scenario).

Same instrument as `eval/20261116/jam_matched_10k_27eps_5trials`: its probe runner snapshot
(`runner_snapshot_run_probe.py`, sha256 below), gripper collision v2, 1/240 s physics (PROBE_SUBSTEPS=2), light
contact log, the same camera config / initial joints / CLI flags as eval_matched.py. Only the scene set and the
per-batch env cap differ. Nothing in the repo or the baseline folder is modified.

    ~/miniforge3/envs/yam_lab/bin/python probe_drive.py --run-dir <out> --scenes-dir <set> [--repeats 1]
        [--max-envs 15] [--port 8121]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # this checkout (portable)
MATCHED_CODE = REPO / "src/mvp_dish/real2sim/us_mix_dish_real"
BASELINE = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/20261116/"
                "jam_matched_10k_27eps_5trials")
RUNNER = BASELINE / "runner_snapshot_run_probe.py"
RUNNER_SHA256 = "62a722a3cd6b68032818f5653bec8c7204d8a8385bc2f88487cc2fe666c88c0c"
PY = Path.home() / "miniforge3/envs/yam_lab/bin/python"
ENV = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PROBE_SUBSTEPS="2", PROBE_LOG="light",
           PROBE_ROBOT_USD="/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/"
                           "yam_xdof_crankshaft_serrated_collision_v2.usd")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--scenes-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-envs", type=int, default=15)
    ap.add_argument("--port", type=int, default=8121)
    ap.add_argument("--episodes", nargs="*", help="scene ids (default: all in index.json)")
    args = ap.parse_args()
    if hashlib.sha256(RUNNER.read_bytes()).hexdigest() != RUNNER_SHA256:
        raise SystemExit(f"{RUNNER} changed; refusing to run on a different instrument")
    sys.path.insert(0, str(MATCHED_CODE))
    import eval_matched as em  # noqa: E402  (import only)

    em.MAX_ENVS = args.max_envs
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    cam, joints = run / "camera_config.json", run / "initial_joints.json"
    cam.write_text(json.dumps(em.camera_config(), indent=1))
    joints.write_text(json.dumps(em.initial_joints(), indent=1))
    sids = args.episodes or sorted(json.loads((args.scenes_dir / "index.json").read_text()))
    batches = em.plan_batches(sids, args.repeats, args.scenes_dir)
    (run / "plan.json").write_text(json.dumps({
        "checkpoint": "pi05_yam_delivery_variable_dish_full @ /nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000",
        "openpi_source": "openpi_30c9b45 durable export", "scenes_dir": str(args.scenes_dir),
        "runner": str(RUNNER), "runner_sha256": RUNNER_SHA256,
        "env": {k: ENV[k] for k in ("PROBE_SUBSTEPS", "PROBE_LOG", "PROBE_ROBOT_USD")},
        "batches": {n: {"rollouts": [f"{s}#{r}" for s, r in roll], "time_per_object_s": tpo}
                    for n, roll, tpo in batches}}, indent=1))
    rc = 0
    for name, rollouts, per_object in batches:
        out = run / name
        if (out / "summary_result.json").exists():
            print("SKIP", name, flush=True)
            continue
        scenes = []
        for sid, rep in rollouts:
            scene = json.loads((args.scenes_dir / f"{sid}.json").read_text())
            scene["source"]["repeat"] = rep
            scenes.append(scene)
        sf = run / f"{name}_scenes.json"
        sf.write_text(json.dumps({"scenes": scenes}, indent=1))
        cmd = [str(PY), str(RUNNER), "--num-envs", str(len(scenes)), "--scenes-file", str(sf),
               "--camera-config", str(cam), "--initial-joints", str(joints), "--adaptive-time-limit",
               "--time-limit-per-object", str(per_object), "--render-mode", "dense", "--settle-drift-action", "warn",
               "--save-first-frames", "--port", str(args.port), "--output-dir", str(out)]
        print("START", name, len(scenes), "envs", per_object, "s/object", flush=True)
        t0 = time.time()
        with open(run / f"{name}.log", "w") as fh:
            p = subprocess.run(cmd, cwd=REPO, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
        ok = p.returncode == 0 and (out / "summary_result.json").exists()
        counts = json.loads((out / "summary_result.json").read_text())["verifier_counts"] if ok else None
        print("DONE" if ok else "FAIL", name, p.returncode, f"{time.time() - t0:.0f}s", counts, flush=True)
        rc = rc or (0 if ok else 1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
