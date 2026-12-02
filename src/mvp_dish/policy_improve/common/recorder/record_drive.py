"""Recorded rollouts of a scene set on the baseline instrument (pim-scenario common/recorder).

Plans batches like eval_matched.py (scenes grouped by object count, <= --max-envs per batch), runs
record_runner.py once per batch (probe physics env of the 20261116 baseline), then exports the kept
episodes to the real raw-demo layout (export_raw_to_yam.py) unless --no-export.

    ~/miniforge3/envs/yam_lab/bin/python record_drive.py --record-dir <dir> --scenes-dir <scene set>
        [--episodes <scene ids>] [--repeats 1] [--max-envs 15] [--port 8121] [--run-name NAME]
        [--policy vla | py:<module|file.py>:<Class> [--expert-args JSON]] [--source RS|CaP|ALPHANIST]
        [--write all|success] [--time-limit-per-object S | --seconds S] [--no-record] [--no-export]
        [--bin-guard abort|warn|off] [--bin-guard-retries 1]

VLA runs connect to the shared serve_batched_policy.py server on --port (8121; never start your own). Output:
    <dir>/raw/episode_<uuid>/                          raw logs (always, unless --no-record)
    <dir>/episodes.jsonl                               one line per rollout (kept = verifier pass)
    <dir>/place_the_mixed_dishes_into_the_plastic_bin/  real raw-demo layout, kept episodes (export)
    <dir>/runs/<run-name>/{plan.json,<batch>/,<batch>.log,<batch>_scenes.json,...}  runner artifacts
    <dir>/runs/<run-name>/superseded_black_bins/<batch>_<unix time>/   a batch the runner's first-frame bin guard
                                                       aborted for a black or flat bin (exit 75; bin_guard_abort.json
                                                       + <batch>.log); the batch is rerun up to --bin-guard-retries
                                                       times, then FAIL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[5]  # this checkout (portable)
MATCHED_CODE = REPO / "src/mvp_dish/real2sim/us_mix_dish_real"
RUNNER = HERE / "record_runner.py"
PY = Path.home() / "miniforge3/envs/yam_lab/bin/python"
ENV = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PROBE_SUBSTEPS="2", PROBE_LOG="light",
           PROBE_ROBOT_USD="/nfs_us_2/david_chen/yamlab_assets/mvp_dish/robots/serrated/"
                           "yam_xdof_crankshaft_serrated_collision_v2.usd")
CKPT = "/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000"
CONFIG = "pi05_yam_delivery_variable_dish_full"
BIN_GUARD_EXIT = 75  # record_runner.py: a bin rendered black or flat at frame 0 (bin_guard.py); nothing recorded


def supersede_black_batch(run: Path, name: str) -> tuple[Path, list]:
    """Move a guard-aborted batch dir and its log to runs/<run>/superseded_black_bins/<batch>_<unix time>/.

    Returns (dest, the aborting envs): bin_guard v2 abort_envs (black + flat), else v1 black_envs.
    """
    out = run / name
    record = json.loads((out / "bin_guard_abort.json").read_text())
    envs = record.get("abort_envs", record.get("black_envs", []))
    dest = run / "superseded_black_bins" / f"{name}_{int(time.time())}"
    while dest.exists():
        dest = dest.with_name(dest.name + "_")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(dest))
    log = run / f"{name}.log"
    if log.exists():
        shutil.move(str(log), str(dest / log.name))
    return dest, envs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record-dir", type=Path, required=True)
    ap.add_argument("--scenes-dir", type=Path, required=True)
    ap.add_argument("--episodes", nargs="*", help="scene ids (default: all in index.json)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-envs", type=int, default=15)
    ap.add_argument("--port", type=int, default=8121)
    ap.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--policy", default="vla")
    ap.add_argument("--expert-args")
    ap.add_argument("--source", choices=("RS", "CaP", "ALPHANIST"))
    ap.add_argument("--write", choices=("all", "success"), default="all")
    ap.add_argument("--time-limit-per-object", type=float, help="override eval_matched's 45 s (1 obj) / 30 s")
    ap.add_argument("--seconds", type=float, help="fixed time limit per episode (disables per-object limits)")
    ap.add_argument("--policy-checkpoint", default=CKPT)
    ap.add_argument("--policy-config", default=CONFIG)
    ap.add_argument("--no-record", action="store_true", help="base runner behaviour (overhead reference)")
    ap.add_argument("--review-video", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--export", action=argparse.BooleanOptionalAction, default=True,
                    help="export kept episodes to the raw-demo layout after each batch")
    ap.add_argument("--bin-guard", choices=("abort", "warn", "off"), default="abort",
                    help="runner first-frame black-bin guard (record_runner --bin-guard); default abort")
    ap.add_argument("--bin-guard-retries", type=int, default=1,
                    help="reruns of a batch the bin guard aborted (exit 75) before it counts as FAIL; default 1")
    args = ap.parse_args()
    if args.bin_guard_retries < 0:
        ap.error("--bin-guard-retries must be >= 0")

    sys.path.insert(0, str(MATCHED_CODE))
    import eval_matched as em  # noqa: E402  (import only)

    em.MAX_ENVS = args.max_envs
    run = args.record_dir / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    cam, joints = run / "camera_config.json", run / "initial_joints.json"
    cam.write_text(json.dumps(em.camera_config(), indent=1))
    joints.write_text(json.dumps(em.initial_joints(), indent=1))
    sids = args.episodes or sorted(json.loads((args.scenes_dir / "index.json").read_text()))
    batches = em.plan_batches(sids, args.repeats, args.scenes_dir)
    runner_sha = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
    root = HERE.parents[4]  # the checkout this driver runs from; plan.json gets repo-relative paths (CLAUDE.md)
    rel = lambda s: s.replace(f"{root}/", "") if isinstance(s, str) else s  # noqa: E731
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    (run / "plan.json").write_text(json.dumps({
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "-uno")),
        "policy": rel(args.policy), "expert_args": args.expert_args,
        "checkpoint": f"{args.policy_config} @ {args.policy_checkpoint}" if args.policy == "vla" else None,
        "openpi_source": "openpi_30c9b45 durable export" if args.policy == "vla" else None,
        "scenes_dir": str(args.scenes_dir), "repeats": args.repeats, "record": not args.no_record,
        "write": args.write, "runner": rel(str(RUNNER)), "runner_sha256": runner_sha,
        "env": {k: ENV[k] for k in ("PROBE_SUBSTEPS", "PROBE_LOG", "PROBE_ROBOT_USD")},
        "time_override": {"per_object_s": args.time_limit_per_object, "fixed_s": args.seconds},
        "bin_guard": {"mode": args.bin_guard, "retries": args.bin_guard_retries, "abort_exit_code": BIN_GUARD_EXIT},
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
            scene.setdefault("source", {})
            scene["source"]["repeat"] = rep
            scene["source"]["scene_id"] = sid
            scene["source"]["scene_set"] = args.scenes_dir.name
            scenes.append(scene)
        sf = run / f"{name}_scenes.json"
        sf.write_text(json.dumps({"scenes": scenes}, indent=1))
        timing = (["--no-adaptive-time-limit", "--time-limit", str(args.seconds)] if args.seconds else
                  ["--adaptive-time-limit", "--time-limit-per-object",
                   str(args.time_limit_per_object or per_object)])
        cmd = [str(PY), str(RUNNER), "--num-envs", str(len(scenes)), "--scenes-file", str(sf),
               "--camera-config", str(cam), "--initial-joints", str(joints), *timing,
               "--render-mode", "dense", "--settle-drift-action", "warn",
               "--save-first-frames", "--port", str(args.port), "--output-dir", str(out),
               "--policy", args.policy, "--write", args.write, "--scene-set", args.scenes_dir.name,
               "--policy-checkpoint", args.policy_checkpoint, "--policy-config", args.policy_config]
        cmd += ["--no-record"] if args.no_record else ["--record-dir", str(args.record_dir)]
        if args.expert_args:
            cmd += ["--expert-args", args.expert_args]
        if args.source:
            cmd += ["--source", args.source]
        if args.review_video is not None:
            cmd += ["--review-video" if args.review_video else "--no-review-video"]
        cmd += ["--bin-guard", args.bin_guard]
        for attempt in range(args.bin_guard_retries + 1):
            if attempt:
                print("RETRY", name, f"{attempt}/{args.bin_guard_retries}", "after a bin guard abort", flush=True)
            print("START", name, len(scenes), "envs", flush=True)
            t0 = time.time()
            with open(run / f"{name}.log", "w") as fh:
                p = subprocess.run(cmd, cwd=REPO, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
            if p.returncode != BIN_GUARD_EXIT or not (out / "bin_guard_abort.json").exists():
                break
            dest, bad = supersede_black_batch(run, name)
            print("GUARD", name, f"black/flat bin at frame 0 in {len(bad)}/{len(scenes)} envs {bad};",
                  f"nothing recorded; moved to {dest}", flush=True)
        ok = p.returncode == 0 and (out / "summary_result.json").exists()
        counts = json.loads((out / "summary_result.json").read_text())["verifier_counts"] if ok else None
        print("DONE" if ok else "FAIL", name, p.returncode, f"{time.time() - t0:.0f}s", counts, flush=True)
        rc = rc or (0 if ok else 1)
        if ok and args.export and not args.no_record:
            e = subprocess.run([str(PY), str(HERE / "export_raw_to_yam.py"), "--record-dir", str(args.record_dir),
                                "--batch-dir", str(out)], capture_output=True, text=True)
            print("EXPORT", name, e.returncode, (e.stdout.strip().splitlines() or [""])[-1], flush=True)
            if e.returncode:
                print(e.stderr[-2000:], flush=True)
                rc = rc or 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
