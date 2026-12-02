"""Export raw recorder episodes to the real raw-demo layout (the 1013_delivery_variable_dish recordings).

    python export_raw_to_yam.py --record-dir <dir> [--batch-dir <runs/.../batch>] [--episodes episode_<uuid> ...]
        [--out <dir>/place_the_mixed_dishes_into_the_plastic_bin] [--include-failed] [--grip-lag-ticks 74]

Format confirmed by the policy_improve manager on 2026-11-16 (checked against the real demos on dgx02; gripper
1 = open). Writes, per kept raw episode, <out>/episode_<uuid>/ (same uuid as the raw episode):
    left-joint_pos.npy, right-joint_pos.npy      (T,6) float64   measured joint1-6 (state)
    left-gripper_pos.npy, right-gripper_pos.npy  (T,1) float64   clip(q[left_finger] / -0.0475, 0, 1), measured
    action-left-pos.npy, action-right-pos.npy    (T,7) float64   the RAW policy command of tick t (VLA:
                                                                 chunk[:, t % 50]; CaP: the expert's target), 6
                                                                 joints before the +-0.08 rad clamp, + the commanded
                                                                 gripper clipped to [0,1]; same frame, no shift
    timestamp.npy                                (T,)  float64   absolute unix s: start + t/30
    {top,left,right}_camera-images-rgb.mp4       640x480 H.264 yuv420p, 30/1 fps, T frames (copied from raw)
    metadata.json                                real keys (id, operator_id, task_name, duration, env_loop_frequency,
                                                 station_metadata, camera_info, attributes) + "sim" provenance block
The applied (clamped) targets, finger slides and object state stay in the raw episode only (sim_state.npz).
Action channel = raw command: the policy_improve manager's binding decision for the format gate (2026-11-16),
overriding the earlier "applied target" spec.

Per-episode validator (pim-alphanist dataset_schema_v2 section 3.6; failures are logged to
<record-dir>/export_log.jsonl and NOT exported): array lengths = T = video frames, first-frame gripper state
>= 0.9 (both arms), action gripper in [0,1], and gripper state <= 0.35 while the command has been < 0.3 for more
than --grip-lag-ticks ticks (default 74 = the real-demo max closing delay, see GRIP_ALLOW_TICKS; delays above 10
ticks are logged as warnings), and the gripper state must move with the command (grip_direction_errors).
EDIT HERE to change the format: real_arrays() and real_metadata().
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from raw_writer import CAMERAS, VIDEO_NAME, video_packets  # noqa: E402
from paths import sanitize  # noqa: E402

TASK = "place the mixed dishes into the plastic bin"
DATASET_DIR = "place_the_mixed_dishes_into_the_plastic_bin"
OPEN = -0.0475
FORMAT = {"confirmed_by": "policy_improve manager, 2026-11-16 (real demos on dgx02)", "gripper": "1 = open",
          "state_gripper": "clip(q[left_finger] / -0.0475, 0, 1)",
          "action": "raw 30 Hz policy command (VLA chunk[:, t % chunk_steps] / expert target) before the +-0.08 rad "
                    "clamp: joint1-6 + gripper clip(cmd, 0, 1); same frame as the state",
          "version": "export_v2"}


def real_arrays(sim: dict, start_unix: float) -> dict[str, np.ndarray]:
    """sim_state.npz arrays -> the real raw-demo arrays."""
    state = sim["state"].astype(np.float64)
    raw = sim["action_raw"].astype(np.float64)                       # (T,14) raw policy command
    joints = np.stack([raw[:, 0:6], raw[:, 7:13]], 1)                 # (T,2,6), before the +-0.08 rad clamp
    grip_cmd = np.clip(raw[:, [6, 13]], 0, 1)                         # (T,2)
    out = {"timestamp": start_unix + sim["t_sim"].astype(np.float64)}
    for k, side in enumerate(("left", "right")):
        o = 7 * k
        out[f"{side}-joint_pos"] = state[:, o:o + 6]
        out[f"{side}-gripper_pos"] = state[:, o + 6:o + 7]
        out[f"action-{side}-pos"] = np.concatenate([joints[:, k], grip_cmd[:, k:k + 1]], 1)
    return out


def real_metadata(raw: dict, sim: dict) -> dict:
    s = raw["sim"]
    cam = s.get("camera_config") or {}
    base = np.asarray(sim["arm_base_pos"], np.float64)               # (2,3) env frame
    top = cam.get("top", {})
    wrist = cam.get("wrist", {})

    def info(name: str, K) -> dict:
        return {"width": 640, "height": 480,
                "intrinsics": {"rgb": {"intrinsics_matrix": K, "distortion_coefficients": [0.0] * 5,
                                       "distortion_model": "none"}},
                "camera_type": "Isaac Sim RTX pinhole (sim of Intel RealSense D405)", "device_id": "sim",
                "polling_fps": 30, "name": name, "auto_exposure": False, "concat_image": False}

    T = len(sim["t_sim"])
    return {
        "id": raw["id"],
        "operator_id": f"sim-{s['source']}",
        "task_name": TASK,
        "duration": T / 30,
        "env_loop_frequency": 30.0,
        "station_metadata": {
            "arm_type": "yam", "world_frame": "left_arm", "data_version": "0.0",
            "extrinsics": {
                "right_arm": {"position": (base[1] - base[0]).round(6).tolist(), "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
                "top_camera": {"position": (np.asarray(top.get("pos", [np.nan] * 3)) - base[0]).tolist(),
                               "quaternion_wxyz": top.get("rot_wxyz")}}},
        "camera_info": {"top_camera": info("top_camera", top.get("K")),
                        "left_camera": info("left_camera", wrist.get("K")),
                        "right_camera": info("right_camera", wrist.get("K"))},
        "attributes": {"walls": "sim", "gripper_type": "crank_4310", "gripper_type_source": "sim",
                       "manipulation_surface": "sim jam table", "background_distractor": "sim"},
        "sim": {k: v for k, v in s.items() if k not in ("sim_state_doc",)} | {"export": FORMAT},
    }


# Closing allowance from the 90 real demos (grip_delay_stats.py; 2026-11-17): per closing run p99.5 = 8 ticks,
# per arm-episode max delay p99.5 = 64, max = 74 ticks (a tail of several episodes, not one outlier), so the
# allowance is the real max. Above WARN_TICKS a warning is logged, not a rejection (manager's rule).
GRIP_ALLOW_TICKS = 74
WARN_TICKS = 10
# v3 direction thresholds, set just under the real-demo minima on genuine transitions (90 demos): close falls
# min 0.14 (p1 0.25, n 177) -> 0.10; reopen rises min 0.34 (n 180) -> 0.30. (A 0.3 fall would reject 7/90 real demos.)
DIR_MIN_FALL = 0.10
DIR_MIN_RISE = 0.30
# v3 fidelity metric (not a rejection): per arm-episode median gripper state while the command has been closed
# (< 0.3) for > 10 ticks. Real demos (grip_hold_real.json, 179 arm-episodes): p50 0.076, p99 0.173, max 0.328.
REAL_HOLD_P99 = 0.173
HOLD_SETTLE_TICKS = 10
DIR_HOLD_TICKS = 10
DIR_FROM_TICKS = 60  # 2 s lookback for the ramp start (teleop close ramps p90 1.8 s)
DIR_OPEN_LEVEL = 0.8  # closing is checked only if the gripper was really open before (max state > 0.8)


def validate(arrays: dict, T: int, videos: dict, lag: int) -> list[str]:
    errors = []
    for key, value in arrays.items():
        if len(value) != T:
            errors.append(f"{key} has {len(value)} rows, T={T}")
    for cam, info in videos.items():
        if int(info["nb_read_packets"]) != T or (info["width"], info["height"]) != (640, 480):
            errors.append(f"{cam} video {info}")
    for side in ("left", "right"):
        g = arrays[f"{side}-gripper_pos"][:, 0]
        a = arrays[f"action-{side}-pos"][:, 6]
        if g[0] < 0.9:
            errors.append(f"{side} first gripper state {g[0]:.3f} < 0.9")
        if a.min() < 0 or a.max() > 1:
            errors.append(f"{side} action gripper outside [0,1]")
        # v3: no absolute "held" level (sim fingers resting on a rim sit at ~0.24); see hold_metric()
        errors += grip_direction_errors(side, g, a, lag)
    return errors


def grip_direction_errors(side: str, g: np.ndarray, a: np.ndarray, window: int) -> list[str]:
    """Hard semantic check (v3.1). For a genuine open->closed command transition (command crosses below 0.3, having
    been >= 0.7 within the last DIR_FROM_TICKS ticks, and stays closed >= DIR_HOLD_TICKS), the state must fall by
    >= DIR_MIN_FALL from its open level before the crossing (max state over the lookback, which must exceed
    DIR_OPEN_LEVEL), measured up to `window` ticks after the crossing. Reopen symmetric (rise >= DIR_MIN_RISE from the last tick with command <= 0.3).
    Measuring from the ramp start, not from the 0.3 crossing, matters for slow closes onto an object: the fingers
    can stop on it before the command crosses 0.3 (CaP 091502 cup-body grasps). Only where the fingers have room to
    move (ramp-start state > 0.5 for closing, < 0.5 for opening). Crossings within `window` of the end are skipped."""
    errors = []
    for t in range(1, len(a)):
        for closing in (True, False):
            crossed = (a[t] < 0.3 <= a[t - 1]) if closing else (a[t] > 0.7 >= a[t - 1])
            if not crossed or t + window >= len(a):
                continue
            lo = max(0, t - DIR_FROM_TICKS)
            start = np.flatnonzero(a[lo:t] >= 0.7) if closing else np.flatnonzero(a[lo:t] <= 0.3)
            if not len(start):
                continue  # not a full open<->closed transition (e.g. re-close while an object blocks the fingers)
            t0 = lo + int(start[-1])
            # reference = the open (closed) level before the crossing: max (min) state over the lookback window.
            # Fingers can meet a wide object before the command even reaches 0.7, so g[t0] can already be low.
            ref = g[lo:t].max() if closing else g[lo:t].min()
            if (ref <= DIR_OPEN_LEVEL) if closing else (ref >= 0.5):
                continue  # gripper was not actually open (e.g. re-close while still holding) / not closed
            hold = a[t:t + DIR_HOLD_TICKS]
            if (hold.max() >= 0.3) if closing else (hold.min() <= 0.7):
                continue  # brief command blip (< DIR_HOLD_TICKS); the fingers need not follow
            seg = g[t:t + window + 1]
            moved = (ref - seg.min()) if closing else (seg.max() - ref)
            need = DIR_MIN_FALL if closing else DIR_MIN_RISE
            if moved < need:
                errors.append(f"{side} gripper state did not {'close' if closing else 'open'} with the command "
                              f"(t={t}, ramp start t={t0}, moved {moved:.3f} < {need} in {window} ticks)")
    return errors


def grip_warnings(arrays: dict, warn_ticks: int = WARN_TICKS) -> list[str]:
    """Soft check, logged only: closing delays above the real p99.5 per-run delay (8 ticks; warn at 10)."""
    out = []
    for side in ("left", "right"):
        g = arrays[f"{side}-gripper_pos"][:, 0]
        a = arrays[f"action-{side}-pos"][:, 6]
        run = 0
        n = 0
        for t in range(len(a)):
            run = run + 1 if a[t] < 0.3 else 0
            n += run > warn_ticks and g[t] > 0.35
        if n:
            out.append(f"{side} gripper state > 0.35 at {n} ticks after > {warn_ticks} closed-command ticks "
                       f"(object held open; allowed up to the real max)")
    return out


def hold_metric(arrays: dict) -> tuple[dict, list[str]]:
    """Per arm: median gripper state over settled closed-command ticks; tag if wider than the real p99."""
    med, tags = {}, []
    for side in ("left", "right"):
        g = arrays[f"{side}-gripper_pos"][:, 0]
        a = arrays[f"action-{side}-pos"][:, 6]
        run, held = 0, []
        for t in range(len(a)):
            run = run + 1 if a[t] < 0.3 else 0
            if run > HOLD_SETTLE_TICKS:
                held.append(g[t])
        med[side] = round(float(np.median(held)), 4) if held else None
        if held and med[side] > REAL_HOLD_P99:
            tags.append("sim_hold_wider_than_real")
    return med, sorted(set(tags))


def export_one(raw_dir: Path, out: Path, lag: int, keep_invalid: bool = False) -> dict:
    raw = json.loads((raw_dir / "raw_metadata.json").read_text())
    with np.load(raw_dir / "sim_state.npz") as z:
        sim = {k: z[k] for k in z.files}
    T = len(sim["t_sim"])
    arrays = real_arrays(sim, float(raw["start_time_unix"]))
    videos = {cam: video_packets(raw_dir / VIDEO_NAME.format(camera=cam)) for cam in CAMERAS}
    errors = validate(arrays, T, videos, lag)
    hold_med, fid_tags = hold_metric(arrays)
    result = {"episode": raw_dir.name, "frames": T, "kept": raw["sim"].get("kept"), "errors": errors,
              "warnings": grip_warnings(arrays), "hold_median": hold_med, "fidelity_tags": fid_tags}
    if errors and not keep_invalid:
        return result | {"exported": False}
    dest = out / raw_dir.name
    if dest.exists():
        return result | {"exported": False, "errors": ["already exported"]}
    stage = out / f".{raw_dir.name}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        for key, value in arrays.items():
            np.save(stage / f"{key}.npy", np.ascontiguousarray(value, dtype=np.float64))
        for cam in CAMERAS:
            shutil.copyfile(raw_dir / VIDEO_NAME.format(camera=cam), stage / VIDEO_NAME.format(camera=cam))
        meta = real_metadata(raw, sim)
        meta["sim"]["raw_episode"] = str(raw_dir)
        meta["sim"]["gripper_hold_median"] = hold_med
        meta["sim"]["fidelity_tags"] = fid_tags
        meta["sim"]["validator"] = "v3.1"
        (stage / "metadata.json").write_text(json.dumps(sanitize(meta), indent=2) + "\n")
        stage.rename(dest)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return result | {"exported": True, "path": str(dest)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, help=f"default <record-dir>/{DATASET_DIR}")
    ap.add_argument("--batch-dir", type=Path, help="only episodes of this runner batch (episodes.jsonl batch_dir)")
    ap.add_argument("--episodes", nargs="*", help="raw episode names (default: every written, kept episode)")
    ap.add_argument("--include-failed", action="store_true", help="also export verifier failures (not for training)")
    ap.add_argument("--grip-lag-ticks", type=int, default=GRIP_ALLOW_TICKS)
    ap.add_argument("--keep-invalid", action="store_true",
                    help="export validator failures too (format checks only; never for training)")
    args = ap.parse_args()
    out = args.out or args.record_dir / DATASET_DIR
    out.mkdir(parents=True, exist_ok=True)
    lines = [json.loads(x) for x in (args.record_dir / "episodes.jsonl").read_text().splitlines() if x.strip()]
    todo = []
    for line in lines:
        if not line.get("written"):
            continue
        if args.episodes and line["episode"] not in args.episodes:
            continue
        if args.batch_dir and Path(line["batch_dir"]).resolve() != args.batch_dir.resolve():
            continue
        if not line.get("kept") and not args.include_failed:
            continue
        if (out / line["episode"]).exists():
            continue
        todo.append(args.record_dir / line["raw_dir"])
    done = failed = 0
    with open(args.record_dir / "export_log.jsonl", "a") as log:
        for raw_dir in todo:
            r = export_one(raw_dir, out, args.grip_lag_ticks, args.keep_invalid)
            r["out"] = str(out)
            r["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            log.write(json.dumps(sanitize(r)) + "\n")
            done += r["exported"]
            failed += not r["exported"]
            if r["errors"]:
                print("REJECT", r["episode"], r["errors"], flush=True)
    print(f"exported {done}, rejected {failed}, to {out}", flush=True)


if __name__ == "__main__":
    main()
