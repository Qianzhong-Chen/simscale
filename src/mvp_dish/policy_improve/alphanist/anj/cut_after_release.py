"""Cut exported recorder episodes around the final release (pim-alphanist, 2026-11-18; the user: "cut after release",
then "try cut 0.3s" earlier = --end-offset -9). Reads real-format episodes (export_raw_to_yam.py output) and writes
NEW trimmed episodes; the input is not modified and the recorder code is not touched.

    ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/alphanist/anj/cut_after_release.py \
        --src <record_dir>/place_the_mixed_dishes_into_the_plastic_bin \
        --out <new_dir>/place_the_mixed_dishes_into_the_plastic_bin [--end-offset -9] [--episodes episode_<id> ...]

Cut rule (frames are 30 Hz ticks; end inclusive):
  * active arm = the arm whose gripper command (action-<arm>-pos[:, 6], 1 = open) goes below 0.5 (holds); the
    episode must be a verifier pass (sim.verifier_status == "pass": the dish ends inside the bin);
  * r = the final release: the first frame after the active arm's last held frame (command < 0.5) at which the
    command is back >= 0.5 (it rises past 0.5);
  * base end = r + K, K = the first frame after r with gripper STATE (<arm>-gripper_pos) >= 0.9, capped at 15 frames
    (0.5 s), never past a re-close (a command < 0.5 after r ends the cut at the frame before) or the last frame;
  * end = base end + --end-offset (default 0; the approved collection setting is -9 = 0.3 s earlier).
Keep checks (an episode that fails one is DROPPED with its reason, not written):
  * inside at the cut frame (on by default; --no-inside-check): the dish is already inside the bin at frame `end` by
    the runner's verifier containment rule (reset_manager.geometry.bin_opening_containment with the task contract's
    bin_opening_rule tolerances and the runner's height window table + 0.002..0.4 m), evaluated on that tick's object
    pose from the raw sim_state.npz (sim.raw_episode);
  * the validator (export_raw_to_yam.validate, v3.1) re-run on the trimmed arrays and videos.
Every array is sliced to [0, end]; all three camera videos are re-encoded to exactly end + 1 frames with the
recorder's encoder (raw_writer.ENCODER_ARGS: H.264 Constrained Baseline, no B-frames, yuv420p, 30/1, GOP 30).
metadata.json: duration = (end + 1) / 30, sim.num_frames = end + 1, sim.cut_after_release = {rule (incl. the offset),
r, base_end, end_offset, end, frames_before_release, active arm, gripper command/state at the end, inside check,
original frames/duration, source episode, validator result, git commit of this code}.
Prints CUT / DROP / FAIL lines and a summary; appends every row to <out>/../cut_log.jsonl; exit 1 only on errors.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDER = HERE.parents[1] / "common" / "recorder"
REPO = HERE.parents[4]
for _p in (RECORDER, REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from export_raw_to_yam import GRIP_ALLOW_TICKS, grip_warnings, hold_metric, validate  # noqa: E402
from paths import sanitize  # noqa: E402
from raw_writer import CAMERAS, ENCODER_ARGS, VIDEO_NAME, video_packets  # noqa: E402

RELEASE_LEVEL = 0.5
OPEN_LEVEL = 0.9
MAX_AFTER = 15  # frames (0.5 s at 30 Hz)
BASE_RULE = ("r = first frame after the active arm's last held frame (gripper command < 0.5) where the command is "
             ">= 0.5; base end = r + K, K = first frame after r with gripper state >= 0.9, capped at 15 frames, never "
             "past a re-close (command < 0.5) or the last frame; verifier pass required (dish ends inside the bin)")


class Drop(Exception):
    """An episode filtered out by a keep check (reason in the message); not an error."""


def rule_text(end_offset: int, inside_check: bool) -> str:
    text = f"{BASE_RULE}; end = base end {end_offset:+d} frames ({end_offset / 30:+.2f} s), inclusive"
    if inside_check:
        text += ("; kept only if the dish is inside the bin at frame end (runner verifier containment rule on the raw "
                 "sim_state.npz object pose) and the trimmed episode passes validator v3.1")
    return text


def cut_point(arrays: dict, end_offset: int = 0) -> dict:
    """The cut for one episode's arrays (see the module rule); raises ValueError when there is no final release."""
    holds = {s: np.flatnonzero(arrays[f"action-{s}-pos"][:, 6] < RELEASE_LEVEL) for s in ("left", "right")}
    held = [s for s in holds if len(holds[s])]
    if not held:
        raise ValueError("no gripper hold (command < 0.5) on either arm")
    arm = max(held, key=lambda s: holds[s][-1])  # the arm that held last
    cmd = arrays[f"action-{arm}-pos"][:, 6]
    state = arrays[f"{arm}-gripper_pos"][:, 0]
    T = len(cmd)
    r = int(holds[arm][-1]) + 1
    if r >= T:
        raise ValueError(f"{arm} gripper is still commanded closed at the last frame (no release)")
    assert cmd[r] >= RELEASE_LEVEL > cmd[r - 1]
    base = min(r + MAX_AFTER, T - 1)
    opened = np.flatnonzero(state[r + 1:base + 1] >= OPEN_LEVEL)
    if len(opened):
        base = r + 1 + int(opened[0])
    reclose = np.flatnonzero(cmd[r + 1:base + 1] < RELEASE_LEVEL)
    if len(reclose):
        base = r + int(reclose[0])  # the frame before the re-close
    end = base + int(end_offset)
    if not 0 < end < T:
        raise ValueError(f"end {end} (base {base} {end_offset:+d}) outside the episode (T={T})")
    return {"active_arm": arm, "r": r, "base_end": base, "end_offset": int(end_offset), "end": end,
            "K": base - r, "frames_before_release": r - end, "gripper_cmd_at_end": float(cmd[end]),
            "state_at_end": float(state[end]), "base_reached_open": bool(state[base] >= OPEN_LEVEL),
            "original_frames": T}


def containment_settings() -> dict:
    """The runner's inside_bin tolerances (task contract bin_opening_rule)."""
    from mvp_dish.real2sim.verifier.vectorized import DEFAULT_CONTRACT
    contract = json.loads(Path(DEFAULT_CONTRACT).read_text())
    rule = next(r for r in contract["required_outcomes"] if r["id"] == "inside_bin").get("bin_opening_rule", {})
    return {"penetration_tolerance_m": float(rule.get("penetration_tolerance_m", 0.010)),
            "rim_band_m": float(rule.get("rim_band_m", 0.005))}


def inside_at(scene: dict, sim_state: dict, frame: int, settings: dict) -> dict:
    """The runner's containment(i, j) (record_runner.py) for every object of the scene at tick `frame` (env frame)."""
    from mvp_dish.real2sim.reset_manager.geometry import bin_opening_containment
    b = scene["bin"]
    pos, quat = sim_state["obj_pos"][frame], sim_state["obj_quat"][frame]
    objs = [{"xyz": np.asarray(p, float).tolist(), "quat_wxyz": np.asarray(q, float).tolist(),
             "rings": e.get("outer_profile_m"), "local_bounds_m": e["local_bounds_m"]}
            for p, q, e in zip(pos, quat, scene["objects"])]
    out = []
    for j in range(len(objs)):
        status, flags, metrics = bin_opening_containment(objs, j, b["position_m"], float(b.get("yaw_rad", 0.0)),
                                                         b["opening"], **settings)
        z = float(pos[j][2])
        if status == "pass" and not (scene["table_z_m"] + .002 < z < scene["table_z_m"] + .4):
            status = "unknown"
        out.append({"instance_id": scene["objects"][j]["instance_id"], "status": status, "flags": flags,
                    "metrics": {k: float(v) for k, v in metrics.items() if np.isscalar(v)}})
    return {"frame": frame, "pass": all(o["status"] == "pass" for o in out), "objects": out}


def git_identity() -> dict:
    run = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty_tool": bool(run("status", "--porcelain", "--", str(Path(__file__).resolve())))}


def reencode(src: Path, dst: Path, frames: int) -> dict:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-frames:v", str(frames), "-an", *ENCODER_ARGS,
                    "-fps_mode", "passthrough", "-movflags", "+faststart", str(dst)], check=True)
    info = video_packets(dst)
    if int(info["nb_read_packets"]) != frames:
        raise RuntimeError(f"{dst.name}: {info['nb_read_packets']} frames after re-encode, expected {frames}")
    return info


def cut_episode(src: Path, out_root: Path, *, end_offset: int = 0, inside_check: bool = True,
                settings: dict | None = None, code: dict | None = None) -> dict:
    meta = json.loads((src / "metadata.json").read_text())
    sim = meta.get("sim", {})
    if sim.get("verifier_status") != "pass":
        raise Drop(f"verifier status {sim.get('verifier_status')!r} (the dish must end inside the bin)")
    arrays = {f.stem: np.load(f) for f in sorted(src.glob("*.npy"))}
    try:
        cut = cut_point(arrays, end_offset)
    except ValueError as error:
        raise Drop(f"cut: {error}") from None
    T = cut["end"] + 1
    inside = None
    if inside_check:
        with np.load(Path(sim["raw_episode"]) / "sim_state.npz") as z:
            state = {k: z[k] for k in ("obj_pos", "obj_quat")}
        inside = inside_at(sim["scene"], state, cut["end"], settings or containment_settings())
        if not inside["pass"]:
            raise Drop(f"dish not inside the bin at the cut frame {cut['end']}: "
                       f"{[(o['status'], o['flags']) for o in inside['objects']]}")
    dest = out_root / src.name
    if dest.exists():
        raise FileExistsError(f"{dest} exists")
    stage = out_root / f".{src.name}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        trimmed = {k: np.ascontiguousarray(v[:T], dtype=np.float64) for k, v in arrays.items()}
        for key, value in trimmed.items():
            np.save(stage / f"{key}.npy", value)
        videos = {cam: reencode(src / VIDEO_NAME.format(camera=cam), stage / VIDEO_NAME.format(camera=cam), T)
                  for cam in CAMERAS}
        errors = validate(trimmed, T, videos, GRIP_ALLOW_TICKS)
        if errors:
            raise Drop(f"validator v3.1 on the trimmed episode: {errors}")
        hold_med, tags = hold_metric(trimmed)
        meta["duration"] = T / 30
        sim["num_frames"] = T
        sim["cut_after_release"] = {
            "rule": rule_text(end_offset, inside_check), "tool": "src/mvp_dish/policy_improve/alphanist/anj/cut_after_release.py",
            **cut, "new_frames": T, "original_duration_s": cut["original_frames"] / 30, "new_duration_s": T / 30,
            "inside_check": inside, "source_episode": str(src), "validator": "v3.1", "validator_errors": errors,
            "warnings": grip_warnings(trimmed), **(code or git_identity()),
            "videos": {c: {k: v[k] for k in ("codec_name", "profile", "pix_fmt", "r_frame_rate", "nb_read_packets")}
                       for c, v in videos.items()},
            "encoder_args": list(ENCODER_ARGS)}
        sim["gripper_hold_median"] = hold_med
        sim["fidelity_tags"] = tags
        meta["sim"] = sim
        (stage / "metadata.json").write_text(json.dumps(sanitize(meta), indent=2) + "\n")
        stage.rename(dest)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"episode": src.name, **cut, "new_frames": T, "seconds": T / 30, "path": str(dest)}


def cut_many(eps: list[Path], out: Path, *, end_offset: int = 0, inside_check: bool = True,
             log_path: Path | None = None) -> list[dict]:
    """Cut episodes; every row gets status cut / drop / error and is appended to log_path (default <out>/../cut_log.jsonl)."""
    out.mkdir(parents=True, exist_ok=True)
    settings, code = containment_settings(), git_identity()
    rows = []
    for ep in eps:
        try:
            row = {"status": "cut", **cut_episode(ep, out, end_offset=end_offset, inside_check=inside_check,
                                                  settings=settings, code=code)}
        except Drop as reason:
            row = {"status": "drop", "episode": ep.name, "reason": str(reason)}
        except Exception as error:  # noqa: BLE001  report and continue
            row = {"status": "error", "episode": ep.name, "error": f"{type(error).__name__}: {error}"}
        print({"cut": "CUT", "drop": "DROP", "error": "FAIL"}[row["status"]] + " " + json.dumps(row), flush=True)
        rows.append(row)
    with open(log_path or out.parent / "cut_log.jsonl", "a") as log:
        for row in rows:
            log.write(json.dumps(sanitize(row)) + "\n")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="exported episodes (…/place_the_mixed_dishes_into_the_plastic_bin)")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the trimmed episodes")
    ap.add_argument("--episodes", nargs="*", help="episode folder names (default: all)")
    ap.add_argument("--end-offset", type=int, default=0, help="frames added to the base end (approved: -9 = 0.3 s)")
    ap.add_argument("--no-inside-check", dest="inside_check", action="store_false",
                    help="skip the dish-inside-the-bin check at the cut frame")
    args = ap.parse_args()
    if args.out.resolve() == args.src.resolve():
        sys.exit("--out must differ from --src (the input is never modified)")
    eps = sorted(p for p in args.src.glob("episode_*") if p.is_dir() and (not args.episodes or p.name in args.episodes))
    if not eps:
        sys.exit(f"no episodes under {args.src}")
    rows = cut_many(eps, args.out, end_offset=args.end_offset, inside_check=args.inside_check)
    n = {s: sum(r["status"] == s for r in rows) for s in ("cut", "drop", "error")}
    print(f"cut {n['cut']}, dropped {n['drop']}, errors {n['error']} of {len(rows)} episodes into {args.out}", flush=True)
    return 1 if n["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
