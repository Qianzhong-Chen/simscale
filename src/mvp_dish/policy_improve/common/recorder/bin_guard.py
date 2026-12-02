"""First-frame bin render guard for record_runner.py: a thin wrapper around the ONE shared detector,
src/mvp_dish/policy_improve/common/bin_colour_check.py (pim-object; installed verbatim; its sha256 goes into every
verdict). This file holds no detector logic: thresholds, polygon and colour classes are the detector's; v2 only
classifies the detector's existing warn.

Failure it catches: the SAM 3D bins' UsdPrimvarReader for displayColor has no fallback, so a start-up primvar-bind
failure makes every bin in that Isaac process render wrong, on every camera, from frame 0 to the end:
  * v1 bins (no fallback): solid black (rs_vla_v1 obj1_b0 / obj4_b0, objrs_v1 yieldcheck/obj1_b0, the 11-16 eval);
  * v2 bins (*_sam3d_v2.usd, fallback = mean vertex colour): a flat, darker, untextured colour (cap_085952_v5
    collect_v5a/obj2-3_b1: crate frame-0 coloured 0.145-0.821 on the runner's own frames, 0.048-0.617 decoded from
    the H.264 mp4; normal crates >= 0.845 on runner frames, >= 0.828 from mp4, 160 episodes).

The runner calls first_frame_gate() on every env's tick-0 top-camera frame (calibrated RGB, the frame the policy sees
and the recorder would write as frame 0) before anything is recorded. Per env verdict:
    black  detector black (floor dark > 0.5 and bin-coloured < 0.1)
    flat   detector warn with a real measurement: n_px > 0, coloured not None, no reason (= bin floor in view and
           bin-coloured < 0.5): a flat / untextured / wrong-colour bin
    warn   detector warn without a measurement ("bin floor not in view", or the detector could not run)
    ok     none of the above
Mode abort: any black or flat env -> write <output-dir>/bin_guard_abort.json, exit EXIT_CODE (75); record_drive.py
moves the batch to runs/<run>/superseded_black_bins/ and reruns it. warn never aborts. Mode warn: log and record
everything. Every recorded episode gets sim.render_check = {"bin_guard": {...}} (with its verdict).
Because a bind failure hits every bin of the process, one black/flat env is enough to reject the whole process; a
single flat env's coloured can stay above 0.5 (0.82 seen) while its siblings fall below.

No Isaac imports (numpy; the detector imports cv2). Runner frames are RGB (Isaac "rgb" annotator; the runner itself
converts RGB->BGR before cv2.imwrite), so the runner uses channel_order="rgb" -> bin_colour_check(..., bgr=False).
"""
from __future__ import annotations

import hashlib
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

COMMON = Path(__file__).resolve().parents[1]  # src/mvp_dish/policy_improve/common (the shared detector lives here)
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))
from bin_colour_check import WARN_COLOURED_FRAC, bin_colour_check  # noqa: E402

GUARD_VERSION = "bin_guard v2 (2026-11-17)"
EXIT_CODE = 75  # EX_TEMPFAIL: black or flat bin at frame 0, nothing recorded; record_drive.py retries the batch
MODES = ("abort", "warn", "off")
ABORT_VERDICTS = ("black", "flat")
DETECTOR_FILE = COMMON / "bin_colour_check.py"
DETECTOR = str(DETECTOR_FILE.relative_to(Path(__file__).resolve().parents[5]))  # repo-relative (CLAUDE.md)
DETECTOR_SHA256 = hashlib.sha256(DETECTOR_FILE.read_bytes()).hexdigest()
FIELDS = ("verdict", "black", "warn", "flat", "dark", "coloured", "texture", "n_px", "poly")  # kept in render_check (flat/texture: detector v3)


def ros_camera(top: dict) -> dict:
    """Top camera as the detector expects it: pos (env frame), rot_wxyz camera->env in the ROS convention, K.

    record_drive passes --camera-config (convention "ros"); without it the runner uses the pinned OpenGL pose.
    """
    convention = top.get("convention", "ros")
    w, x, y, z = (float(v) for v in top["rot_wxyz"])
    if convention == "ros":
        quat = [w, x, y, z]
    elif convention == "opengl":  # q_ros = q_gl * (0, 1, 0, 0): 180 deg about the camera x axis (y, z flip)
        quat = [-x, w, z, -y]
    else:
        raise ValueError(f"unsupported camera convention {convention!r}")
    return {"pos": [float(v) for v in top["pos"]], "rot_wxyz": quat,
            "K": np.asarray(top["K"], dtype=float).reshape(3, 3).tolist(), "convention": "ros"}


def scene_bins(scene: dict) -> list[dict]:
    """Every bin of a scene. The reset-manager schema has exactly one `bin` dict; a `bins` list is also accepted."""
    return list(scene["bins"]) if isinstance(scene.get("bins"), list) else [scene["bin"]]


def classify(result: dict) -> str:
    """black / flat / warn / ok for one detector result (see the module docstring)."""
    if result.get("black"):
        return "black"
    if result.get("warn"):
        measured = (result.get("n_px") or 0) > 0 and result.get("coloured") is not None and "reason" not in result
        return "flat" if measured else "warn"
    return "ok"


def check_bin(frame: np.ndarray, scene: dict, top_cam: dict, channel_order: str = "rgb") -> dict:
    """Detector verdict for one env's frame-0 top-camera image (all bins of the scene).

    Returns the detector fields (black, warn, dark, coloured, n_px, poly; reason when it gave one), bin_asset_id and
    the guard verdict (black / flat / warn / ok). If the detector cannot run (no bin opening, unsupported camera, ...)
    the result is a warn with a reason, never black or flat: an unverifiable frame does not abort a batch.
    """
    if channel_order not in ("rgb", "bgr"):
        raise ValueError(f"channel_order must be 'rgb' or 'bgr', not {channel_order!r}")
    out = []
    for entry in scene_bins(scene):
        try:
            result = bin_colour_check(frame, entry, ros_camera(top_cam), bgr=channel_order == "bgr")
        except Exception as exc:  # noqa: BLE001 - report, do not abort
            result = {"black": False, "warn": True, "reason": f"detector error: {type(exc).__name__}: {exc}",
                      "dark": None, "coloured": None, "n_px": 0}
        kept = {key: result[key] for key in (*FIELDS, "reason") if key in result}
        out.append({"verdict": classify(kept), **kept, "bin_asset_id": entry.get("asset_id")})
    if len(out) == 1:
        return out[0]
    rank = ("black", "flat", "warn", "ok")
    worst = min(out, key=lambda r: rank.index(r["verdict"]))
    return {**worst, "black": any(r["black"] for r in out), "warn": any(r["warn"] for r in out), "bins": out}


def evaluate_envs(frames, scenes, top_cams, channel_order: str = "rgb") -> tuple[bool, list[dict]]:
    """(all_ok, results): all_ok is False when any env's bin is black or flat; top_cams is one dict or one per env."""
    cams = top_cams if isinstance(top_cams, (list, tuple)) else [top_cams] * len(scenes)
    if not len(frames) == len(scenes) == len(cams):
        raise ValueError(f"{len(frames)} frames, {len(scenes)} scenes, {len(cams)} cameras")
    results = [dict(check_bin(frame, scene, cam, channel_order), env_index=i)
               for i, (frame, scene, cam) in enumerate(zip(frames, scenes, cams))]
    return not any(r["verdict"] in ABORT_VERDICTS for r in results), results


def render_check(result: dict | None, mode: str) -> dict:
    """The episode's sim.render_check block (small: detector fields + verdict + provenance)."""
    guard = {"detector": DETECTOR, "detector_sha256": DETECTOR_SHA256, "guard": GUARD_VERSION,
             "frame": 0, "camera": "top", "mode": mode, "checked": result is not None}
    if result is not None:
        guard.update({key: result.get(key) for key in FIELDS})
        guard.update({key: result[key] for key in ("reason", "bins") if key in result})
    return {"bin_guard": guard}


def _scene_label(scene: dict) -> str:
    source = scene.get("source") or {}
    label = str(source.get("scene_id") or "?")
    return f"{label}#{source['repeat']}" if source.get("repeat") is not None else label


def first_frame_gate(frames, scenes, top_cams, mode: str = "abort", channel_order: str = "rgb") -> dict:
    """The runner's decision for one batch. Returns
        abort (bool), exit_code (75 on abort, else 0), all_ok, black_envs, flat_envs, abort_envs (black + flat),
        warn_envs (not in view / detector error only), results (per env), render_checks (per env, the
        sim.render_check block), lines (log lines, one per black/flat/warn env + a summary).
    frames may be None when mode is "off" (nothing is rendered or checked).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    n = len(scenes)
    if mode == "off":
        return {"mode": mode, "abort": False, "exit_code": 0, "all_ok": None, "black_envs": [], "flat_envs": [],
                "abort_envs": [], "warn_envs": [], "results": [None] * n,
                "render_checks": [render_check(None, mode) for _ in range(n)],
                "lines": [f"BIN_GUARD OFF ({GUARD_VERSION}): frame-0 bins not checked"]}
    all_ok, results = evaluate_envs(frames, scenes, top_cams, channel_order)
    by = {v: [r["env_index"] for r in results if r["verdict"] == v] for v in ("black", "flat", "warn")}
    abort_envs = sorted(by["black"] + by["flat"])
    abort = mode == "abort" and bool(abort_envs)
    lines = []
    for i in by["black"]:
        r = results[i]
        lines.append(f"BIN_GUARD BLACK env {i:02d} scene {_scene_label(scenes[i])} bin {r['bin_asset_id']}: "
                     f"dark {r['dark']} > 0.5 and coloured {r['coloured']} < 0.1 on {r['n_px']} floor px")
    for i in by["flat"]:
        r = results[i]
        lines.append(f"BIN_GUARD FLAT env {i:02d} scene {_scene_label(scenes[i])} bin {r['bin_asset_id']}: "
                     f"coloured {r['coloured']} < {WARN_COLOURED_FRAC} (flat/untextured bin), dark {r['dark']}, "
                     f"{r['n_px']} floor px")
    for i in by["warn"]:
        r = results[i]
        lines.append(f"BIN_GUARD WARN env {i:02d} scene {_scene_label(scenes[i])} bin {r['bin_asset_id']}: "
                     f"{r.get('reason') or 'unclassified warn'} (dark {r['dark']}, coloured {r['coloured']}, "
                     f"n_px {r['n_px']}); not aborting")
    verdict = (f"ABORT exit {EXIT_CODE}, nothing recorded" if abort else
               "BLACK/FLAT but mode=warn, recording anyway" if abort_envs else "PASS")
    lines.append(f"BIN_GUARD {verdict}: black {len(by['black'])}/{n} {by['black']} flat {len(by['flat'])}/{n} "
                 f"{by['flat']} warn {len(by['warn'])}/{n} {by['warn']} mode={mode} "
                 f"({GUARD_VERSION}; {DETECTOR} sha256 {DETECTOR_SHA256[:12]})")
    return {"mode": mode, "abort": abort, "exit_code": EXIT_CODE if abort else 0, "all_ok": all_ok,
            "black_envs": by["black"], "flat_envs": by["flat"], "abort_envs": abort_envs, "warn_envs": by["warn"],
            "results": results, "render_checks": [render_check(r, mode) for r in results], "lines": lines}


def abort_record(decision: dict, scenes, context: dict | None = None) -> dict:
    """Content of <output-dir>/bin_guard_abort.json (the runner writes it through paths.sanitize)."""
    return {
        "guard": GUARD_VERSION, "detector": DETECTOR, "detector_sha256": DETECTOR_SHA256,
        "mode": decision["mode"], "exit_code": decision["exit_code"],
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "time_unix": time.time(),
        "num_envs": len(scenes), "abort_envs": decision["abort_envs"], "black_envs": decision["black_envs"],
        "flat_envs": decision["flat_envs"], "warn_envs": decision["warn_envs"],
        "recorded": "nothing: the guard runs before the BatchRecorder (raw dirs, episodes.jsonl), the review videos, "
                    "the policy connection and --save-first-frames",
        "envs": [{"env_index": i, "scene": _scene_label(scene), **(decision["results"][i] or {})}
                 for i, scene in enumerate(scenes)],
        "process": {"pid": os.getpid(), "host": socket.gethostname(), "argv": list(sys.argv),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), **(context or {})},
    }
