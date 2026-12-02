"""Real reference for the rim-pinch hold test: the real plate grasps of the jam solo episodes (2026-11-16).

For every solo plate episode this decodes both arms' measured joints, gripper state and gripper command from the
episode MCAPs, resamples them to the 30 Hz control grid, and finds the SUCCESSFUL CARRY: the last interval in
which one gripper pinches the rim (opening < HOLD_POS_MAX at effort > HOLD_TRQ_MIN) for >= MIN_HOLD_S before
the plate ends in the bin. It writes, per plate:
  * the grasping arm, t_close (command starts closing), t_hold (fingers settled on the rim), t_open (release),
  * both arms' measured joints and the grasping gripper's measured opening on the 30 Hz grid over
    [t_close - PRE_S, t_open + POST_S]  -> replayed by rim_pinch_hold_test.py,
  * the real plate tilt during the carry from the top camera (see README "Real tilt from frames"), plus a contact
    sheet of the carry for a human check.

    ~/lab42/.venv/bin/python real_reference.py --out <dir>      (CPU; needs mcap + mcap_protobuf + cv2)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

REAL = Path("/nfs_us_2/david_chen/yam_station_eval/20261116/solo")
PLATES = {  # jam solo episode -> plate identity (metadata/first_frame_labels.json)
    "083126_773_c17f0a12": "navy_plate",
    "083715_320_91d749de": "sunflower_plate",
    "084235_847_2932afe5": "white_ring_plate",
    "084345_920_6fff822f": "mustard_plate_small",
    "084600_336_2c4e472e": "jade_plate",
    "084717_577_9d326633": "orange_plate_large",
    "084806_932_8723790b": "charcoal_plate",
    "084854_198_7e97ec87": "teal_saucer",
}
HZ = 30.0
# A real rim pinch reads almost fully closed (opening 0.01-0.07, same as closing on air), so a hold is
# detected from the gripper effort: the real crank_4310 gripper squeezes at its effort limit (~0.6) on a rim.
HOLD_POS_MAX = 0.30   # measured opening (1 = open) while pinching a rim
HOLD_TRQ_MIN = 0.15   # measured gripper effort while pinching (closed on air settles near 0)
OPEN_POS = 0.60       # the fingers were open before the close that starts the hold
MIN_HOLD_S = 0.8
PRE_S, POST_S = 1.5, 0.5
# Top-camera plate segmentation (HSV) for the tilt estimate; None = not measurable (white on white).
HSV = {
    "navy_plate": ((95, 80, 20), (130, 255, 160)),
    "charcoal_plate": ((0, 0, 0), (180, 90, 75)),
    "jade_plate": ((60, 60, 30), (95, 255, 200)),
    "teal_saucer": ((80, 80, 40), (100, 255, 230)),
    "mustard_plate_small": ((15, 90, 80), (35, 255, 255)),
    "orange_plate_large": ((5, 120, 90), (20, 255, 255)),
    "sunflower_plate": ((15, 70, 80), (35, 255, 255)),
    "white_ring_plate": None,
}


def decode(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[list, list]] = {}
    with open(path, "rb") as fh:
        for _, ch, msg, dec in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            t = dec.timestamp.seconds + dec.timestamp.nanos * 1e-9
            out.setdefault(ch.topic, ([], []))
            out[ch.topic][0].append(t)
            out[ch.topic][1].append(list(dec.position) + (list(dec.torque) if "gripper" in ch.topic else []))
    return {k: (np.asarray(v[0]), np.asarray(v[1])) for k, v in out.items()}


def resample(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    order = np.argsort(t)
    t, x = t[order], x[order]
    return np.stack([np.interp(grid, t, x[:, k]) for k in range(x.shape[1])], 1)


def hold_intervals(grip: np.ndarray, torque: np.ndarray) -> list[tuple[int, int]]:
    held = (grip < HOLD_POS_MAX) & (np.convolve(torque, np.ones(9) / 9, "same") > HOLD_TRQ_MIN)
    out, start = [], None
    for i, h in enumerate(held):
        if h and start is None:
            start = i
        if (not h or i == len(held) - 1) and start is not None:
            end = i if not h else i + 1
            if (end - start) / HZ >= MIN_HOLD_S:
                out.append((start, end))
            start = None
    return out


def plate_tilt(frame: np.ndarray, hsv_range, ref_ratio: float | None) -> tuple[float | None, float | None]:
    """Tilt from the segmented plate's ellipse: ratio = minor/major; tilt = arccos(ratio / ratio_at_rest)."""
    if hsv_range is None:
        return None, None
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(hsv_range[0]), np.array(hsv_range[1]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if cv2.contourArea(c) > 400 and len(c) >= 20]
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    (_, _), (a, b), _ = cv2.fitEllipse(c)
    ratio = min(a, b) / max(a, b)
    if ref_ratio is None:
        return None, ratio
    return float(np.degrees(np.arccos(np.clip(ratio / ref_ratio, 0, 1)))), ratio


def video_frames(path: Path, stamps: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    idx = [int(np.argmin(np.abs(stamps[:len(frames)] - t))) for t in times]
    return [frames[i] for i in idx]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sid, plate in PLATES.items():
        d = next(REAL.glob(f"*{sid}*"))
        seg = json.loads((d / "control_segments.json").read_text())
        t0 = next(s["timestamp"] for s in seg if s["mode"] == "policy")
        t1 = next(s["timestamp"] for s in seg if s["mode"] == "stopped")
        grid = np.arange(t0, t1, 1 / HZ)
        arms = {}
        for side in ("left", "right"):
            m = decode(d / f"{side}.mcap")
            g = resample(*m[f"/{side}-gripper-state"], grid)
            arms[side] = {
                "q": resample(*m[f"/{side}-robot-state"], grid),
                "grip": g[:, 0], "torque": g[:, 1],
                "cmd": resample(*m[f"/{side}-command-state"], grid),
            }
        cands = [(side, s, e) for side in arms for s, e in hold_intervals(arms[side]["grip"], arms[side]["torque"])]
        if not cands:
            summary[plate] = {"episode": sid, "error": "no hold interval"}
            continue
        side, s, e = max(cands, key=lambda c: c[2])  # the last hold to end = the carry into the bin
        grip = arms[side]["grip"]
        c = s
        while c > 0 and grip[c - 1] < OPEN_POS:  # back to where the fingers were last open
            c -= 1
        c = max(c, s - int(1.5 * HZ))  # a closing ramp is ~1 s; longer means re-tries with a half-open gripper
        lo, hi = max(0, c - int(PRE_S * HZ)), min(len(grid), e + int(POST_S * HZ))
        stamps = np.load(d / "top_camera-timestamp.npy").astype(float)
        stamps = stamps * (1e-9 if stamps[0] > 1e12 else 1.0)
        rest_frame = video_frames(d / "top_camera-images-rgb.mp4", stamps, grid[[max(0, c - 30)]])[0]
        _, ref_ratio = plate_tilt(rest_frame, HSV[plate], None)
        lift = min(e - 1, s + int(0.5 * HZ))  # tilt is read from 0.5 s after the pinch settles to the release
        carry_t = grid[lift:e]
        frames = video_frames(d / "top_camera-images-rgb.mp4", stamps, carry_t)
        tilts = [plate_tilt(f, HSV[plate], ref_ratio)[0] for f in frames]
        valid = [x for x in tilts if x is not None]
        sheet_idx = np.linspace(0, len(frames) - 1, 8).astype(int)
        sheet = np.concatenate([cv2.resize(frames[i], (320, 240)) for i in sheet_idx], 1)
        cv2.imwrite(str(args.out / f"carry_{plate}.jpg"), sheet)
        ref = {
            "episode": sid, "plate": plate, "arm": side, "hz": HZ,
            "t_close_s": (c - lo) / HZ, "t_hold_s": (s - lo) / HZ, "t_open_s": (e - lo) / HZ,
            "carry_s": (e - s) / HZ, "episode_time_of_close_s": (c) / HZ,
            "q_left": arms["left"]["q"][lo:hi].tolist(), "q_right": arms["right"]["q"][lo:hi].tolist(),
            "grip_left": arms["left"]["grip"][lo:hi].tolist(), "grip_right": arms["right"]["grip"][lo:hi].tolist(),
            "gripcmd_left": arms["left"]["cmd"][lo:hi, 6].tolist(),
            "gripcmd_right": arms["right"]["cmd"][lo:hi, 6].tolist(),
            "grip_while_held": float(np.median(arms[side]["grip"][s:e])),
            "torque_while_held": float(np.median(arms[side]["torque"][s:e])),
            "torque_left": arms["left"]["torque"][lo:hi].tolist(), "torque_right": arms["right"]["torque"][lo:hi].tolist(),
            "real_tilt_deg": tilts, "real_tilt_valid_frac": len(valid) / max(1, len(tilts)),
            "real_tilt_median_deg": float(np.median(valid)) if valid else None,
            "real_tilt_p90_deg": float(np.percentile(valid, 90)) if valid else None,
            "real_tilt_max_deg": float(np.max(valid)) if valid else None,
            "rest_ellipse_ratio": ref_ratio, "contact_sheet": str(args.out / f"carry_{plate}.jpg"),
        }
        (args.out / f"real_{plate}.json").write_text(json.dumps(ref))
        summary[plate] = {k: ref[k] for k in ("episode", "arm", "t_close_s", "t_hold_s", "t_open_s", "carry_s",
                                              "grip_while_held", "torque_while_held", "real_tilt_median_deg", "real_tilt_p90_deg",
                                              "real_tilt_max_deg", "real_tilt_valid_frac")}
        print(plate, json.dumps(summary[plate]))
    (args.out / "real_reference_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
