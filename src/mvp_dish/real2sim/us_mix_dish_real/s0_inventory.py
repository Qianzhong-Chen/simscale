"""S0 inventory of the 2026-11-16 jam-station real VLA eval episodes.

Reads every episode under SOURCE (solo / success / fail), decodes the arm and
gripper MCAP streams without the market42 protobuf package, and writes one
source manifest: real outcome label, duration, camera frame counts, and the
measured joint/gripper state at the first top-camera frame.

Run with the lab42 venv (it has the `mcap` reader):
    ~/lab42/.venv/bin/python src/mvp_dish/real2sim/us_mix_dish_real/s0_inventory.py
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from mcap.reader import make_reader

SOURCE = Path("/nfs_us_2/david_chen/yam_station_eval/20261116")
ASSETS = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real")
MANIFEST = ASSETS / "metadata/source_manifest.json"
GROUPS = ("solo", "success", "fail")


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = value = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, i
        shift += 7


def proto_fields(buf: bytes) -> dict[int, list]:
    """Top-level protobuf fields: varints as int, length-delimited as bytes, fixed64 as float."""
    fields: dict[int, list] = {}
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value = struct.unpack_from("<d", buf, i)[0]
            i += 8
        elif wire == 2:
            size, i = _varint(buf, i)
            value = buf[i:i + size]
            i += size
        elif wire == 5:
            value = struct.unpack_from("<f", buf, i)[0]
            i += 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        fields.setdefault(number, []).append(value)
    return fields


def packed_doubles(value) -> list[float]:
    if isinstance(value, float):
        return [value]
    return list(struct.unpack(f"<{len(value) // 8}d", value))


def read_arm(path: Path, side: str) -> dict[str, np.ndarray]:
    """Joint positions (n,6), gripper position (m,), command positions (k,6) with log times in s."""
    out: dict[str, list] = {"joint_t": [], "joint": [], "grip_t": [], "grip": [], "cmd_t": [], "cmd": []}
    with path.open("rb") as handle:
        for _, channel, message in make_reader(handle).iter_messages():
            fields = proto_fields(message.data)
            t = message.log_time * 1e-9
            if channel.topic == f"/{side}-robot-state":
                out["joint_t"].append(t)
                out["joint"].append(packed_doubles(fields[2][0]))
            elif channel.topic == f"/{side}-gripper-state":
                out["grip_t"].append(t)
                out["grip"].append(packed_doubles(fields[2][0])[0])
            elif channel.topic == f"/{side}-command-state":
                out["cmd_t"].append(t)
                out["cmd"].append(packed_doubles(fields[2][0]))
    return {key: np.asarray(value) for key, value in out.items()}


def nearest(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def episode_record(group: str, folder: Path) -> dict:
    metadata = json.loads((folder / "metadata.json").read_text())
    policy = json.loads((folder / "policy_result.json").read_text())
    top_t = np.load(folder / "top_camera-timestamp.npy")
    record = {
        "episode_id": folder.name.removesuffix(".npy.mp4"),
        "group": group,
        "real_outcome": "success" if group in ("solo", "success") else "fail",
        "path": str(folder),
        "station_name": metadata["station_metadata"]["station_name"],
        "station_type": metadata["station_metadata"]["station_type"],
        "duration_s": metadata["duration"],
        "prompt": policy["prompt"],
        "action_count": policy["action_count"],
        "intervention_count": policy["intervention_count"],
        "stop_reason": policy["stop_reason"],
        "starting_position": policy["starting_position"],
        "cameras": {},
        "first_frame_state": {},
    }
    for camera in ("top", "left", "right"):
        stamps = np.load(folder / f"{camera}_camera-timestamp.npy")
        record["cameras"][camera] = {
            "video": str(folder / f"{camera}_camera-images-rgb.mp4"),
            "frames": int(len(stamps)),
            "span_s": float(stamps[-1] - stamps[0]),
            "first_t": float(stamps[0]),
        }
    t0 = float(top_t[0])
    for side in ("left", "right"):
        arm = read_arm(folder / f"{side}.mcap", side)
        j = nearest(arm["joint_t"], t0)
        g = nearest(arm["grip_t"], t0)
        record["first_frame_state"][side] = {
            "joint_pos": [round(float(v), 6) for v in arm["joint"][j]],
            "gripper_pos": round(float(arm["grip"][g]), 6),
            "joint_dt_s": round(float(arm["joint_t"][j] - t0), 4),
            "state_rate_hz": round(float((len(arm["joint_t"]) - 1) / (arm["joint_t"][-1] - arm["joint_t"][0])), 1),
            "gripper_min": round(float(arm["grip"].min()), 4),
            "gripper_max": round(float(arm["grip"].max()), 4),
        }
    return record


def main() -> None:
    episodes = []
    for group in GROUPS:
        for folder in sorted((SOURCE / group).iterdir()):
            episodes.append(episode_record(group, folder))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"source": str(SOURCE), "episodes": episodes}, indent=1))
    for row in episodes:
        left, right = row["first_frame_state"]["left"], row["first_frame_state"]["right"]
        print(f'{row["group"]:7s} {row["episode_id"][17:]:28s} {row["duration_s"]:6.1f}s '
              f'top={row["cameras"]["top"]["frames"]:4d} grip L/R={left["gripper_pos"]:.2f}/{right["gripper_pos"]:.2f} '
              f'Lj={np.round(left["joint_pos"], 2).tolist()}')
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
