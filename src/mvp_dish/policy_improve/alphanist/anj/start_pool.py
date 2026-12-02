"""Start poses for both arms from real first frames: 90 teleop demos (row 0) + the jam-station eval start.

Each pool entry is one real frame: left and right joints (and grippers) from the SAME frame, so the arms keep their
real pairing. The 27 jam eval first frames share one pose (eval_matched.initial_joints: per-joint median), so they
collapse to one entry that is drawn with probability `jam_start_fraction` (the collection instrument starts there).
Static checks (layout independent): within USD joint limits, no link sample below the table plane, the two arms
apart. Layout-dependent object/bin clearance is checked at reset with `touches()` (as alphanist/arm_starts.py).

    python start_pool.py --write     # an_j_v1/start_pool_v1.npz + .json (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from anj import roots  # noqa: E402
from anj.fk import RobotFK, link_surface_points  # noqa: E402

TELEOP = "1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin"  # relative to DATA
JAM_MANIFEST = "mvp_dish/us_mix_dish_real/metadata/source_manifest.json"  # relative to ASSETS
ROBOT_USD = "mvp_dish/robots/serrated/yam_xdof_crankshaft_serrated_collision_v2.usd"
ARM_BASES = np.array([[0.2525, 0.305, 0.76], [0.2525, -0.305, 0.76]])  # yamlab/configs/robot/yam.yaml (left, right)
TABLE_Z = 0.7517
JOINTS = [f"joint{i}" for i in range(1, 7)]
FINGERS = ["left_finger", "right_finger"]
OPEN = -0.0475
POOL_NAME = "start_pool_v1.npz"
FK_NAME = "robot_fk_collision_v2.json"


def teleop_first_frames(data_root: Path | None = None) -> list[dict]:
    base = (data_root or roots.root("DATA")) / TELEOP
    rows = []
    for episode in sorted(glob.glob(str(base / "episode_*"))):
        e = Path(episode)
        row = {"source": "teleop_1013", "episode": e.name}
        for side in ("left", "right"):
            row[side] = np.load(e / f"{side}-joint_pos.npy")[0].astype(float).tolist()
            row[f"{side}_gripper"] = float(np.load(e / f"{side}-gripper_pos.npy")[0].ravel()[0])
        rows.append(row)
    return rows


def jam_first_frame() -> dict:
    """eval_matched.initial_joints(): the median first frame of the 27 jam episodes (they share one start)."""
    episodes = json.loads(roots.asset_path(JAM_MANIFEST).read_text())["episodes"]
    row = {"source": "jam_eval_initial_joints", "episode": f"median of {len(episodes)} jam first frames"}
    for side in ("left", "right"):
        row[side] = np.median([e["first_frame_state"][side]["joint_pos"] for e in episodes], 0).tolist()
        row[f"{side}_gripper"] = float(np.median([e["first_frame_state"][side]["gripper_pos"] for e in episodes]))
    row["spread_rad"] = {side: (np.ptp([e["first_frame_state"][side]["joint_pos"] for e in episodes], 0)).tolist()
                         for side in ("left", "right")}
    return row


def full_joint_vector(joints6, gripper) -> np.ndarray:
    """joint1..6 + both finger slides (instrument: to_finger(g) = OPEN * clip(g, 0, 1))."""
    finger = OPEN * float(np.clip(gripper, 0, 1))
    return np.concatenate([np.asarray(joints6, float), [finger, finger]])


def arm_points(fk: RobotFK, link_points: dict, q8: np.ndarray, side: int) -> np.ndarray:
    """(N, L*S, 3) env-frame surface proxies of one arm for joint vectors q8 (N, 8)."""
    names = JOINTS + FINGERS
    frames = fk.body_frames(q8, names)
    out = []
    for body, pts in link_points.items():
        T = frames[body]
        out.append(np.einsum("nij,sj->nsi", T[:, :3, :3], pts) + T[:, None, :3, 3])
    return np.concatenate(out, 1) + ARM_BASES[side]


def build_pool(data_root: Path | None = None, per_link: int = 24) -> tuple[dict, dict]:
    usd = roots.asset_path(ROBOT_USD)
    fk = RobotFK.from_usd(usd)
    link_points = link_surface_points(usd, fk.bodies, per_link)
    frames = teleop_first_frames(data_root) + [jam_first_frame()]
    limits = fk.joint_limits(JOINTS)
    joints = np.array([[r["left"], r["right"]] for r in frames])  # (N, 2, 6)
    grippers = np.array([[r["left_gripper"], r["right_gripper"]] for r in frames])
    q8 = np.stack([[full_joint_vector(joints[i, s], 1.0) for s in range(2)] for i in range(len(frames))])
    points = np.stack([arm_points(fk, link_points, q8[:, s], s) for s in range(2)], 1)  # (N, 2, P, 3)
    in_limits = ((joints >= limits[:, 0] - 1e-3) & (joints <= limits[:, 1] + 1e-3)).all((-1, -2))
    lowest = points[..., 2].min(-1)  # (N, 2)
    above_table = (lowest > TABLE_Z - 0.005).all(-1)
    gap = np.array([np.min(np.linalg.norm(points[i, 0][:, None] - points[i, 1][None], axis=-1)) for i in range(len(frames))])
    apart = gap > 0.03
    valid = in_limits & above_table & apart
    pool = {"joint_pos": joints.astype(np.float32), "gripper": grippers.astype(np.float32),
            "points": points.astype(np.float16), "valid": valid, "jam": np.array([r["source"].startswith("jam") for r in frames]),
            "arm_bases": ARM_BASES}
    manifest = {"format": "anj_start_pool_v1", "robot_usd": ROBOT_USD,
                "robot_sha256": hashlib.sha256(usd.read_bytes()).hexdigest(), "table_z": TABLE_Z,
                "joint_names": JOINTS, "surface_points_per_link": per_link, "links": list(link_points),
                "entries": [{"index": i, "source": r["source"], "episode": r["episode"], "valid": bool(valid[i]),
                             "in_limits": bool(in_limits[i]), "lowest_link_z": lowest[i].round(4).tolist(),
                             "arm_gap_m": round(float(gap[i]), 4), "left": r["left"], "right": r["right"],
                             "left_gripper": r["left_gripper"], "right_gripper": r["right_gripper"]}
                            for i, r in enumerate(frames)],
                "jam_spread_rad": frames[-1]["spread_rad"],
                "counts": {"teleop": len(frames) - 1, "jam": 1, "valid": int(valid.sum())}}
    return pool, manifest


class StartPool:
    """Pool loaded for reset sampling (NumPy or torch callers). Index = one real frame for both arms."""

    def __init__(self, path, jam_fraction: float = 1 / 3):
        data = np.load(path)
        self.joint_pos = data["joint_pos"]
        self.points = data["points"].astype(np.float32)
        self.valid = data["valid"].astype(bool)
        self.jam = data["jam"].astype(bool)
        self.jam_fraction = jam_fraction
        self.choices = np.flatnonzero(self.valid & ~self.jam)
        self.jam_choices = np.flatnonzero(self.valid & self.jam)
        if not len(self.choices):
            raise ValueError("start pool has no valid teleop frame")

    def draw(self, count: int, rng: np.random.Generator) -> np.ndarray:
        pick = self.choices[rng.integers(len(self.choices), size=count)]
        if len(self.jam_choices) and self.jam_fraction > 0:
            use_jam = rng.random(count) < self.jam_fraction
            pick[use_jam] = self.jam_choices[rng.integers(len(self.jam_choices), size=int(use_jam.sum()))]
        return pick

    def touches(self, index: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """Any surface sample of either arm inside any of the boxes low/high (N, K, 3)."""
        pts = self.points[index].reshape(len(index), -1, 3)
        inside = ((pts[:, :, None] >= low[:, None]) & (pts[:, :, None] <= high[:, None])).all(-1)
        return inside.any((1, 2))


def write_pool(out_dir: Path | None = None) -> Path:
    out_dir = out_dir or roots.an_j_dir()
    out = out_dir / POOL_NAME
    fk_out = out_dir / FK_NAME
    for path in (out, out.with_suffix(".json")):
        if path.exists():
            raise FileExistsError(f"{path} exists; write a new file")
    pool, manifest = build_pool()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **pool)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
    if not fk_out.exists():
        RobotFK.from_usd(roots.asset_path(ROBOT_USD)).save(fk_out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        path = write_pool()
        print(path, json.loads(path.with_suffix(".json").read_text())["counts"])
    else:
        _, manifest = build_pool()
        print(json.dumps(manifest["counts"]), [e["index"] for e in manifest["entries"] if not e["valid"]])
