"""Offline (CPU, no Isaac) dry run of a CaP expert: perfect joint tracking under the runner's +-0.08 rad / tick clamp,
objects kinematically attached to a closed gripper (plates re-hung below the pinch). Catches exceptions, IK dead
ends and phase-logic errors before a GPU smoke; it says nothing about contact physics.

    ~/miniforge3/envs/yam_lab/bin/python mock_run.py --scenes <scene.json|set dir> [--n 4] [--seconds 60]
        [--expert expert_085952.py:Cap085952] [--expert-args '{}']
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "common/recorder"))
import kinematics as K  # noqa: E402
from expert_api import load_expert  # noqa: E402

BASES = np.array([[0.2525, 0.305, 0.76], [0.2525, -0.305, 0.76]])
Q0 = {"left": [-0.197795, 0.47055, 0.967231, -0.71355, -0.291638, -0.316052],
      "right": [0.196269, 0.370985, 1.075952, -0.850118, 0.122644, 0.414473]}
JOINTS = [f"joint{k+1}" for k in range(6)] + ["left_finger", "right_finger"]


def yaw_quat(y):
    return np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--expert", default="expert_085952.py:Cap085952")
    ap.add_argument("--expert-args", default="{}")
    ap.add_argument("--dump", type=Path, help="save the expert's per-tick actions (n, T, 14) to this .npy")
    args = ap.parse_args()
    if args.scenes.is_dir():
        files = sorted(p for p in args.scenes.glob("*.json") if p.name != "index.json")[: args.n]
    else:
        files = [args.scenes] * args.n
    scenes = [json.loads(f.read_text()) for f in files]
    n = len(scenes)
    mod, _, cls = args.expert.rpartition(":")
    expert = load_expert(f"py:{HERE / mod}:{cls}", args.expert_args)
    lim = np.zeros((n, 2, 8, 2))
    lim[:, :, :6] = K.LIMITS
    lim[:, :, 6:] = [-0.0475, 0.0]
    init = np.zeros((n, 14), np.float32)
    init[:, 0:6], init[:, 7:13] = Q0["left"], Q0["right"]
    init[:, 6] = init[:, 13] = 1.0
    expert.reset(scenes, {"num_envs": n, "dt": 1 / 30, "joint_names": JOINTS, "joint_limits": lim,
                          "initial_state": init, "arm_base_pos": np.repeat(BASES[None], n, 0),
                          "time_limits_s": np.full(n, args.seconds), "env_origins": np.zeros((n, 3))})
    q = np.zeros((n, 2, 8))
    q[:, 0, :6], q[:, 1, :6] = Q0["left"], Q0["right"]
    q[:, :, 6:] = -0.0475
    pos = [np.array([o["position_m"] for o in s["objects"]], float) for s in scenes]
    for i, s in enumerate(scenes):
        pos[i][:, 2] = s["table_z_m"]
    quat = [np.array([yaw_quat(o["yaw_rad"]) for o in s["objects"]]) for s in scenes]
    attached = [dict() for _ in range(n)]  # obj j -> (arm k, rel 4x4)
    actions = []
    for tick in range(int(args.seconds * 30)):
        l6 = np.zeros((n, 2, 7))
        for i in range(n):
            for k in range(2):
                T = K.fk(q[i, k])
                l6[i, k, :3] = T[:3, 3] + BASES[k]
                l6[i, k, 3:] = K.mat_to_quat(T[:3, :3])
        priv = {"tick": tick, "t": tick / 30, "running": np.ones(n, bool), "joint_pos": q.copy(),
                "joint_vel": np.zeros_like(q), "link6_pose": l6,
                "objects": [{"ids": [o["instance_id"] for o in s["objects"]], "assets": [o["asset_id"] for o in s["objects"]],
                             "pos": pos[i].copy(), "quat": quat[i].copy(), "lin_vel": np.zeros_like(pos[i]),
                             "ang_vel": np.zeros_like(pos[i])} for i, s in enumerate(scenes)],
                "bins": [{"asset_id": s["bin"]["asset_id"], "pos": np.array(s["bin"]["position_m"]),
                          "quat": yaw_quat(s["bin"]["yaw_rad"]), "yaw": s["bin"]["yaw_rad"],
                          "local_bounds_m": s["bin"]["local_bounds_m"], "opening": s["bin"]["opening"]} for s in scenes],
                "verdict": [None] * n}
        state = np.zeros((n, 14), np.float32)
        out = expert.act(tick, state, priv)
        actions.append(out.copy())
        for i in range(n):
            for k, off in ((0, 0), (1, 7)):
                q[i, k, :6] += np.clip(out[i, off:off + 6] - q[i, k, :6], -0.08, 0.08)
                g = float(np.clip(out[i, off + 6], 0, 1))
                q[i, k, 6:] += np.clip(-0.0475 * g - q[i, k, 6:], -0.005, 0.005)
                if any(v[0] == k for v in attached[i].values()):
                    q[i, k, 6:] = np.minimum(q[i, k, 6:], -0.004)  # fingers blocked by the held object
                gm = q[i, k, 6] / -0.0475
                T = K.fk(q[i, k])
                T[:3, 3] += BASES[k]
                pad = T[:3, :3] @ K.PAD + T[:3, 3]
                for j, o in enumerate(scenes[i]["objects"]):
                    Ro = K.quat_to_mat(quat[i][j])
                    rim_r = o["local_bounds_m"][1][0]
                    h = o["local_bounds_m"][1][2]
                    # distance from the pad to the object's rim circle
                    loc = Ro.T @ (pad - pos[i][j])
                    dr = abs(np.hypot(loc[0], loc[1]) - rim_r)
                    near = (dr < 0.03 and -0.01 < loc[2] < h + 0.02) or (np.hypot(loc[0], loc[1]) < 0.02 and 0 < loc[2] < h)
                    if j not in attached[i] and gm < 0.3 and near and all(v[0] != k for v in attached[i].values()):
                        To = np.eye(4)
                        To[:3, :3], To[:3, 3] = Ro, pos[i][j]
                        if "plate" in o["asset_id"]:  # hang the plate below the pinch: normal = -radial
                            rad = (pos[i][j] - pad)
                            rad[2] = 0
                            rad = rad / np.linalg.norm(rad)
                            nrm = rad
                            dvec = np.cross([0, 0, 1], nrm)
                            Rh = np.stack([dvec, np.cross(nrm, dvec), nrm], 1)
                            Rh = np.stack([-np.array([0, 0, 1.0]), dvec, nrm], 1)
                            Rh[:, 0] = np.cross(Rh[:, 1], Rh[:, 2])
                            To[:3, :3] = Rh
                            To[:3, 3] = pad - (rim_r - 0.01) * (Rh @ np.array([0, 0, 0]) + np.array([0, 0, 1])) - 0.0125 * nrm
                        attached[i][j] = (k, np.linalg.inv(T) @ To)
                    if j in attached[i] and attached[i][j][0] == k and gm > 0.5:
                        del attached[i][j]
                        pos[i][j][2] = max(pos[i][j][2] - 0.1, scenes[i]["table_z_m"])
                    if j in attached[i] and attached[i][j][0] == k:
                        To = T @ attached[i][j][1]
                        pos[i][j] = To[:3, 3]
                        quat[i][j] = K.mat_to_quat(To[:3, :3])
    if args.dump:
        np.save(args.dump, np.stack(actions, 1))
    for e in expert.envs:
        print(f"env {e.i} seed {e.seed} speed {e.speed:.2f} done={e.done} fk_err_mm={1000 * expert.fk_err[e.i].max():.3f}"
              f" cap_ratio[L/R][speed,acc]={np.round(getattr(expert, 'cap_ratio', np.zeros((n, 2, 2)))[e.i], 3).tolist()}")
        for ev in e.events:
            if ev["event"] in ("fk_check", "fk_err_max_mm"):
                continue
            print("   ", {k: v for k, v in ev.items() if k not in ("env", "tb")})
            if "tb" in ev:
                print(ev["tb"])


if __name__ == "__main__":
    main()
