"""Open-loop action diagnostic for the 1026 AlphaNIST sim fine-tunes vs the real-only 10k checkpoint.

Stage `extract` (CPU, yam_lab or openpi venv): sample observations from raw YAM episodes (real teleop
1013 and the AlphaNIST sim set) and save them with the recorded future actions.
Stage `infer` (GPU, openpi venv + 30c9b45 export on PYTHONPATH): run each checkpoint on every
observation and save the predicted 50-step absolute action chunks.
Stage `report` (CPU): compare predictions with the recorded actions.

  python openloop_diag.py extract --out <dir>
  gpu_gate.sh 9 pim-alphanist-openloop -- env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform \
      PYTHONPATH=$EXP/src:$EXP/packages/openpi-client/src ~/openpi/.venv/bin/python openloop_diag.py infer --out <dir>
  python openloop_diag.py report --out <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

REAL = Path("/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin")
SIM = Path("/nfs_us/david_chen/dataset/yam_dish_buss_sim_300")
CK = Path("/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k")
CHECKPOINTS = {
    "real10k": ("pi05_yam_delivery_variable_dish_full", CK / "10000"),
    "sim_mix": ("pi05_yam_variable_dishes_mix_full", CK / "1026_dish_sim_mix_10k/9999"),
    "sim_only": ("pim_alphanist_sim_only_serve", CK / "1026_dish_sim_only_10k/9999"),
}
CAMS = ("top_camera", "left_camera", "right_camera")
PROMPT = "place the mixed dishes into the plastic bin"
H = 50


def frames_at(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    import av
    want, out = set(indices), {}
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in want:
                out[i] = frame.to_ndarray(format="rgb24")
            if i >= max(want):
                break
    missing = want - set(out)
    if missing:
        raise ValueError(f"{path} lacks frames {sorted(missing)[:5]}")
    return out


def _is_640(ep: Path) -> bool:
    import av
    with av.open(str(ep / "top_camera-images-rgb.mp4")) as c:
        s = c.streams.video[0]
        return (s.width, s.height) == (640, 480)


def episode_sample(ep: Path, times: list[int]) -> list[dict]:
    arr = {k: np.load(ep / f"{k}.npy") for k in ("left-joint_pos", "left-gripper_pos", "right-joint_pos",
                                                   "right-gripper_pos", "action-left-pos", "action-right-pos")}
    state = np.concatenate([arr["left-joint_pos"], arr["left-gripper_pos"], arr["right-joint_pos"],
                            arr["right-gripper_pos"]], 1).astype(np.float32)
    action = np.concatenate([arr["action-left-pos"], arr["action-right-pos"]], 1).astype(np.float32)
    T = len(state)
    times = sorted({min(t, T - 1) for t in times})
    imgs = {c: frames_at(ep / f"{c}-images-rgb.mp4", times) for c in CAMS}
    rows = []
    for t in times:
        future = action[t:t + H]
        future = np.concatenate([future, np.repeat(future[-1:], H - len(future), 0)]) if len(future) < H else future
        rows.append(dict(episode=ep.name, t=t, T=T, state=state[t], future=future,
                         **{c: imgs[c][t] for c in CAMS}))
    return rows


def extract(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    # 18 of 90; 5 of the 90 real episodes are 1280x720, skipped here so frames stack
    real_eps = [p for p in sorted(p for p in REAL.iterdir() if p.is_dir())[::5] if _is_640(p)]
    rows = []
    for ep in real_eps:
        T = len(np.load(ep / "left-joint_pos.npy"))
        times = [0] + [int(x) for x in np.linspace(60, T - 60, 11)]
        rows += episode_sample(ep, times)
    sets["real"] = rows
    sim_eps = sorted(p for p in SIM.iterdir() if p.is_dir())[::25]  # 12 of 300
    rows = []
    for ep in sim_eps:
        meta = json.loads((ep / "metadata.json").read_text())["sim"]
        rows += [dict(r, release=meta["release_frame"], arm=meta["active_arm"])
                 for r in episode_sample(ep, [0, 20, 40, meta["release_frame"] - 8])]
    sets["sim"] = rows
    for name, rows in sets.items():
        np.savez(out / f"obs_{name}.npz",
                 **{k: np.stack([r[k] for r in rows]) for k in ("state", "future", "t", "T", *CAMS)},
                 episode=np.array([r["episode"] for r in rows]),
                 **({"release": np.array([r["release"] for r in rows]), "arm": np.array([r["arm"] for r in rows])}
                    if name == "sim" else {}))
        print(name, len(rows), "observations", flush=True)


def register_sim_only() -> None:
    from openpi.training import config as _config
    base = _config.get_config("pi05_yam_variable_dishes_mix_full")
    _config._CONFIGS_DICT["pim_alphanist_sim_only_serve"] = dataclasses.replace(
        base, name="pim_alphanist_sim_only_serve",
        data=dataclasses.replace(base.data, repo_id="Qianzhong-Chen/1026_variable_dishes_sim_only"))


def infer(out: Path, tags: list[str]) -> None:
    import jax
    from openpi.policies import policy_config
    from openpi.training import config as _config
    register_sim_only()
    data = {name: dict(np.load(out / f"obs_{name}.npz")) for name in ("real", "sim")}
    for tag in tags:
        cfg, ckpt = CHECKPOINTS[tag]
        started = time.time()
        policy = policy_config.create_trained_policy(_config.get_config(cfg), str(ckpt))
        print(tag, "loaded in", round(time.time() - started), "s", flush=True)
        for name, d in data.items():
            preds = []
            for i in range(len(d["state"])):
                obs = {"state": d["state"][i], "prompt": PROMPT, **{f"{c}-images-rgb": d[c][i] for c in CAMS}}
                preds.append(np.asarray(policy.infer(obs)["actions"])[:H, :14])
            np.save(out / f"pred_{tag}_{name}.npy", np.stack(preds))
            print(tag, name, len(preds), "chunks", round(time.time() - started), "s", flush=True)
        del policy
        jax.clear_caches()


def report(out: Path) -> None:
    res = {}
    J = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    G = [6, 13]
    for name in ("real", "sim"):
        d = dict(np.load(out / f"obs_{name}.npz"))
        gt, st = d["future"], d["state"]
        res[name] = {}
        for tag in CHECKPOINTS:
            p = out / f"pred_{tag}_{name}.npy"
            if not p.exists():
                continue
            pr = np.load(p)
            k = slice(0, 25)
            e = np.abs(pr[:, k] - gt[:, k])
            r = dict(n=int(len(pr)),
                     joint_mae_rad=float(e[..., J].mean()), gripper_mae=float(e[..., G].mean()),
                     # how far the chunk moves the joints in 25 steps, predicted vs recorded
                     pred_motion_25=float(np.abs(pr[:, 24][:, J] - st[:, J]).mean()),
                     gt_motion_25=float(np.abs(gt[:, 24][:, J] - st[:, J]).mean()))
            first = d["t"] == 0
            r["t0_joint_mae_rad"] = float(e[first][..., J].mean())
            r["t0_pred_motion_25"] = float(np.abs(pr[first, 24][:, J] - st[first][:, J]).mean())
            r["t0_gt_motion_25"] = float(np.abs(gt[first, 24][:, J] - st[first][:, J]).mean())
            # toward the all-zero AlphaNIST start? mean |q| of the predicted joint target at step 49 vs now
            r["t0_pred_abs_q_49"] = float(np.abs(pr[first, 49][:, J]).mean())
            r["t0_state_abs_q"] = float(np.abs(st[first][:, J]).mean())
            if name == "sim":
                idle = np.where(d["arm"] == "left", 1, 0)  # 0 = left idle when right active
                idle_dims = np.array([[7, 8, 9, 10, 11, 12] if a == "left" else [0, 1, 2, 3, 4, 5] for a in d["arm"]])
                r["idle_arm_pred_motion_25"] = float(np.mean([np.abs(pr[i, 24, idle_dims[i]] - st[i, idle_dims[i]]).mean()
                                                              for i in range(len(pr))]))
                near = d["t"] == d["release"] - 8
                gi = np.array([6 if a == "left" else 13 for a in d["arm"]])
                r["release_pred_grip_max"] = float(np.mean([pr[i, :25, gi[i]].max() for i in np.flatnonzero(near)]))
                r["release_gt_grip_max"] = float(np.mean([gt[i, :25, gi[i]].max() for i in np.flatnonzero(near)]))
            res[name][tag] = r
    (out / "openloop_report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "infer", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tags", nargs="*", default=list(CHECKPOINTS))
    a = ap.parse_args()
    {"extract": lambda: extract(a.out), "infer": lambda: infer(a.out, a.tags), "report": lambda: report(a.out)}[a.stage]()


if __name__ == "__main__":
    main()
