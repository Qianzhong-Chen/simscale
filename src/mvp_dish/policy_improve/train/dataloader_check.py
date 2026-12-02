"""CPU-only openpi dataloader check for one pim run config (no GPU, no training).

Pulls batches through the exact openpi pipeline of the config (LeRobot dataset -> repack -> YamInputs ->
DeltaActions -> Normalize with the 10k stats -> model transforms) and reports shapes, normalised ranges,
the norm-stats file hash, and the sim/real share by frames (from meta/pim_provenance.jsonl).

Run on dgx01 from the openpi checkout (branch dev/davidchen/pi05_pim):
  source /mnt/data/david_chen/openpi-env.sh
  HF_LEROBOT_HOME=/nfs_data/david_chen/policy_improve_20261117/lerobot CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu \
    python dataloader_check.py --config pi05_yam_dish_pim_r3_combined --out <json>
"""
import argparse
import dataclasses
import hashlib
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
from lerobot.common.constants import HF_LEROBOT_HOME  # noqa: E402

from openpi.training import config as _config  # noqa: E402
from openpi.training import data_loader as _dl  # noqa: E402

EXPECTED_NORM_SHA = "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226"


def rng(x):
    x = np.asarray(x, np.float64)
    return {"shape": list(x.shape), "dtype": str(np.asarray(x).dtype), "min": float(x.min()), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = _config.get_config(a.config)
    cfg = dataclasses.replace(cfg, batch_size=a.batch_size, num_workers=2, fsdp_devices=1)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    ns_path = f"{dc.norm_stats and cfg.data.assets.assets_dir}/{dc.asset_id}/norm_stats.json"
    ns_sha = hashlib.sha256(open(ns_path, "rb").read()).hexdigest()
    root = HF_LEROBOT_HOME / dc.repo_id
    prov = [json.loads(line) for line in open(root / "meta/pim_provenance.jsonl")]
    info = json.load(open(root / "meta/info.json"))
    sim_f = sum(p["frames"] for p in prov if p["origin"] == "sim")
    real_f = sum(p["frames"] for p in prov if p["origin"] == "real")

    loader = _dl.create_data_loader(cfg, shuffle=True, num_batches=a.batches)
    weighted = None
    if getattr(dc, "sample_weights", None):
        # round 3: empirical group shares from the loader's own sampler (one epoch = len(dataset) draws, with
        # replacement); each must be within +-1 point of its target share
        tl = loader._data_loader.torch_loader  # noqa: SLF001
        ds = tl.dataset
        _, summ = _dl.pim_sample_weights(dc, ds)
        spec = json.load(open(summ["file"]))
        base = ds
        while isinstance(base, _dl.TransformedDataset):
            base = base._dataset  # noqa: SLF001
        ep = np.asarray(base.hf_dataset.data.column("episode_index").to_numpy())
        gid = np.full(ep.max() + 1, -1)
        for i, g in enumerate(spec["groups"]):
            gid[np.asarray(g["episodes"], dtype=np.int64)] = i
        idx = np.fromiter(iter(tl.sampler), dtype=np.int64)
        counts = np.bincount(gid[ep[idx]], minlength=len(spec["groups"]))
        emp = {g["name"]: round(float(counts[i] / len(idx)), 4) for i, g in enumerate(spec["groups"])}
        tgt = {g["name"]: float(g["share"]) for g in spec["groups"]}
        weighted = {"file": summ["file"], "draws": int(len(idx)), "target": tgt, "empirical": emp,
                    "groups": summ["groups"],
                    "max_abs_err_points": round(100 * max(abs(emp[k] - tgt[k]) for k in tgt), 3)}
        weighted["within_1_point"] = weighted["max_abs_err_points"] <= 1.0
    obs_r, act_all, st_all = {}, [], []
    for obs, act in loader:
        o = obs.to_dict() if hasattr(obs, "to_dict") else dict(obs)
        for k, v in o.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    obs_r[f"{k}/{kk}"] = rng(vv)
            elif v is not None:
                obs_r[k] = rng(v)
        act_all.append(np.asarray(act))
        st_all.append(np.asarray(o["state"]))
    act = np.concatenate(act_all)
    st = np.concatenate(st_all)
    res = {
        "config": a.config, "repo_id": dc.repo_id, "dataset_root": str(root),
        "norm_stats_path": ns_path, "norm_stats_sha256": ns_sha, "norm_stats_is_10k": ns_sha == EXPECTED_NORM_SHA,
        "train_batch_size": _config.get_config(a.config).batch_size, "check_batch_size": a.batch_size,
        "dataset_episodes": info["total_episodes"], "dataset_frames": info["total_frames"],
        "sim_frames": sim_f, "real_frames": real_f, "sim_share_by_frames": round(sim_f / max(1, sim_f + real_f), 4),
        "real_repeats": sum(1 for p in prov if p["origin"] == "real" and p.get("repeat", 0) > 0),
        "observation": obs_r,
        "actions": {"shape": list(act.shape),
                    "robot_dims_min": act[..., :14].min((0, 1)).round(3).tolist(),
                    "robot_dims_max": act[..., :14].max((0, 1)).round(3).tolist(),
                    "frac_abs_gt_1": float((np.abs(act[..., :14]) > 1).mean()),
                    "pad_dims_all_zero": bool(np.all(act[..., 14:] == 0))},
        "state_norm": {"robot_dims_min": st[:, :14].min(0).round(3).tolist(),
                       "robot_dims_max": st[:, :14].max(0).round(3).tolist(),
                       "frac_abs_gt_1": float((np.abs(st[:, :14]) > 1).mean()),
                       "pad_dims_all_zero": bool(np.all(st[:, 14:] == 0))},
    }
    ok = res["norm_stats_is_10k"] and res["actions"]["shape"][1:] == [50, 32] and np.isfinite(act).all()
    if weighted is not None:
        res["weighted_sampling"] = weighted
        ok = ok and weighted["within_1_point"]
    res["pass"] = bool(ok)
    json.dump(res, open(a.out, "w"), indent=1)
    keys = ["config", "pass", "norm_stats_is_10k", "dataset_episodes", "dataset_frames", "sim_share_by_frames"]
    print(json.dumps({**{k: res[k] for k in keys},
                      **({"target": weighted["target"], "empirical": weighted["empirical"]} if weighted else {})}))


if __name__ == "__main__":
    main()
