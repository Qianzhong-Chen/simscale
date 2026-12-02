# OBSOLETE (2026-11-17): dgx01 5k-step plan, never run; superseded by write_run_json_lambda.py.
"""Write policy_improve/train/runs/<run>/run.json on the workstation from the dgx01 launch record + run manifest.

  python write_run_json.py --run r0_real --launch <launch.json copied from dgx01> --manifest <pim_manifest.json copy> \
      --out /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/r0_real/run.json [--status launched]
"""
import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--launch", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real-order", required=True, help="real_order_seed<seed>.json (episode lengths)")
    ap.add_argument("--status", default="launched")
    ap.add_argument("--extra", default="{}", help="JSON merged into the record (e.g. finish info)")
    a = ap.parse_args()
    L = json.load(open(a.launch))
    m = json.load(open(a.manifest))
    real = m["real_episode_indices"]
    cnt = collections.Counter(real)
    rep = sorted(k for k, v in cnt.items() if v > 1)
    lengths = {int(k): v for k, v in json.load(open(a.real_order))["lengths"].items()}
    rec = {
        "run": a.run, "status": a.status,
        "config": L["config"], "exp_name": L["exp_name"], "host": L["host"], "gpus": L["gpus"], "launched": L["launched"],
        "openpi": {"repo": "/mnt/data/david_chen/openpi (dgx01)", "branch": L["openpi_branch"], "commit": L["openpi_commit"],
                   "pushed": False},
        "yamlab_commit": m.get("yamlab_commit") or L.get("yamlab_commit"),
        "recipe": {"steps": 5000, "global_batch": 96, "per_gpu_batch": 48, "fsdp_devices": 2,
                   "lr_schedule": {"type": "CosineDecaySchedule", "warmup_steps": 200, "peak_lr": 1.5e-5,
                                   "decay_steps": 5000, "decay_lr": 1.5e-6},
                   "optimizer": "AdamW(clip_gradient_norm=1.0), fresh", "ema_decay": 0.999,
                   "init": "delivery_variable_dish_full_30k/10000/params (EMA)",
                   "norm_stats_sha256": "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226",
                   "base_config": {"name": "pi05_yam_delivery_variable_dish_full", "global_batch": 96, "gpus": 3,
                                   "per_gpu_batch": 32, "lr_schedule": "warmup 1000, peak 2.5e-5, cosine to 2.5e-6 over 30k",
                                   "ema_decay": 0.999},
                   "batch_equals_base": True,
                   "extra_args": L.get("extra_args")},
        "dataset": {"path": L["dataset"], "summary": L["dataset_summary"], "manifest_sha256": L["manifest_sha256"],
                    "manifest_copy": "pim_manifest.json (next to this file)"},
        "real": {"repo_id": "Qianzhong-Chen/1013_delivery_variable_dish", "seed": m["seed"],
                 "ordering": "random.Random(seed).shuffle(sorted(episode_index)); see real_order_seed<seed>.json",
                 "prefix_len": m["real_prefix_len"], "unique_episodes": len(cnt), "frames_with_repeats": m["real_frames"],
                 "wraps": m.get("real_wraps", False), "repeated_episode_ids": rep},
        "sim": {"sets": m["sim_sets"], "episodes": len(m["sim_episodes"]), "frames": m["sim_frames"],
                "hours": round(m["sim_frames"] / 108000, 3)},
        "checkpoint_dir": L["checkpoint_dir"],
        "train_log": f"{os.path.dirname(L['checkpoint_dir'])}/{L['exp_name']}.log",
        "keep": "2500 (middle) + 4999 (final)",
    }
    if rep:
        rep_frames = sum(lengths[k] for k in rep)
        rec["real"]["repeated_frames"] = rep_frames
        rec["real"]["unique_frames"] = sum(lengths[k] for k in cnt)
        # per-frame sampling weight relative to a non-repeated real frame, and share of the real half on repeats
        rec["real"]["effective_weight"] = {"repeated_episodes": 2, "other_real": 1,
                                           "share_of_real_samples_from_repeated_episodes": round(2 * rep_frames / m["real_frames"], 4)}
        rec["real"]["note"] = ("episodes listed in repeated_episode_ids appear twice, so each of their frames has 2x the "
                               "sampling weight of the other real frames; real share of all frames stays 50%")
    rec.update(json.loads(a.extra))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
