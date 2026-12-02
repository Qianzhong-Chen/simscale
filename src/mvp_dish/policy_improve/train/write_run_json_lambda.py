"""Write/update policy_improve/train/runs/<run>/run.json for a pim Lambda run (merges into an existing file).

  python write_run_json_lambda.py <run> key=value ...   (values parsed as JSON when possible)
Static fields (recipe, code, data) are filled from the staged dataset's meta and the workdir.
"""
import collections
import hashlib
import json
import os
import sys

run, kv = sys.argv[1], sys.argv[2:]
LABEL = {"r0_real": "real-only", "r1_scenario": "scenario+real", "r2_object": "object+real",
         "r3_combined": "scenario+object+real"}[run]
OUT = f"/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/{os.environ.get('PIM_RUN_DIR', run)}/run.json"
W = "/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/train/openpi_30c9b45_pim_lambda_v1"
DS = f"/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lerobot/pim_20261117/{run}"
PD = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/patches"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
m = json.load(open(f"{DS}/meta/pim_manifest.json"))
summ = json.load(open(f"{DS}/meta/pim_summary.json"))
cnt = collections.Counter(m["real_episode_indices"])
rep = sorted(k for k, v in cnt.items() if v > 1)
prov = [json.loads(line) for line in open(f"{DS}/meta/pim_provenance.jsonl")]
rep_frames = sum(p["frames"] for p in prov if p["origin"] == "real" and p.get("repeat", 0) > 0)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
if not os.path.exists(os.path.join(os.path.dirname(OUT), "pim_manifest.json")):
    json.dump(m, open(os.path.join(os.path.dirname(OUT), "pim_manifest.json"), "w"), indent=1)
rec.update({
    "run": run, "data": LABEL,
    "config": f"pi05_yam_dish_pim_l_{run}", "exp_name": f"pim_{run}_lambda_20261117",
    "recipe": {"steps": 2000, "global_batch": int(os.environ.get("PIM_BATCH", "32")), "gpus": 2, "fsdp_devices": 2,
               "compute_history": ["1 x H100 PCIe (user: '1*h100 per arm'): batch 32 OOM in the 30-step smoke "
                                   "(RESOURCE_EXHAUSTED allocating 21,760,765,832 bytes in train_step); batch-16 retry "
                                   "abandoned before step 0 when the user switched to 2 GPUs per run",
                                   "2 x H100 (user: 'let's use 2 gpus for each run then'): FSDP 2; memory test at 64 and 32"],
               "batch_overrides": "--batch-size/--fsdp-devices on the command line (config default 32 / fsdp 1)",
               "lr_rule": "fixed peak 1.5e-5, not batch-scaled",
               "lr_schedule": {"type": "CosineDecaySchedule", "warmup_steps": 100, "peak_lr": 1.5e-5,
                               "decay_steps": 2000, "decay_lr": 1.5e-6},
               "optimizer": "AdamW(clip_gradient_norm=1.0), fresh", "ema_decay": 0.999,
               "init": "delivery_variable_dish_full_30k/10000/params (EMA weights)",
               "norm_stats_sha256": "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226",
               "saves": "1000 (middle) + 1999 (final)",
               "base_config": {"name": "pi05_yam_delivery_variable_dish_full", "global_batch": 96, "gpus": 3,
                               "lr": "warmup 1000, peak 2.5e-5, cosine to 2.5e-6 over 30k", "ema_decay": 0.999}},
    "code": {"openpi_base": "30c9b4599875b3234da580f28d7af87182239f35 (export openpi_30c9b45, untouched)",
             "workdir": W,
             "patches_applied_in_order": [
                 {"file": f"{PD}/pi05_pim_7c8d42b.patch", "sha256": sha(f"{PD}/pi05_pim_7c8d42b.patch"),
                  "what": "git format-patch of dgx01 dev/davidchen/pi05_pim @ 7c8d42b (dgx01 R0-R3 configs); applies cleanly to 30c9b45, no e5b57f4 change"},
                 {"file": f"{PD}/pim_lambda_configs.patch", "sha256": sha(f"{PD}/pim_lambda_configs.patch"),
                  "what": "Lambda 1xH100 configs pi05_yam_dish_pim_l_* (2k steps, batch 32)"}],
             "patch": f"{PD}/pim_configs_combined.patch", "patch_sha256": sha(f"{PD}/pim_configs_combined.patch"),
             "patch_note": "combined = both patches above; 30c9b45 + combined == workdir config.py (cmp-verified)",
             "pushed": False,
             "uv_lock_sha256": sha(f"{W}/uv.lock"), "uv_lock_source": "dgx01 /mnt/data/david_chen/openpi/uv.lock",
             "dgx01_branch_equivalent": "dev/davidchen/pi05_pim @ 7c8d42b (local, not pushed; dgx01 configs only)",
             "yamlab_commit": m.get("yamlab_commit")},
    "dataset": {"s3": f"s3://xdof-internal-research/david_chen/dataset/policy_improve_20261117/train/{run}/",
                "built_on": f"dgx01 /nfs_data/david_chen/policy_improve_20261117/lerobot/pim_20261117/{run}",
                "summary": summ, "manifest": "pim_manifest.json (next to this file)",
                "manifest_sha256": summ.get("manifest_sha256")},
    "real": {"repo_id": "Qianzhong-Chen/1013_delivery_variable_dish", "seed": m["seed"],
             "ordering": "random.Random(seed).shuffle(sorted(episode_index))", "prefix_len": m["real_prefix_len"],
             "unique_episodes": len(cnt), "frames": m["real_frames"], "wraps": m.get("real_wraps", False),
             "repeated_episode_ids": rep, "repeated_frames": rep_frames,
             "effective_weight": ({"repeated_episode_frames": 2, "other_real_frames": 1,
                                   "share_of_real_samples_from_repeats": round(rep_frames / m["real_frames"], 4)}
                                  if rep else None)},
    "sim": {"sets": m["sim_sets"], "episodes": len(m["sim_episodes"]), "frames": m["sim_frames"],
            "hours": round(m["sim_frames"] / 108000, 3)},
    "objrs_snapshot": ({"path": "dgx01 /nfs_data/david_chen/policy_improve_20261117/sim_raw_s3/objrs_v1",
                        "files": 2447, "bytes": 1833643927, "manifest_sha": "9fabb8a26f964e9b",
                        "episodes_used": 222, "by_origin": {"objrs_v1_collect (collect_r0)": 165,
                                                            "yieldcheck_objrs_v1": 34, "objrs_v2_topup_collect (topup_r1)": 23},
                        "untagged": "23 topup_r1 episodes have no defect_tags row (tagging was due at top-up end); used anyway per user freeze"}
                       if "objrs_v1" in m["sim_sets"] else None),
    "checkpoint": {"s3": f"s3://xdof-internal-research/david_chen/pi05_ckpt/policy_improve_20261117/{run}/",
                   "dgx01": f"/nfs_exp/david_chen/policy_improve_20261117/{run}/"},
})
for item in kv:
    k, v = item.split("=", 1)
    try:
        v = json.loads(v)
    except Exception:
        pass
    rec[k] = v
json.dump(rec, open(OUT, "w"), indent=1)
print("wrote", OUT)
