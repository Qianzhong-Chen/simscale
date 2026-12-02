"""Write/update policy_improve/train/runs/<run_id>/run.json for a v2 dgx01 run (merges into an existing file).
Pulls the launch record, the run manifest summary and the checks from dgx01 over ssh (read-only there).
  python write_run_json_v2.py <run_id> <run> <variant> <manifest tag> [key=json ...]
"""
import json
import os
import subprocess
import sys

run_id, run, var, tag, kv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
LABEL = {"r1_scenario": "scene+real", "r2_object": "object+real", "r3_combined": "scene+object+real"}[run]
D = "/nfs_exp/david_chen/policy_improve_20261117_v2/data"
OUT = f"/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs/{run_id}/run.json"


def remote_json(path):
    try:
        return json.loads(subprocess.check_output(["ssh", "-o", "ConnectTimeout=60", "-o", "BatchMode=yes", "xdof-dgx01", f"cat {path}"],
                                                  text=True, stderr=subprocess.DEVNULL, timeout=200))
    except Exception:
        return None


summ = remote_json(f"{D}/manifests/{tag}/summary.json") or {}
man = remote_json(f"{D}/manifests/{tag}/manifest_{run}.json") or {}
dl = remote_json(f"{D}/checks/v2/{var}/dl_check_{run}.json") or {}
ver = remote_json(f"{D}/checks/v2/{var}/verify_{run}.json") or {}
OUTNAME = os.environ.get("OUTNAME", run_id)
launch = remote_json(f"/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261117_v2/{OUTNAME}/launch_pim_{run_id}_dgx01_20261117.json")
rec = json.load(open(OUT)) if os.path.exists(OUT) else {}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
if man and not os.path.exists(os.path.join(os.path.dirname(OUT), "pim_manifest.json")):
    json.dump(man, open(os.path.join(os.path.dirname(OUT), "pim_manifest.json"), "w"), indent=1)
real = man.get("real_episode_indices", [])
from collections import Counter
cnt = Counter(real)
rec.update({
    "run_id": run_id, "run": run, "data": LABEL, "variant": var,
    "recipe": {"steps": 2000, "global_batch": 32, "gpus": 2, "fsdp_devices": 2,
               "lr_schedule": {"type": "CosineDecaySchedule", "warmup_steps": 100, "peak_lr": 1.5e-5, "decay_steps": 2000, "decay_lr": 1.5e-6},
               "lr_rule": "fixed peak 1.5e-5, not batch-scaled", "ema_decay": 0.999, "optimizer": "AdamW(clip_gradient_norm=1.0), fresh",
               "init": "delivery_variable_dish_full_30k/10000/params (EMA)",
               "norm_stats_sha256": "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226",
               "saves": "1000 (middle) + 1999 (final)", "config": f"pi05_yam_dish_pim_l_{run}", "args": "--batch-size 32 --fsdp-devices 2"},
    "code": {"openpi_repo": "github.com:xdofai/openpi", "branch": "dev/davidchen/pi05", "note": "openpi dev/davidchen/pi05 @ 96f08c5 (fast-forward from e5b57f4; user: keep dev/davidchen/pi05, no new branch)",
             "commit": (launch or {}).get("openpi_commit", "96f08c56a1d36754acddad13b00d7741f59b8346"),
             "equals": "30c9b45 + pim_configs_combined.patch (f2da4dd4) for the l_ configs",
             "yamlab_commit": man.get("yamlab_commit")},
    "data_root": D + " (user OK 2026-11-17: /nfs_exp for this retrain only)",
    "dataset": f"{D}/lerobot_v2/{var}/pim_20261117/{run}",
    "manifest": {"tag": tag, "spec_sha256": man.get("spec_sha256"), "producer_manifests": summ.get("provenance")},
    "sim": {"sets": man.get("sim_sets"), "episodes": len(man.get("sim_episodes", [])), "frames": man.get("sim_frames"),
            "hours": round((man.get("sim_frames") or 0) / 108000, 3)},
    "real": {"repo_id": "Qianzhong-Chen/1013_delivery_variable_dish", "seed": man.get("seed"), "prefix_len": man.get("real_prefix_len"),
             "frames": man.get("real_frames"), "hours": round((man.get("real_frames") or 0) / 108000, 3), "wraps": man.get("real_wraps"),
             "repeated_episode_ids": sorted(k for k, v in cnt.items() if v > 1)},
    "checks": {"verify": {k: ver.get(k) for k in ("episodes", "frames", "n_errors", "pass")},
               "dataloader": {k: dl.get(k) for k in ("pass", "norm_stats_is_10k", "dataset_episodes", "dataset_frames", "sim_share_by_frames")}},
    "launch": launch,
})
if run in ("r1_scenario", "r3_combined"):
    rec["scene_note"] = ("F7 manifest v4 (sha 0f62409c): 65 VLA (40 clean rs_vla_v1 + 25 rs_vla_v1_recollect for 083755/085155) "
                         "+ 25 demo-pattern CaP v5 (085952: 12, 091502: 13), all scan_gate-passed; cap_*_v2 (v4 CaP) not used")
for item in kv:
    k, v = item.split("=", 1)
    try:
        v = json.loads(v)
    except Exception:
        pass
    rec[k] = v
json.dump(rec, open(OUT, "w"), indent=1)
print("wrote", OUT)
