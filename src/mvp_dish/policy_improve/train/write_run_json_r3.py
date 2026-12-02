"""run.json for one round-3 checkpoint (called by finish_r3.sh after the /nfs_us copy is verified).

Reads the logs pushed with the checkpoint (<nfs>/../logs/: train_<run>.log, START_<run>, DONE_<run>, dl_check_*.json),
the mix file in the dataset's meta/, and writes runs/<name>_20261120/run.json with loss, train time, GPU-h of the arm,
and the mix: unique hours per source, share, hours drawn, passes. "registry_entry" follows checkpoints.json's fields.
"""
import argparse
import datetime
import json
import os
import re
import statistics

DS = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/ft_20261119/lerobot/pim_20261120/r3_all"
RUNS = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/runs"
MIX = {"r3_a1": "r50_rs25_x25", "r3_a2": "r50_x50", "r3_b1": "r25_rs375_x375", "r3_b2": "r25_x75", "r3_c": "r50_rs25_x25"}
_NO_S3 = os.path.exists("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lambda_r3/NO_S3")
INIT = {"/home/ubuntu/pim/init_ft1/params": "FT1 final step-1999 params (" + (
            "rsync from /nfs_us/david_chen/pi05_ckpt/policy_improve_20261119_ft1_real_rs/1999/params, the verified copy of "
            if _NO_S3 else "") + "s3 pi05_ckpt/policy_improve_20261119/ft1_real_rs/1999/params/)",
        "/home/ubuntu/pim/pi05_base/params": "pi05_base params (" + (
            "openpi public GCS gs://openpi-assets/checkpoints/pi05_base/params; same 20 files / 12441721931 B as "
            if _NO_S3 else "") + "s3 david_chen/pi05_base/params/)"}
BASE = {"r3_a1": "FT1 (real + rejection sampling)", "r3_a2": "A1", "r3_b1": "FT1 (real + rejection sampling)",
        "r3_b2": "B1", "r3_c": "pi05 base"}
TITLE = {"r3_a1": "A1: real 50 / RS 25 / expert 25, 5k from FT1", "r3_a2": "A2: real 50 / expert 50, 5k from A1",
         "r3_b1": "B1: real 25 / RS 37.5 / expert 37.5, 5k from FT1", "r3_b2": "B2: real 25 / expert 75, 5k from B1",
         "r3_c": "C: real 50 / RS 25 / expert 25, from pi05 base"}


def main():
    ap = argparse.ArgumentParser()
    for k in ("name", "arm", "config", "run", "step", "cluster", "nfs", "s3", "c-batch-file"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--runs-root", default=RUNS)
    a = ap.parse_args()
    step = int(a.step)
    logs = os.path.join(os.path.dirname(a.nfs.rstrip("/")), "logs")
    text = open(os.path.join(logs, f"train_{a.run}.log"), errors="replace").read().replace("\r", "\n")
    loss = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^Step (\d+): .*?loss=([0-9.naninf]+)", text, re.M)}
    loss = {k: v for k, v in loss.items() if k <= step}
    keys = sorted(loss)
    pick = sorted({keys[0], *[k for k in (100, 1000, 2500, 5000, 7500) if k in loss], keys[-1]}) if keys else []
    # tqdm prints it/s above 1 it/s and s/it below (C runs at ~0.66 it/s)
    rates = [float(m.group(1)) if m.group(2) == "it/s" else 1 / float(m.group(1))
             for m in re.finditer(r"rate:([0-9.]+)(it/s|s/it)", text) if float(m.group(1)) > 0]
    start_txt = open(os.path.join(logs, f"START_{a.run}")).read().split()
    start = datetime.datetime.fromisoformat(f"{start_txt[0]} {start_txt[1]}")
    init = start_txt[2] if len(start_txt) > 2 else ""
    save = re.search(rf"^(\d\d:\d\d:\d\d)\.\d+ \[I\] \{{'step': {step}, 'event_type': 'save'", text, re.M)
    end = None
    if save:
        end = datetime.datetime.combine(start.date(), datetime.time.fromisoformat(save.group(1)))
        if end < start:
            end += datetime.timedelta(days=1)
    batch = 32
    gpus = 2
    if a.arm == "C":
        batch = int(open(a.c_batch_file).read().split()[-1])
        gpus = 4
    mixf = f"{DS}/meta/pim_weights_{MIX[a.run]}.json"
    groups = json.load(open(mixf))["groups"]
    samples = (step + 1) * batch
    mix = {g["name"]: {"share": g["share"], "unique_episodes": len(g["episodes"]), "unique_hours": g["hours"],
                       "hours_drawn": round(g["share"] * samples / 108000, 3),
                       "passes": round(g["share"] * samples / g["frames"], 3)} for g in groups}
    dl = {}
    short = a.config.replace("pi05_yam_dish_", "")
    p = os.path.join(logs, f"dl_check_{short}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        dl = {"pass": d.get("pass"), **{k: d.get("weighted_sampling", {}).get(k) for k in ("target", "empirical", "max_abs_err_points")}}
    hours = round((end - start).total_seconds() / 3600, 3) if end else None
    rec = {
        "run": a.name, "round": "round 3 (2026-11-20, alphanist/ft_round3_spec.md)", "title": TITLE[a.run],
        "arm": a.arm, "status": "finished",
        "where": f"Lambda, SkyPilot cluster {a.cluster}, arm {a.arm} on {gpus}x H100",
        "train": {"start_utc": start.isoformat(sep=" "), "checkpoint_saved_utc": end.isoformat(sep=" ") if end else None,
                  "hours": hours, "rate_it_s_median": round(statistics.median(rates), 3) if rates else None,
                  "gpu_hours_arm": round(hours * gpus, 2) if hours else None},
        "recipe": {"config": a.config, "step_saved": step, "global_batch": batch, "fsdp_devices": gpus,
                   "init": INIT.get(init) or (f"stage 1's final params: {init.split('/ckpt/')[1].split('/')[0]} step "
                                               f"{init.rstrip('/').split('/')[-2]} (same instance, same GPUs)"
                                               if "/ckpt/pi05_yam_dish_r3_" in init else init),
                   "init_path_on_instance": init,
                   "schedule": ("warmup 1k, cosine 2.5e-5 -> 2.5e-6 over 30k, stopped at 10k; EMA 0.999" if a.arm == "C"
                                else "warmup 100, cosine 1.5e-5 -> 1.5e-6 over 5k; EMA 0.999"),
                   "norm_stats_sha256": "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226",
                   "c_batch_note": (f"batch {batch} after the 20-step memory smoke (128 = 4x32 tried first; 96 = 24/GPU is the "
                                    "10k base's batch)") if a.arm == "C" else None,
                   "wandb": "off on Lambda"},
        "code": {"openpi": "dev/davidchen/pi05 @ d5dfbedbda446bbf665dbe90f61718476ba9d4d8 (git archive workdir openpi_d5dfbed_lambda_v4)",
                 "mixing": "DataConfig.sample_weights (WeightedRandomSampler, with replacement, by robot time)"},
        "data": {"dataset": DS, "episodes": 1788, "frames": 865364, "mix_file": mixf, "samples_drawn": samples, "mix": mix,
                 "dataloader_check": dl},
        "loss": {f"step_{k}": loss[k] for k in pick},
        "checkpoint": {"nfs_us": a.nfs, "s3": a.s3, "contents": "params (EMA) + assets + _CHECKPOINT_METADATA + logs"},
    }
    sim_h = round(sum(g["hours"] for g in groups if g["name"] != "real" and g["share"] > 0), 3)
    sim_ep = sum(len(g["episodes"]) for g in groups if g["name"] != "real" and g["share"] > 0)
    rec["registry_entry"] = {
        "id": a.name, "name": TITLE[a.run] + (f" (step {step + 1 if step % 1000 == 999 else step})" if a.arm == "C" else ""),
        "version": "round 3 (2026-11-20)", "status": "CLEAN", "base": BASE[a.run],
        "data": {"sim_hours": sim_h, "sim_episodes": sim_ep, "real_hours": 2.419, "real_episodes": 90,
                 "shares": {k: v["share"] for k, v in mix.items()}, "hours_drawn": {k: v["hours_drawn"] for k, v in mix.items()},
                 "passes": {k: v["passes"] for k, v in mix.items()}},
        "recipe": {"steps": step + 1, "global_batch": batch, "gpus": f"{gpus}x H100 (Lambda), FSDP {gpus}"},
        "openpi": "dev/davidchen/pi05 @ d5dfbed", "final_loss": loss[keys[-1]] if keys else None,
        "steps_saved": {str(step): "params (EMA) + assets only"},
        "locations": {"us05": a.nfs, "s3": a.s3},
    }
    out = os.path.join(a.runs_root, f"{a.name}_20261120")
    os.makedirs(out, exist_ok=True)
    json.dump(rec, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(json.dumps({"run": a.name, "loss": rec["loss"], "hours": hours, "gpu_h": rec["train"]["gpu_hours_arm"],
                      "passes": rec["registry_entry"]["data"]["passes"], "run_json": os.path.join(out, "run.json")}))


if __name__ == "__main__":
    main()
