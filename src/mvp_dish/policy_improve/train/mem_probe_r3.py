"""Memory probe for round-3 arm C (pi05_yam_dish_r3_c): a few real train steps, no checkpoint writes, then the peak
bytes XLA used on each device (jax memory_stats peak_bytes_in_use).

Model, optimizer, EMA and transforms are C's exactly; only the batch, the FSDP size, the step count and (optionally)
the dataset change. The batch shapes do not depend on which dish dataset feeds them (3 x 224x224 images, tokenized
state + prompt padded to the model's max length, 50 x 32 actions), so a dataset that is already on the machine can
stand in for r3_all (--repo-id, sampling weights off).
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH=<openpi d5dfbed>/src python mem_probe_r3.py --train-py <openpi>/scripts/train.py --batch 8 --fsdp 1 \
      --repo-id Qianzhong-Chen/1013_delivery_variable_dish --ckpt-base /nfs_data/david_chen/r3_mem_probe/ckpt
"""
import argparse
import dataclasses
import importlib.util
import json

import jax

from openpi.training import config as _config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-py", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--fsdp", type=int, required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--ckpt-base", required=True)
    a = ap.parse_args()

    cfg = _config.get_config("pi05_yam_dish_r3_c")
    if a.repo_id:
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(
            cfg.data, repo_id=a.repo_id, base_config=_config.DataConfig(prompt_from_task=True)))
    cfg = dataclasses.replace(cfg, batch_size=a.batch, fsdp_devices=a.fsdp, num_train_steps=a.steps, log_interval=1,
                              wandb_enabled=False, exp_name=f"memprobe_b{a.batch}_f{a.fsdp}", overwrite=True,
                              checkpoint_base_dir=a.ckpt_base, num_workers=4)
    spec = importlib.util.spec_from_file_location("pim_train", a.train_py)
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    train._checkpoints.save_state = lambda *args, **kwargs: None  # noqa: SLF001  (probe: never write a checkpoint)
    train.main(cfg)
    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    print("MEMPROBE " + json.dumps({
        "batch": a.batch, "fsdp": a.fsdp, "per_device_batch": a.batch // a.fsdp, "steps": a.steps, "repo_id": cfg.data.repo_id,
        "peak_bytes_in_use": [s.get("peak_bytes_in_use") for s in stats],
        "bytes_limit": [s.get("bytes_limit") for s in stats],
        "peak_gib_max": round(max(s.get("peak_bytes_in_use", 0) for s in stats) / 2**30, 2)}), flush=True)


if __name__ == "__main__":  # DataLoader workers are spawned and re-import this file
    main()
