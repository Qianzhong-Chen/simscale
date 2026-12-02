"""Add the pim R0-R3 TrainConfigs to openpi src/openpi/training/config.py (run from the openpi checkout root).

Applied on dgx01 /mnt/data/david_chen/openpi, local branch dev/davidchen/pi05_pim (from dev/davidchen/pi05 e5b57f4).
Idempotent: refuses to patch twice.
"""
import pathlib
import sys

p = pathlib.Path("src/openpi/training/config.py")
src = p.read_text()
if "_pim_dish_config" in src:
    sys.exit("already patched")

HELPER = '''# pim fine-tunes (2026-11-17): half sim / half real by robot frames, 5k steps from the 10k checkpoint (D1 recipe).
# Datasets live under HF_LEROBOT_HOME=/nfs_data/david_chen/policy_improve_20261117/lerobot (set by the launch command).
_PIM_10K_CKPT = "/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000"


def _pim_dish_config(name: str, repo_id: str) -> "TrainConfig":
    """D1: continue from 10k (EMA params), fresh AdamW, batch 96 on 2 x H100 (FSDP), warmup 200, cosine 1.5e-5 -> 1.5e-6."""
    return TrainConfig(
        name=name,
        project_name="openpi_dish_pim",
        model=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            action_dim=32,
            action_horizon=50,
            discrete_state_input=True,
        ),
        data=LeRobotYamDataConfig(
            repo_id=repo_id,
            action_space="joint",
            default_prompt="place the mixed dishes into the plastic bin",
            # Reuse the 10k checkpoint's norm stats unchanged; never recompute them for these runs.
            assets=AssetsConfig(
                assets_dir=f"{_PIM_10K_CKPT}/assets",
                asset_id="Qianzhong-Chen/1013_delivery_variable_dish",
            ),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{_PIM_10K_CKPT}/params"),
        freeze_filter=nnx.Nothing,
        batch_size=96,  # Global batch: 2 GPUs x 48 per GPU (D1). If the 50-step dry run OOMs, fall back to 64.
        fsdp_devices=2,
        num_workers=8,
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200,
            peak_lr=1.5e-5,
            decay_steps=5_000,
            decay_lr=1.5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        assets_base_dir="/mnt/data/david_chen/cache/openpi/training-assets",
        checkpoint_base_dir="/nfs_exp/david_chen/policy_improve_20261117",
        log_interval=100,
        # Saves at 1250/2500/3750/4999; max_to_keep=1 + keep_period keeps 2500 (middle) and 4999 (final).
        save_interval=1_250,
        keep_period=2_500,
    )


'''

ENTRIES = '''    # pim fine-tunes (2026-11-17), run order R3 -> R0 -> R1 -> R2. See _pim_dish_config.
    _pim_dish_config("pi05_yam_dish_pim_r3_combined", "pim_20261117/r3_combined"),
    _pim_dish_config("pi05_yam_dish_pim_r0_real", "pim_20261117/r0_real"),
    _pim_dish_config("pi05_yam_dish_pim_r1_scenario", "pim_20261117/r1_scenario"),
    _pim_dish_config("pi05_yam_dish_pim_r2_object", "pim_20261117/r2_object"),
'''

anchor_list = "\n_CONFIGS = [\n"
anchor_entries = "    #\n    # Inference Aloha configs.\n"
assert src.count(anchor_list) == 1, "list anchor"
assert src.count(anchor_entries) == 1, "entries anchor"
src = src.replace(anchor_list, "\n" + HELPER + "_CONFIGS = [\n")
src = src.replace(anchor_entries, ENTRIES + anchor_entries)
p.write_text(src)
print("patched", p)
