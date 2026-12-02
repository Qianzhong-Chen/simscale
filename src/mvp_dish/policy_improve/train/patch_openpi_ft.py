"""Add the pim FT1/FT2/FT3 TrainConfigs (2026-11-19 plan_v4 steps 4/5/5b) to src/openpi/training/config.py.
Run from the openpi root on dev/davidchen/pi05 (after the _pim_lambda_config patch). Idempotent: refuses twice.
FT1 starts from the 10k; FT2/FT3 start from FT1's final params, passed at launch as PIM_INIT_PARAMS.
"""
import pathlib
import sys

p = pathlib.Path("src/openpi/training/config.py")
src = p.read_text()
if "_pim_ft_config" in src:
    sys.exit("already patched")
assert "\nimport os\n" in src, "needs the earlier pim patch (import os)"

HELPER = '''# pim fine-tunes FT1-FT3 (2026-11-19, plan_v4 steps 4/5/5b): 2 x H100 FSDP 2, batch 32, 2k steps, W&B on.
# PIM_BASE_CKPT: the 10k checkpoint (norm stats always come from it). PIM_INIT_PARAMS: params to start from
# (FT1: the 10k params; FT2/FT3: FT1's final params). PIM_CKPT_BASE: where checkpoints are written.
_PIM_FT_BASE = os.environ.get(
    "PIM_BASE_CKPT", "/nfs_exp/david_chen/pi05_yam_delivery_variable_dish_full/delivery_variable_dish_full_30k/10000"
)


def _pim_ft_config(name: str, repo_id: str) -> "TrainConfig":
    """FT recipe: init from PIM_INIT_PARAMS, fresh AdamW, warmup 100, cosine 1.5e-5 -> 1.5e-6 over 2k, EMA 0.999."""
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
            # The 10k checkpoint's norm stats, unchanged, for every FT run.
            assets=AssetsConfig(assets_dir=f"{_PIM_FT_BASE}/assets", asset_id="Qianzhong-Chen/1013_delivery_variable_dish"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(os.environ.get("PIM_INIT_PARAMS", f"{_PIM_FT_BASE}/params")),
        freeze_filter=nnx.Nothing,
        batch_size=32,
        fsdp_devices=2,
        num_workers=8,
        num_train_steps=2_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1.5e-5,
            decay_steps=2_000,
            decay_lr=1.5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        assets_base_dir=os.environ.get("PIM_ASSETS_BASE", "/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261119/assets"),
        checkpoint_base_dir=os.environ.get("PIM_CKPT_BASE", "/nfs_exp/david_chen/pi05_ckpt/policy_improve_20261119"),
        log_interval=50,
        save_interval=1_000,
        keep_period=1_000,
        wandb_enabled=True,
    )


'''
ENTRIES = '''    _pim_ft_config("pi05_yam_dish_ft1_real_rs", "pim_20261119/ft1_real_rs"),
    _pim_ft_config("pi05_yam_dish_ft2_real_expert", "pim_20261119/ft2_real_expert"),
    _pim_ft_config("pi05_yam_dish_ft3_real_rs_expert", "pim_20261119/ft3_real_rs_expert"),
'''
anchor_list = "\n_CONFIGS = [\n"
anchor_entries = "    #\n    # Inference Aloha configs.\n"
assert src.count(anchor_list) == 1 and src.count(anchor_entries) == 1
src = src.replace(anchor_list, "\n" + HELPER + "_CONFIGS = [\n")
src = src.replace(anchor_entries, ENTRIES + anchor_entries)
p.write_text(src)
print("patched", p)
