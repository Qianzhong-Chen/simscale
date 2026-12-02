"""Add the pim Lambda TrainConfigs (1 x H100, 2k steps) to src/openpi/training/config.py (run from the openpi root).

Run after patch_openpi_config.py (the dgx01 R0-R3 configs of dev/davidchen/pi05_pim @ 7c8d42b). User, 2026-11-17:
"launch on lambda, smaller batch size, 1*h100 per arm, not much data i think 2k steps is enough".
Paths come from env vars set by the SkyPilot task; defaults match its layout under /home/ubuntu/pim.
"""
import pathlib
import sys

p = pathlib.Path("src/openpi/training/config.py")
src = p.read_text()
if "_pim_lambda_config" in src:
    sys.exit("already patched")
if "\nimport os\n" not in src:
    assert src.count("\nimport logging\n") == 1
    src = src.replace("\nimport logging\n", "\nimport logging\nimport os\n")

HELPER = '''# pim fine-tunes on Lambda (2026-11-17): 1 x H100 per run, 2k steps, batch 32, from the 10k checkpoint.
_PIM_L_BASE = os.environ.get("PIM_BASE_CKPT", "/home/ubuntu/pim/base_10000")


def _pim_lambda_config(name: str, repo_id: str) -> "TrainConfig":
    """10k EMA params, fresh AdamW, global batch 32 on 1 GPU, warmup 100, cosine 1.5e-5 -> 1.5e-6 over 2k, EMA 0.999."""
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
            # The 10k checkpoint's norm stats, unchanged.
            assets=AssetsConfig(assets_dir=f"{_PIM_L_BASE}/assets", asset_id="Qianzhong-Chen/1013_delivery_variable_dish"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{_PIM_L_BASE}/params"),
        freeze_filter=nnx.Nothing,
        batch_size=32,
        fsdp_devices=1,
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
        assets_base_dir=os.environ.get("PIM_ASSETS_BASE", "/home/ubuntu/pim/assets"),
        checkpoint_base_dir=os.environ.get("PIM_CKPT_BASE", "/home/ubuntu/pim/ckpt"),
        log_interval=50,
        # Saves at 1000 and 1999; max_to_keep=1 + keep_period=1000 keeps both (middle + final).
        save_interval=1_000,
        keep_period=1_000,
        wandb_enabled=False,
    )


'''
ENTRIES = '''    _pim_lambda_config("pi05_yam_dish_pim_l_r1_scenario", "pim_20261117/r1_scenario"),
    _pim_lambda_config("pi05_yam_dish_pim_l_r0_real", "pim_20261117/r0_real"),
    _pim_lambda_config("pi05_yam_dish_pim_l_r2_object", "pim_20261117/r2_object"),
    _pim_lambda_config("pi05_yam_dish_pim_l_r3_combined", "pim_20261117/r3_combined"),
'''
anchor_list = "\n_CONFIGS = [\n"
anchor_entries = "    #\n    # Inference Aloha configs.\n"
assert src.count(anchor_list) == 1 and src.count(anchor_entries) == 1
src = src.replace(anchor_list, "\n" + HELPER + "_CONFIGS = [\n")
src = src.replace(anchor_entries, ENTRIES + anchor_entries)
p.write_text(src)
print("patched", p)
