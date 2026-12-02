"""Serve an old dish checkpoint whose norm-stats asset id has no config at openpi 30c9b45.

The 1026 sim fine-tunes store norm stats under their own dataset ids:
  1026_dish_sim_mix_10k/9999/assets/Qianzhong-Chen/1026_variable_dishes_mix       (config exists)
  1026_dish_sim_only_10k/9999/assets/Qianzhong-Chen/1026_variable_dishes_sim_only (no config)
This registers `pim_alphanist_sim_only_serve` = `pi05_yam_variable_dishes_mix_full` with the
sim-only repo id, then runs the unchanged batched server. Model and transforms are identical
to the mix config; only the norm-stats lookup differs.

Run from the yamlab root with the openpi_30c9b45 export on PYTHONPATH/OPENPI_SCRIPTS (see
serve_ckpt.sh / smoke_old_ckpts.sh), passing the usual serve_batched_policy.py arguments.
"""
from __future__ import annotations

import dataclasses
import runpy
from pathlib import Path

from openpi.training import config as _config

SERVER = Path(__file__).resolve().parents[2] / "policy/vla/scripts/serve_batched_policy.py"
SIM_ONLY = "pim_alphanist_sim_only_serve"

base = _config.get_config("pi05_yam_variable_dishes_mix_full")
_config._CONFIGS_DICT[SIM_ONLY] = dataclasses.replace(
    base, name=SIM_ONLY, data=dataclasses.replace(base.data, repo_id="Qianzhong-Chen/1026_variable_dishes_sim_only"))

runpy.run_path(str(SERVER), run_name="__main__")
