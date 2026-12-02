"""Collect complete frozen-VLA demonstrations as a local 30-fps LeRobot dataset.

Starts no RL model, training, W&B session or replay-buffer recorder. Run with
Isaac Lab Python and a batched policy server already listening on vla.port.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

POLICY = Path(__file__).resolve().parent
for path in (POLICY, POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main():
    from rsl_rl.utils.dish_utils import load_config, validate_config, VLAReference
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=POLICY/'rsl_rl/config/collect_vla.yaml')
    parser.add_argument('--trajectories', type=int)
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--time-limit', type=float)
    parser.add_argument('--microbatch-size', type=int, help='Client request cap; 0 uses the full active batch')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    for section, key, value in (
        ('warmup', 'trajectories', args.trajectories), ('env', 'num_envs', args.num_envs),
        ('env', 'episode_seconds', args.time_limit), ('vla', 'microbatch_size', args.microbatch_size)):
        if value is not None:
            config[section][key] = value
    validate_config(config)
    config['warmup']['cache']['load'] = None
    from rsl_rl.env.dish_env import DishChunkEnv
    from rsl_rl.storage.vla_warmup_cache import collect_vla_cache
    with VLAReference(config['vla']) as reference:
        env = DishChunkEnv(config['env'])
        output = collect_vla_cache(env, reference, config, args.output_dir,
                                   on_progress=lambda row: print(row, flush=True))
        print(f'Complete LeRobot VLA warmup cache: {output}', flush=True)


if __name__ == '__main__':
    # Flush artifacts before avoiding Isaac's blocking application shutdown.
    import os
    import traceback
    status = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
