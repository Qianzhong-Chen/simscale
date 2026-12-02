"""Independent dish BC -> on-policy PPO training.

Debug: python src/mvp_dish/policy/train_rl.py --config src/mvp_dish/policy/rsl_rl/config/debug.yaml
The batched VLA reference server must already be running. W&B is disabled by default.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

POLICY = Path(__file__).resolve().parent
for path in (POLICY, POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main(*, close_app=True):
    from rsl_rl.utils.dish_utils import load_config, validate_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=POLICY / 'rsl_rl/config/debug.yaml')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--run-dir', type=Path, help='Override the timestamped checkpoint directory')
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    if config['algorithm'].get('name') != 'ppo':
        parser.error('train_rl.py now trains PPO; use a PPO configuration')
    if args.resume:
        # Restore the architecture and environment. Budget, annealing and logging
        # use the requested config, including when resuming old environment-step runs.
        import torch
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if checkpoint.get('algorithm_name') != 'ppo':
            parser.error('PPO requires a PPO checkpoint; QC-FQL weights/optimizers are incompatible')
        saved = checkpoint['config']
        for key in ('model', 'actions', 'warmup', 'env'):
            config[key] = saved[key]
    from rsl_rl.env.dish_env import DishChunkEnv
    env = DishChunkEnv(config['env'])
    reference = None
    try:
        import random
        import numpy as np
        import torch
        from rsl_rl.models.visual_motor_ppo import VisualMotorPPOModel
        from rsl_rl.runners.dish_ppo_runner import DishPPORunner
        from rsl_rl.utils.dish_utils import VLAReference
        random.seed(config['env']['seed'])
        np.random.seed(config['env']['seed'])
        torch.manual_seed(config['env']['seed'])
        config['model']['privileged_dim'] = env.privileged_dim
        model = VisualMotorPPOModel(**config['model']).to(env.device)
        reference = VLAReference(config['vla'])
        runner = DishPPORunner(env, reference, model, config, args.run_dir)
        print(f'RL run directory: {runner.logger.run_dir}', flush=True)
        runner.run(args.resume)
    finally:
        if reference is not None:
            reference.close()
        if close_app:
            env.close()


if __name__ == '__main__':
    # Isaac's application shutdown can block with live camera/PhysX handles.
    # All run files and clients are closed in main; terminate the CLI process
    # after flushing, as the independent evaluator does.
    import os
    import traceback
    exit_code = 0
    try:
        main(close_app=False)
    except Exception:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
