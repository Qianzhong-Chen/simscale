"""Evaluate a visual RL actor with reset manager and verifier; no VLA server needed."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

POLICY = Path(__file__).resolve().parent
for path in (POLICY, POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main(*, close_app=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--trajectories', type=int)
    parser.add_argument('--time-limit', type=float)
    parser.add_argument('--device')
    parser.add_argument('--video', action=argparse.BooleanOptionalAction, default=True,
                        help='Record evaluation MP4s by default; --no-video explicitly disables them')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    import torch
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    for argument, key in ((args.num_envs, 'num_envs'), (args.time_limit, 'episode_seconds'), (args.device, 'device')):
        if argument is not None:
            config['env'][key] = argument
    if args.trajectories is not None:
        config['evaluation']['trajectories'] = args.trajectories
    if args.video is not None:
        config['evaluation']['record_video'] = args.video
    if config['evaluation']['trajectories'] < 1 or config['env']['num_envs'] < 1:
        parser.error('trajectories and num-envs must be positive')
    config['env']['seed'] = config['evaluation']['seed']
    from rsl_rl.utils.dish_utils import evaluation_output_dir
    output = args.output_dir or evaluation_output_dir(args.checkpoint.parent, 'manual')
    from rsl_rl.env.dish_env import DishChunkEnv
    env = DishChunkEnv(config['env'])
    try:
        from rsl_rl.utils.dish_utils import load_trainable
        from rsl_rl.runners.dish_evaluation import evaluate
        if checkpoint.get('algorithm_name') == 'ppo':
            from rsl_rl.models.visual_motor_ppo import VisualMotorPPOActor as Actor
        else:
            from rsl_rl.models.visual_motor_model import VisualMotorActor as Actor
        actor_config = {key: value for key, value in config['model'].items()
                        if key not in ('critic_hidden_dims', 'num_qs', 'num_critics', 'privileged_dim')}
        # Construct no critic and no VLA client.
        actor = Actor(**actor_config).to(env.device)
        load_trainable(actor, checkpoint['actor'])
        print(evaluate(env, actor, config, output,
                       record_video=config['evaluation']['record_video']), flush=True)
        print(f'RL evaluation output: {output}', flush=True)
    finally:
        if close_app:
            env.close()


if __name__ == '__main__':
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
