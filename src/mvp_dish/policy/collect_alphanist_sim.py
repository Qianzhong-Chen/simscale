"""Collect successful AlphaNIST sim episodes as a raw YAM dataset (episode_<id>.npy.mp4 folders).

Example:
  python src/mvp_dish/policy/collect_alphanist_sim.py \
    --checkpoint /nfs_us/david_chen/rl_ckpt/.../checkpoint_000060000.pt \
    --dataset-dir /nfs_us/david_chen/dataset/yam_dish_buss_sim_test --episodes 10
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

POLICY = Path(__file__).resolve().parent
for path in (POLICY,POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0,str(path))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--dataset-dir',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=POLICY/'alphanist/config/collect.yaml')
    parser.add_argument('--episodes',type=int,help='successful episodes to save')
    parser.add_argument('--num-envs',type=int,help='episodes simulated in parallel per wave')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--append',action='store_true',help='add episodes to a dataset folder that already has some')
    return parser


def main():
    from alphanist.configuration import load_config
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    options = config['collection']
    for key in ('episodes','num_envs','seed'):
        if getattr(args,key) is not None:
            options[key] = getattr(args,key)
    if options['episodes']<1 or options['num_envs']<1 or options['fps']<=0:
        parser.error('episodes, num_envs and fps must be positive')
    # Isaac Sim otherwise waits on an EULA prompt.
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES')
    from alphanist.collection import collect
    summary = collect(config,args.checkpoint,args.dataset_dir,append=args.append)
    print(f"Saved {len(summary['saved'])} episodes ({summary['successes']}/{summary['attempts']} attempts succeeded) "
          f"to {summary['dataset']}",flush=True)


if __name__ == '__main__':
    import traceback
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.',file=sys.stderr,flush=True)
        code = 130
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Isaac Sim can hang while closing; exit directly as train_alphanist.py does.
    os._exit(code)
