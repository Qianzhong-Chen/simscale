"""Measure full AlphaNIST simulation + point-cloud PPO capacity in isolated workers."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time
import traceback

POLICY = Path(__file__).resolve().parent
for path in (POLICY, POLICY.parents[1]):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def worker(args):
    import random
    import numpy as np
    import torch
    from alphanist.configuration import load_config

    config = load_config(args.config)
    config['env']['num_envs'] = args.num_envs
    config['curriculum']['bank'] = str(args.bank)
    config['wandb']['mode'] = 'disabled'
    config['evaluation']['at_end'] = False
    import yaml
    (args.trial_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    seed = config['env']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    from alphanist.env import AlphaDishEnv
    from alphanist.runner import make_algorithm

    start = time.perf_counter()
    env = AlphaDishEnv(config['env'], config['curriculum'])
    alg = make_algorithm(env, config)
    alg.train_mode()
    torch.cuda.synchronize()
    startup = time.perf_counter() - start
    print('BENCH_READY ' + json.dumps(dict(num_envs=env.num_envs, startup_seconds=startup)), flush=True)
    count = [0]
    alg.optimizer.register_step_post_hook(lambda *a: count.__setitem__(0, count[0] + 1))
    obs = env.get_observations()
    initial_weight = alg.actor.cloud_encoder[1].weight.detach().clone()
    initial_critic_weight = alg.critic.cloud_encoder[1].weight.detach().clone()
    records = []
    completed = successes = 0
    rollout_steps = config['training']['rollout_steps']
    for iteration in range(args.warmup + args.iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(rollout_steps):
                action = alg.act(obs)
                obs, reward, done, info = env.step(action)
                if not (torch.isfinite(reward).all() and all(torch.isfinite(v).all() for v in obs.values())):
                    raise FloatingPointError('nonfinite simulator observation/reward')
                completed += int(done.sum())
                successes += int((done & info['success']).sum())
                alg.process_env_step(obs, reward, done, {})
            alg.compute_returns(obs)
        torch.cuda.synchronize()
        collection = time.perf_counter() - start
        start = time.perf_counter()
        losses = alg.update()
        torch.cuda.synchronize()
        update = time.perf_counter() - start
        if not all(np.isfinite(v) for v in losses.values()):
            raise FloatingPointError(f'nonfinite PPO losses: {losses}')
        record = dict(iteration=iteration, warmup=iteration < args.warmup,
                      collection_seconds=collection, update_seconds=update, loss=losses,
                      optimizer_updates=count[0], completed_episodes=completed,
                      successes=successes)
        records.append(record)
        print('BENCH_ITERATION ' + json.dumps(record), flush=True)

    assert count[0] == (args.warmup + args.iterations) * config['algorithm']['num_learning_epochs'] * config['algorithm']['num_mini_batches']
    for model in (alg.actor, alg.critic):
        assert all(torch.isfinite(p).all() for p in model.parameters()), 'nonfinite model parameters'
    assert not torch.equal(initial_weight, alg.actor.cloud_encoder[1].weight)
    assert not torch.equal(initial_critic_weight, alg.critic.cloud_encoder[1].weight)
    inactive = torch.arange(len(env.assets), device=env.device)[None] != env.asset_index[:, None]
    positions = env.dishes.data.object_pos_w - env.origins[:, None]
    assert (positions[:, :, 0][inactive] < -.5).all(), 'inactive dish entered workspace during training'
    assert (positions[:, :, 2][inactive] < env.config['table_z'] - .2).all()
    # Check independent resets and the worst-case simultaneous timeout/reset path.
    if env.num_envs > 1:
        others = env.object_state()[1:].clone()
        other_q = env.arm.data.joint_pos[1:].clone()
        env.reset(env.env_ids[:1])
        torch.testing.assert_close(env.object_state()[1:], others, rtol=0, atol=0)
        torch.testing.assert_close(env.arm.data.joint_pos[1:], other_q, rtol=0, atol=0)
    env.reset()
    env.episode_length_buf[:] = env.max_episode_length - 1
    obs, reward, done, info = env.step(torch.zeros(env.num_envs, env.num_actions, device=env.device))
    assert done.all() and (env.episode_length_buf == 0).all(), 'full-batch timeout/reset failed'
    assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(reward).all()
    inactive = torch.arange(len(env.assets), device=env.device)[None] != env.asset_index[:, None]
    positions = env.dishes.data.object_pos_w - env.origins[:, None]
    assert (positions[:, :, 0][inactive] < -.5).all(), 'inactive dish entered workspace'
    assert (positions[:, :, 2][inactive] < env.config['table_z'] - .2).all()
    measured = records[args.warmup:]
    collection = sum(r['collection_seconds'] for r in measured)
    update = sum(r['update_seconds'] for r in measured)
    transitions = args.iterations * rollout_steps * env.num_envs
    updates = args.iterations * config['algorithm']['num_learning_epochs'] * config['algorithm']['num_mini_batches']
    result = dict(status='passed', num_envs=env.num_envs, startup_seconds=startup,
                  points=env.num_points, reset_bank_entries=len(env.bank),
                  warmup_iterations=args.warmup, measured_iterations=args.iterations,
                  measured_transitions=transitions, measured_optimizer_updates=updates,
                  total_optimizer_updates=count[0], completed_episodes=completed,
                  successes=successes, rollout_seconds=collection, ppo_seconds=update,
                  rollout_transitions_per_second=transitions/collection,
                  total_transitions_per_second=transitions/(collection+update),
                  optimizer_updates_per_second=updates/(collection+update),
                  torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  independent_reset_checked=env.num_envs > 1, full_batch_reset_checked=True,
                  actor_and_critic_encoder_changed=True, records=records)
    (args.trial_dir / 'worker_result.json').write_text(json.dumps(result, indent=2))
    print('BENCH_RESULT ' + json.dumps(result), flush=True)


def gpu_memory():
    try:
        values = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits', '-i', '0'], text=True, timeout=5).strip().split(',')
        return [int(v.strip()) for v in values]
    except (subprocess.SubprocessError, ValueError):
        return None


def supervise(args):
    args.output.mkdir(parents=True, exist_ok=True)
    results_path = args.output / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    print(f'Benchmark artifacts: {args.output}', flush=True)
    for num_envs in args.counts:
        trial = args.output / f'envs_{num_envs:05d}'
        trial.mkdir(exist_ok=False)
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--num-envs', str(num_envs),
                   '--config', str(args.config.resolve()), '--bank', str(args.bank.resolve()),
                   '--trial-dir', str(trial), '--iterations', str(args.iterations), '--warmup', str(args.warmup)]
        (trial / 'command.json').write_text(json.dumps(command, indent=2))
        print(f'BENCH_START num_envs={num_envs}', flush=True)
        started = time.monotonic()
        last_progress = started
        samples = []
        timed_out = False
        with (trial / 'worker.log').open('w') as log, (trial / 'gpu_memory.jsonl').open('w', buffering=1) as memory_log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                mem = gpu_memory()
                if mem:
                    sample = dict(seconds=time.monotonic()-started, used_mib=mem[0], total_mib=mem[1], utilization=mem[2])
                    samples.append(sample)
                    memory_log.write(json.dumps(sample)+'\n')
                if time.monotonic()-started > args.timeout:
                    timed_out = True
                    os.killpg(process.pid, signal.SIGKILL)
                    break
                if time.monotonic()-last_progress >= 30:
                    progress = [line for line in (trial / 'worker.log').read_text(errors='replace').splitlines()
                                if line.startswith(('BENCH_READY ', 'BENCH_ITERATION '))]
                    print(f'BENCH_PROGRESS num_envs={num_envs} elapsed={time.monotonic()-started:.0f}s '
                          + (progress[-1] if progress else 'initializing scene'), flush=True)
                    last_progress = time.monotonic()
                time.sleep(.5)
            returncode = process.wait()
        result_path = trial / 'worker_result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else dict(status='failed', num_envs=num_envs)
        log_text = (trial / 'worker.log').read_text(errors='replace')
        physics_errors = [line for line in log_text.splitlines() if re.search(
            r'PhysX error|(?:\[Error\] \[(?:omni\.physx|omni\.physics|CUDA))|increase.*(?:Capacity|capacity)|contacts.*dropped|contact.*buffer.*overflow', line)]
        if returncode != 0 or timed_out or physics_errors:
            result['status'] = 'failed'
        result.update(returncode=returncode, timeout=timed_out, wall_seconds=time.monotonic()-started,
                      gpu_peak_used_mib=max((s['used_mib'] for s in samples), default=0),
                      gpu_total_mib=max((s['total_mib'] for s in samples), default=0),
                      physics_errors=physics_errors[:20], trial_dir=str(trial))
        if result['status'] != 'passed':
            result['log_tail'] = '\n'.join(log_text.splitlines()[-35:])
        (trial / 'result.json').write_text(json.dumps(result, indent=2))
        results.append(result)
        results_path.write_text(json.dumps(results, indent=2))
        summary = {k:v for k,v in result.items() if k not in ('records', 'log_tail')}
        print('BENCH_FINISHED '+json.dumps(summary), flush=True)
        if result['status'] != 'passed':
            print(result.get('log_tail', ''), flush=True)
            if not args.continue_after_failure:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=POLICY/'alphanist/config/benchmark.yaml')
    parser.add_argument('--bank', type=Path, default=Path('/nfs_us/david_chen/real2sim2real_data/alphanist_reset_bank/delivery_single_dish/debug_reset_bank.pt'))
    parser.add_argument('--counts', type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument('--iterations', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=1200)
    parser.add_argument('--output', type=Path, default=Path('/nfs_us/david_chen/rl_ckpt/delivery_single_dish/alphanist_parallel_benchmark')/datetime.now().astimezone().strftime('%Y%m%d/%H%M%S'))
    parser.add_argument('--continue-after-failure', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--num-envs', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--trial-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 1 or any(n < 1 for n in args.counts):
        parser.error('counts, measured iterations and warmup iterations must be positive')
    if args.worker:
        worker(args)
    else:
        supervise(args)


if __name__ == '__main__':
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
