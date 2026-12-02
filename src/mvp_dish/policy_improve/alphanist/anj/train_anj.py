"""AlphaNIST-J entry point: check / prepare / validate / smoke / train / eval (mirrors policy/train_alphanist.py).

    python train_anj.py --mode check                      # CPU only: config, assignment, pool, warm-start shapes
    python train_anj.py --mode prepare [--num-envs N]     # GPU: demo-style reset bank (anj/prepare.py)
    python train_anj.py --mode validate                   # GPU: release probe of every placement entry
    python train_anj.py --mode smoke --num-envs 8         # GPU: rollouts + one PPO update
    python train_anj.py [--updates N]                     # GPU: PPO (alphanist/runner.AlphaRunner), warm start
    python train_anj.py --mode eval --checkpoint X.pt     # GPU: alphanist/evaluation.py with the AlphaNIST-J env

Periodic and final evaluation (alphanist/periodic.py) launch policy/train_alphanist.py, the old env;
install_anj_eval_workers() redirects those workers to this script's --mode eval (the AlphaNIST-J env), so
evaluation.every_updates / at_end run in our env and the balanced-bank success rates reach the curriculum LR restarts
(learning_rate.CurriculumCosineLR.observe_evaluation), as in 013704. anj_v1.yaml keeps evaluation off.
config/anj_v2.yaml: the 013704 training setting (25 Hz, nearest arm, rest starts, success = dish in bin) on our assets.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import time

PROCESS_START = time.monotonic()
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy", HERE.parents[3]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config/anj_v1.yaml")
    parser.add_argument("--mode", choices=["check", "train", "prepare", "validate", "eval", "smoke"], default="train")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--bank", type=Path, help="override curriculum.bank (e.g. a smoke bank under yamlab_output)")
    parser.add_argument("--attempts", type=int, help="override curriculum.max_generation_attempts (prepare)")
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"),
                        help="override wandb.mode (default: the config's, offline); written into launch_config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                        help="nested config override, e.g. --set evaluation.num_envs=96 (repeatable)")
    parser.add_argument("--receipt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def install_anj_eval_workers():
    """Point alphanist/periodic.py's evaluation workers (periodic and final) at train_anj.py instead of
    policy/train_alphanist.py; the command is otherwise unchanged (--config <request> --mode eval --checkpoint X
    --worker). Idempotent; policy/alphanist stays unedited."""
    import alphanist.periodic as periodic
    if getattr(periodic.run_worker, "anj_redirect", False):
        return periodic.run_worker
    original = periodic.run_worker

    def run_worker(command, *args, **kwargs):
        command = list(command)
        if len(command) > 1 and Path(command[1]).name == "train_alphanist.py":
            command[1] = str(Path(__file__).resolve())
        return original(command, *args, **kwargs)
    run_worker.anj_redirect = True
    periodic.run_worker = run_worker
    return run_worker


def apply_overrides(config, items):
    """--set a.b.c=<json>: nested config overrides (e.g. evaluation.num_envs=96)."""
    for item in items or ():
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        node = config
        for part in path:
            node = node.setdefault(part, {})
        node[last] = json.loads(value)
    return config


def apply_wandb_mode(config, mode):
    """--wandb-mode: set wandb.mode before launch_config.yaml is written, so the worker logs the same way."""
    if mode is not None:
        config.setdefault("wandb", {})["mode"] = mode
    return config


def warm_start_report(config) -> dict:
    """CPU: build actor/critic for the AlphaNIST-J observation sizes and load the warm-start checkpoint strictly."""
    import torch
    from alphanist.model import make_models
    points = config["env"]["points"]
    links = config["env"]["robot_links_with_mesh"]
    num_points = points["dish"] + points["bin"] + links * points["robot_per_link"]
    proprio = 7 + 6 + 8 + 7 + 2  # link_6 pose, twist, 8 joints, previous action, progress (multi_env.get_observations)
    obs = {"point_cloud": torch.zeros(1, num_points, 3), "proprio": torch.zeros(1, proprio)}
    actor, critic = make_models(obs, config["model"])
    path = config["training"].get("init_checkpoint")
    report = {"num_points": num_points, "proprio_dim": proprio, "checkpoint": path}
    if path:
        data = torch.load(path, map_location="cpu", weights_only=False)
        report["checkpoint_format"] = data.get("format")
        for name, model in (("actor", actor), ("critic", critic)):
            model.load_state_dict(data[f"{name}_state_dict"])  # strict: raises on any shape/key mismatch
            report[f"{name}_loaded"] = True
        old = data["config"]["env"]
        report["checkpoint_env"] = {k: old.get(k) for k in ("physics_dt", "decimation", "joint_delta", "gripper_delta",
                                                             "robot_usd", "points")}
    return report


def check(config) -> dict:
    from anj.start_pool import StartPool
    assets = config["env"]["_assets"]
    pool = (StartPool(config["env"]["start_pool"], config["env"].get("jam_start_fraction", 1 / 3))
            if config["env"].get("start_mode", "pool") == "pool" else None)
    out = {"objects": len(assets["plates"]), "bins": len(assets["bins"]), "pairs": len(assets["pairs"]),
           "excluded": assets["excluded_flat_pairs"], "start_pool_valid": None if pool is None else int(pool.valid.sum()),
           "robot_usd": config["env"]["robot_usd"], "dt": config["env"]["physics_dt"] * config["env"]["decimation"],
           "warm_start": warm_start_report(config)}
    for key in ("robot_usd", "start_pool"):
        if config["env"].get(key) and not Path(config["env"][key]).is_file():
            raise FileNotFoundError(config["env"][key])
    return out


def main():
    from anj.assignment import load_config
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    from alphanist.model import split_model_config
    config["model"] = split_model_config(config["model"])
    apply_wandb_mode(config, args.wandb_mode)
    apply_overrides(config, args.set)
    if args.mode == "check":
        print(json.dumps(check(config), indent=1, default=str))
        return
    if args.resume:
        import torch
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved.get("format") != "alphanist_dish_ppo_v1" or "object_physics" not in saved["config"]["env"]:
            parser.error("resume requires an AlphaNIST-J training checkpoint")
        for key in ("env", "model", "curriculum"):
            config[key] = saved["config"][key]
    if args.bank is not None:
        config["curriculum"]["bank"] = str(args.bank)
    if args.attempts is not None:
        config["curriculum"]["max_generation_attempts"] = args.attempts
    if args.num_envs is not None:
        config["env"]["num_envs"] = args.num_envs
        pairs = len(config["env"]["_assets"]["pairs"])
        # prepare/validate need two slots per pair (cross-slot restore checks); training uses the 2/3 jam allocation
        config["env"]["slot_pair_indices"] = ([(i // 2) % pairs for i in range(args.num_envs)]
                                              if args.mode in ("prepare", "validate") else None)
    elif args.mode in ("prepare", "validate"):
        config["env"]["num_envs"] = len(config["env"]["_assets"]["pairs"]) * config["curriculum"]["generation_envs_per_pair"]
        config["env"]["slot_pair_indices"] = [i % len(config["env"]["_assets"]["pairs"])
                                              for i in range(config["env"]["num_envs"])]
    if args.updates is not None:
        config["training"]["total_updates"] = args.updates
    if args.mode == "prepare" and Path(config["curriculum"]["bank"]).exists():
        parser.error("reset bank already exists; select a different bank path in config to regenerate")
    if args.mode in ("train", "validate") and not Path(config["curriculum"]["bank"]).is_file():
        parser.error("configured reset bank is missing; prepare it with --mode prepare before training")
    logging = config.get("logging", {})
    if args.mode == "train" and not args.worker:
        from alphanist.console import run_worker
        import yaml
        run_dir = (args.run_dir if args.run_dir else Path(config["checkpoint"]["root"]) / config["task"] /
                   config["model_name"] / datetime.now().astimezone().strftime("%Y%m%d/%H%M%S")).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        launch_config = run_dir / "launch_config.yaml"
        launch_config.write_text(yaml.safe_dump(config, sort_keys=False))
        shutil.copyfile(args.config, run_dir / "source_config.yaml")
        print(f"Run: {run_dir}\nFull log: {run_dir / 'train.log'}", flush=True)
        with tempfile.TemporaryDirectory(prefix="anj_train_") as directory:
            receipt = Path(directory) / "result.json"
            argv = [a for a in sys.argv[1:]]
            run_worker([sys.executable, __file__, *argv, "--worker", "--receipt", str(receipt), "--run-dir", str(run_dir),
                        "--config", str(launch_config)], run_dir / "train.log", total=config["training"]["total_updates"],
                       initial=saved["updates"] if args.resume else 0, options=logging)
            checkpoint = json.loads(receipt.read_text())["checkpoint"]
            print(f"Training complete. Checkpoint: {checkpoint}", flush=True)
            if config.get("evaluation", {}).get("at_end"):
                install_anj_eval_workers()
                from alphanist.periodic import evaluate_checkpoint
                report = evaluate_checkpoint(config, checkpoint, options=logging)
                print(f"Evaluation: {report['successes']}/{report['trajectories']} successes. "
                      f"Results: {report['output']}", flush=True)
        return
    import random
    import numpy as np
    import torch
    seed = config["env"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if args.mode == "eval":
        import alphanist.multi_env
        from anj.env import AnJDishEnv
        alphanist.multi_env.MultiAssetDishEnv = AnJDishEnv  # evaluation.py imports the class at call time
        from alphanist.evaluation import evaluate
        if args.checkpoint is None:
            parser.error("--checkpoint is required for evaluation")
        evaluate(config, args.checkpoint)
        return
    from anj.env import AnJDishEnv
    env = AnJDishEnv(config["env"], config["curriculum"], load_bank=args.mode != "prepare",
                     allow_unprepared=args.mode in ("prepare", "smoke"),
                     sample_observations=args.mode not in ("prepare", "validate"))
    if args.mode == "prepare":
        from anj.prepare import prepare_anj_bank
        prepare_anj_bank(env, config)
    elif args.mode == "validate":
        from anj.prepare import validate_anj_bank
        validate_anj_bank(env, config)
    elif args.mode == "smoke":
        from alphanist.runner import make_algorithm
        alg = make_algorithm(env, config)
        report = {"num_envs": env.num_envs, "points": env.num_points}
        path = config["training"].get("init_checkpoint")
        if path:
            data = torch.load(path, map_location=env.device, weights_only=False)
            alg.actor.load_state_dict(data["actor_state_dict"])
            alg.critic.load_state_dict(data["critic_state_dict"])
            report["warm_start"] = str(path)
        obs = env.get_observations()
        before = alg.actor.cloud_encoder[1].weight.detach().clone()
        episodes = successes = 0
        report["seconds_to_first_rollout"] = round(time.monotonic() - PROCESS_START, 1)
        with torch.no_grad():
            for _ in range(config["training"]["rollout_steps"]):
                action = alg.act(obs)
                obs, reward, done, extras = env.step(action)
                assert all(torch.isfinite(v).all() for v in obs.values())
                episodes += int(done.sum())
                successes += int(extras["success"].sum())
                alg.process_env_step(obs, reward, done, {})
            alg.compute_returns(obs)
        losses = alg.update()
        assert all(np.isfinite(v) for v in losses.values())
        assert not torch.equal(before, alg.actor.cloud_encoder[1].weight)
        report.update(env_timings=getattr(env, "timings", None),
                      seconds_to_first_update=round(time.monotonic() - PROCESS_START, 1))
        report.update(loss=losses, episodes=episodes, successes=successes,
                      arms=torch.bincount(env.arm_index, minlength=2).tolist(),
                      bin_modes=torch.bincount(env.bin_mode, minlength=3).tolist(),
                      torch_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        print("ANJ_SMOKE " + json.dumps(report, default=str), flush=True)
    else:
        from alphanist.runner import AlphaRunner
        install_anj_eval_workers()  # periodic evaluation (evaluation.every_updates) in the AlphaNIST-J env
        runner = AlphaRunner(env, config, args.run_dir)
        print(f"AlphaNIST-J run directory: {runner.run_dir}", flush=True)
        checkpoint = runner.run(args.resume)
        if args.receipt:
            args.receipt.write_text(json.dumps(dict(checkpoint=str(checkpoint))))


if __name__ == "__main__":
    import traceback
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        code = 130
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
