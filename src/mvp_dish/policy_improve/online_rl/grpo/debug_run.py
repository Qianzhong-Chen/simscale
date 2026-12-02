"""Flow-GRPO debug run on us05: one Isaac env, pi0.5 10k (PyTorch export), W&B project r2s2r_online-rl.

Each update: one scene from the plan_v4 pool, `group_size` sequential 1-env episodes from the same start state
(SDE rollouts through our websocket policy server), group-relative advantages, then a clipped GRPO update of the
action expert in micro-batches of `micro_batch` chunks. Every `eval_every` updates: one plain-ODE episode with video.
Outputs (episodes, videos, metrics.jsonl, final expert weights) go to yamlab_output/.../online_rl/<run_name>/.

    bash run_debug.sh [debug_run.py args]      # through gpu_gate; see that script
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

import env_runner
from actor import Actor, ActorConfig
from mvp_dish import paths  # src/ is on sys.path via env_runner

OUT_ROOT = paths.output("mvp_dish/policy_improve/online_rl")


class ServerPolicy:
    """Batched-protocol policy for the matched runner; records SDE samples for the current episode."""

    def __init__(self, actor: Actor):
        self.actor = actor
        self.lock = threading.Lock()
        self.reset(explore=True)

    def reset(self, explore: bool) -> None:
        self.explore, self.samples, self.call_ms = explore, [], []

    def infer(self, request):
        obs = request["batch"] if "batch" in request else [request]
        with self.lock:
            actions, samples, ms = self.actor.act(obs, explore=self.explore)
            self.samples.extend(samples)
            self.call_ms.append(ms)
        if "batch" not in request:
            return {"actions": actions[0]}
        n = len(obs)
        return {"actions": actions, "policy_timing": {"infer_ms": ms, "batch_size": n, "microbatches": [n],
                                                      "model_batch_sizes": [n]}}


class GpuMemWatch:
    """Peak total GPU memory (all processes, incl. Isaac) between reset() and peak()."""

    def __init__(self, period_s: float = 2.0):
        self._peak, self._stop = 0.0, False
        threading.Thread(target=self._loop, args=(period_s,), daemon=True).start()

    def _loop(self, period_s):
        while not self._stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self._peak = max(self._peak, float(out.split()[0]) / 1024)
            except Exception:
                pass
            time.sleep(period_s)

    def reset(self) -> None:
        self._peak = 0.0

    def peak(self) -> float:
        return self._peak


def episode_metrics(ep: dict) -> dict:
    r = ep["run"]
    t = (r.get("summary") or {}).get("timings_s", {})
    res = r.get("result") or {}
    return {"process_wall_s": r["process_wall_s"], "eval_wall_s": t.get("evaluation_wall_s", float("nan")),
            "sim_s": t.get("sim_s", float("nan")), "policy_roundtrip_s": t.get("policy_roundtrip_s", float("nan")),
            "calls": len(ep["call_ms"]), "policy_ms_mean": float(np.mean(ep["call_ms"])) if ep["call_ms"] else float("nan"),
            "elapsed_sim_s": res.get("elapsed_sim_s", float("nan")), "rc": r["rc"], **ep["rw"]}


def log_video(wandb, path: Path, caption: str):
    if wandb is not None and path.exists():
        return wandb.Video(str(path), caption=caption, format="mp4")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--updates", type=int, default=10)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--scenes", nargs="+", default=env_runner.POOL)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--update-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--noise-level", type=float, default=0.5)
    ap.add_argument("--clip-ratio", type=float, default=0.2)
    ap.add_argument("--logprob-type", choices=("token", "chunk"), default="token")
    ap.add_argument("--adv-std-norm", action="store_true", help="divide by group std (RLinf default); off = Dr. GRPO")
    ap.add_argument("--speed-bonus", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--train-render", choices=("sparse", "dense"), default="sparse",
                    help="training rollouts; evals always render dense (parity + smooth video)")
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--wandb-project", default="r2s2r_online-rl")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if args.port == 8111:
        raise SystemExit("port 8111 is reserved")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"debug_1env_bs{args.micro_batch}_{stamp}"
    run_dir = OUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg = ActorConfig(lr=args.lr, noise_level=args.noise_level, clip_ratio=args.clip_ratio,
                      logprob_type=args.logprob_type, micro_batch=args.micro_batch,
                      update_epochs=args.update_epochs, seed=args.seed)
    config = {**vars(args), **{f"actor/{k}": v for k, v in dataclasses.asdict(cfg).items()},
              "start": "10k (pytorch_ckpt/10000)", "env": "1 Isaac env, matched runner, dense render, v2 bins",
              "exploit_detectors": "not wired (debug)", "run_dir": str(run_dir)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))

    mem = GpuMemWatch()
    actor = Actor(cfg)
    load_mem = torch.cuda.memory_allocated() / 2**30
    logging.info("actor loaded in %.1f s, %.2f GB allocated, %.0fM trainable of %.0fM",
                 actor.load_s, load_mem, actor.n_trainable / 1e6, actor.n_params / 1e6)

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    server = ServerPolicy(actor)
    meta = dict(actor.policy.metadata)
    meta.update(batched_vla_protocol=1, batch_plan_protocol=1, microbatch_size="auto",
                max_microbatch_size="request_size", policy="pim-online-rl flow-grpo debug")
    threading.Thread(target=WebsocketPolicyServer(server, host="127.0.0.1", port=args.port, metadata=meta).serve_forever,
                     daemon=True).start()
    env_runner.prepare_station(run_dir)

    wandb = None
    if not args.no_wandb:
        import wandb as _wandb
        wandb = _wandb
        wandb.init(project=args.wandb_project, name=run_name, config=config, dir=str(run_dir))
        wandb.log({"setup/actor_load_s": actor.load_s, "setup/actor_alloc_gb": load_mem,
                   "setup/trainable_M": actor.n_trainable / 1e6, "setup/params_M": actor.n_params / 1e6}, step=0)

    metrics_f = open(run_dir / "metrics.jsonl", "a")
    for u in range(args.updates):
        scene = args.scenes[u % len(args.scenes)]
        scene_path, n_obj = env_runner.scene_file(scene, run_dir)
        mem.reset()
        torch.cuda.reset_peak_memory_stats()
        t_roll = time.monotonic()
        group = []
        for g in range(args.group_size):
            server.reset(explore=True)
            ep_dir = run_dir / f"u{u:03d}" / f"g{g}"
            run = env_runner.run_episode(scene_path, ep_dir, run_dir, args.port, n_obj, render_mode=args.train_render)
            rw = env_runner.reward(run.get("result"), n_obj, speed_bonus=args.speed_bonus)
            ep = {"samples": server.samples, "call_ms": server.call_ms, "rw": rw, "run": run, "dir": ep_dir}
            group.append(ep)
            row = {"update": u, "g": g, "scene": scene, **episode_metrics(ep)}
            metrics_f.write(json.dumps({"kind": "episode", **row}) + "\n")
            metrics_f.flush()
            logging.info("u%d g%d %s: reward %.3f placed %.2f success %d calls %d wall %.0fs", u, g, scene,
                         rw["reward"], rw["placed_frac"], rw["success"], len(ep["call_ms"]), run["process_wall_s"])
        rollout_s = time.monotonic() - t_roll
        rollout_alloc = torch.cuda.max_memory_allocated() / 2**30
        rollout_gpu = mem.peak()

        rewards = np.array([e["rw"]["reward"] for e in group])
        adv_ep = rewards - rewards.mean()
        if args.adv_std_norm:
            adv_ep = adv_ep / (rewards.std() + 1e-6)
        samples, adv = [], []
        for e, a in zip(group, adv_ep):
            samples += e["samples"]
            adv += [a] * len(e["samples"])
        eps = [episode_metrics(e) for e in group]
        log = {"rollout/scene": scene, "rollout/n_objects": n_obj,
               "rollout/reward_mean": float(rewards.mean()), "rollout/reward_std": float(rewards.std()),
               "rollout/success_rate": float(np.mean([e["success"] for e in eps])),
               "rollout/placed_frac": float(np.mean([e["placed_frac"] for e in eps])),
               "rollout/time_s_mean": float(np.nanmean([e["time_s"] for e in eps])) if any(e["success"] for e in eps) else float("nan"),
               "rollout/bonus_mean": float(np.mean([e["bonus"] for e in eps])),
               "rollout/unknown_objects": int(sum(e["unknown"] for e in eps)),
               "rollout/failed_processes": int(sum(e["rc"] != 0 for e in eps)),
               "time/rollout_s": rollout_s,
               "time/episode_process_s": float(np.mean([e["process_wall_s"] for e in eps])),
               "time/episode_eval_wall_s": float(np.nanmean([e["eval_wall_s"] for e in eps])),
               "time/isaac_startup_teardown_s": float(np.nanmean([e["process_wall_s"] - e["eval_wall_s"] for e in eps])),
               "time/sim_s": float(np.nanmean([e["sim_s"] for e in eps])),
               "time/policy_ms_per_call": float(np.nanmean([e["policy_ms_mean"] for e in eps])),
               "time/calls_per_episode": float(np.mean([e["calls"] for e in eps])),
               "mem/rollout_actor_peak_alloc_gb": rollout_alloc, "mem/rollout_gpu_total_peak_gb": rollout_gpu}
        if rewards.std() < 1e-6 or not samples:
            log["train/skipped_zero_spread"] = 1
        else:
            mem.reset()
            log.update(actor.update(samples, np.asarray(adv, dtype=np.float32)))
            log["mem/update_gpu_total_peak_gb"] = mem.peak()
            log["train/skipped_zero_spread"] = 0
        log["time/cycle_s"] = time.monotonic() - t_roll
        if wandb is not None:
            best, worst = int(np.argmax(rewards)), int(np.argmin(rewards))
            for tag, k in (("best", best), ("worst", worst)):
                v = log_video(wandb, group[k]["dir"] / "episode_00" / "video.mp4",
                              f"u{u} {scene} g{k} reward {rewards[k]:.2f}")
                if v is not None:
                    log[f"video/rollout_{tag}"] = v

        if args.eval_every and (u + 1) % args.eval_every == 0:
            server.reset(explore=False)
            ep_dir = run_dir / f"u{u:03d}" / "eval"
            run = env_runner.run_episode(scene_path, ep_dir, run_dir, args.port, n_obj, render_mode="dense")
            rw = env_runner.reward(run.get("result"), n_obj, speed_bonus=args.speed_bonus)
            log.update({"eval/reward": rw["reward"], "eval/success": rw["success"], "eval/placed_frac": rw["placed_frac"],
                        "eval/time_s": rw["time_s"]})
            v = log_video(wandb, ep_dir / "episode_00" / "video.mp4", f"eval u{u} {scene} reward {rw['reward']:.2f}")
            if v is not None:
                log["video/eval"] = v
            server.reset(explore=True)

        plain = {k: v for k, v in log.items() if not k.startswith("video/")}
        metrics_f.write(json.dumps({"kind": "update", "update": u, **plain}) + "\n")
        metrics_f.flush()
        logging.info("update %d: %s", u, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                      for k, v in plain.items()}))
        if wandb is not None:
            wandb.log(log, step=u + 1)

    if args.save_final:
        (run_dir / "ckpt").mkdir(exist_ok=True)
        actor.save_trainable(run_dir / "ckpt" / "expert_final.safetensors")
    metrics_f.close()
    if wandb is not None:
        wandb.finish()
    logging.info("done: %s", run_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    main()
