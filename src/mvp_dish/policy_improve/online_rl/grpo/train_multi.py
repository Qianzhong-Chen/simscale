"""Flow-GRPO online RL for pi0.5 (PyTorch 10k) with batched Isaac rollouts on every GPU (torchrun, one rank per GPU).

Per update: the training scenes (default 8: 4 real successes + 4 real fails, user 2026-11-20 "do B") each get one GRPO
group of `group_size` (32) envs from the identical start. Groups are packed into waves: rank r runs `procs_per_gpu`
runner processes at once, each with up to `max_envs` envs on cuda:r against its own policy server (port
base + rank * procs_per_gpu + j; all servers share the rank's actor under one lock). The runner's per-env Python loop is
single-threaded, so 2 processes x 32 envs per GPU (user 2026-11-20: "switch at u10") finish a wave faster than
1 x 64; 4 x A6000 x 2 x 32 = 8 x 32 = 256 episodes in one wave. Each env's SDE samples are the batched calls it was still running for (the runner's
per-env `inferences`). Advantage = reward - group mean (Dr. GRPO; zero-spread groups dropped). The update takes one
optimizer step per ~`global_batch` samples across ranks (ddp_update.update_global), 1 epoch.
Eval (plain ODE, sparse render): before training, every `eval_every` updates and at the end, on the training scenes plus
held-out scenes (F7 not trained + E1 multi-object), `eval_per_scene` episodes each; the expert weights are saved then.
Rank 0 writes metrics.jsonl (update / group / eval rows); us05 mirrors it to W&B (wandb_mirror.py), so no W&B
credentials live on the instance. Rollout videos: best + worst env per group kept; eval: one per scene.
FT1 retry options (user 2026-11-22; all off by default): --kl-coef (KL to the start checkpoint at the SDE step),
--bc-coef (flow-matching BC on every successful rollout of the update = in-loop rejection sampling), --check-n (re-score
+/- advantage samples after the update), --gap-max (stop before the first update, exit code 3 and no DONE, if the ODE eval
on the training scenes beats the SDE rollouts by more than this; --eval-start-train-per-scene sizes that eval),
--grad-split (RL vs BC gradient norms), --start-label.

    torchrun --nproc_per_node 4 train_multi.py --run-name <name> [args]       (lambda/run_train.sh)

Defaults off Lambda (PIM_* unset): start checkpoint = FT1 under YAMLAB_ASSETS, runs under YAMLAB_OUTPUT, station
(camera_config.json + initial_joints.json) built into <run dir>/station on first use (src/mvp_dish/paths.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import env_runner
from actor import Actor, ActorConfig
from ddp_update import update_global
from mvp_dish import paths  # src/ is on sys.path via env_runner

TRAIN_SCENES = ["091648_322_1bb42618", "090758_581_59ac0a17", "091028_181_243b9f62", "090355_861_32712a7a",  # P
                "090215_558_4658e785", "091218_850_64f29a65", "085155_456_66c122ed", "092040_719_7324bcab"]  # F7
HELDOUT_SCENES = ["085952_579_512f016d", "091502_838_b7bdf76d",                                          # F7, not trained
                  "085728_938_f795b035", "090612_356_370bcf92", "091841_385_cdb0767b"]                    # E1 multi-object


class WaveServer:
    """Batched-protocol policy server state for one rank: every call's per-env SDE samples, in call order."""

    def __init__(self, actor: Actor, lock: threading.Lock):
        self.actor, self.lock = actor, lock
        self.reset(explore=True)

    def reset(self, explore: bool) -> None:
        self.explore, self.calls, self.call_ms = explore, [], []

    def infer(self, request):
        obs = request["batch"] if "batch" in request else [request]
        with self.lock:
            actions, samples, ms = self.actor.act(obs, explore=self.explore)
            self.calls.append(samples)
            self.call_ms.append(ms)
        if "batch" not in request:
            return {"actions": actions[0]}
        n = len(obs)
        return {"actions": actions, "policy_timing": {"infer_ms": ms, "batch_size": n, "microbatches": [n],
                                                      "model_batch_sizes": [n]}}


class GpuMem:
    def __init__(self, index: int, period_s: float = 2.0):
        self.index, self._peak = index, 0.0
        threading.Thread(target=self._loop, args=(period_s,), daemon=True).start()

    def _loop(self, period_s):
        while True:
            try:
                out = subprocess.run(["nvidia-smi", f"--id={self.index}", "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                self._peak = max(self._peak, float(out.split()[0]) / 1024)
            except Exception:
                pass
            time.sleep(period_s)

    def take(self) -> float:
        p, self._peak = self._peak, 0.0
        return p


def drop_videos(wave_dir: Path, keep: set[int], n: int) -> None:
    for i in range(n):
        if i not in keep:
            f = wave_dir / f"episode_{i:02d}" / "video.mp4"
            if f.exists():
                f.unlink()


def run_rank_wave(server: WaveServer, scene_ids: list[str], wave_dir: Path, args, rank: int, explore: bool,
                  port: int) -> dict:
    """Run one runner process of this rank's env slots; return per-env rows (+ samples when exploring)."""
    n_obj = env_runner.write_scenes(scene_ids, wave_dir / "scenes.json")
    server.reset(explore=explore)
    t0 = time.monotonic()
    logging.info("wave start: %d envs -> %s", len(scene_ids), wave_dir.name)
    run = env_runner.run_wave(wave_dir / "scenes.json", wave_dir, Path(args.station), port,
                              len(scene_ids), device=f"cuda:{rank}", per_object_s=args.per_object_s,
                              render_mode="sparse", timeout_s=args.wave_timeout_s,
                              visible_gpu=rank if args.isolate_gpu else None)
    wall = time.monotonic() - t0
    logging.info("wave runner exited rc=%s after %.0f s", run["rc"], wall)
    calls, envs = server.calls, []
    for i, (sid, res) in enumerate(zip(scene_ids, run["results"])):
        rw = env_runner.reward(res, n_obj[i], speed_bonus=args.speed_bonus)
        n_inf = min(int(res.get("inferences", 0)), len(calls)) if res else 0
        row = {"slot": i, "scene": sid, "n_objects": n_obj[i], "inferences": n_inf, "ok": res is not None,
               "elapsed_sim_s": float(res.get("elapsed_sim_s", float("nan"))) if res else float("nan"),
               "finish_reason": res.get("finish_reason") if res else None, **rw}
        if explore:
            row["samples"] = [calls[c][i] for c in range(n_inf)] if res else []
        envs.append(row)
    t = (run.get("summary") or {}).get("timings_s", {})
    meta = {"rc": run["rc"], "wall_s": wall, "calls": len(calls),
            "policy_ms_per_call": float(np.mean(server.call_ms)) if server.call_ms else float("nan"),
            "eval_wall_s": t.get("evaluation_wall_s", float("nan")), "sim_s": t.get("sim_s", float("nan")),
            "n_envs": len(scene_ids), "failed_envs": sum(not e["ok"] for e in envs)}
    logging.info("wave rows built")
    return {"envs": envs, "meta": meta}


def run_procs(jobs: list[dict]) -> list[dict]:
    """Run run_rank_wave jobs (one per runner process) concurrently in threads; results in job order."""
    out, errs = [None] * len(jobs), []

    def one(i, job):
        try:
            out[i] = run_rank_wave(**job)
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errs.append(e)

    ts = [threading.Thread(target=one, args=(i, j)) for i, j in enumerate(jobs)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    return out


def proc_dir(base: Path, rank: int, j: int, procs: int) -> Path:
    return base / (f"r{rank}" if procs == 1 else f"r{rank}p{j}")


def gather(obj, group):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj, group=group)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-root", default=os.environ.get("PIM_OUT_ROOT")
                    or str(paths.output("mvp_dish/policy_improve/online_rl/runs")))
    ap.add_argument("--ckpt-dir", default=os.environ.get("PIM_CKPT")
                    or str(paths.assets("mvp_dish/policy_improve/online_rl/ft1_pytorch_1999")))
    ap.add_argument("--station", default=os.environ.get("PIM_STATION"),
                    help="dir with camera_config.json + initial_joints.json (default: built in <run dir>/station)")
    ap.add_argument("--scenes", nargs="+", default=TRAIN_SCENES)
    ap.add_argument("--heldout-scenes", nargs="*", default=HELDOUT_SCENES)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--max-envs", type=int, default=32, help="envs per runner process")
    ap.add_argument("--procs-per-gpu", type=int, default=1, help="runner processes per GPU per wave")
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=11.0, help="stop starting new updates after this wall time")
    ap.add_argument("--global-batch", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--update-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--noise-level", type=float, default=0.5)
    ap.add_argument("--clip-ratio", type=float, default=0.2)
    ap.add_argument("--logprob-type", choices=("token", "chunk"), default="token")
    ap.add_argument("--adv-std-norm", action="store_true")
    ap.add_argument("--speed-bonus", type=float, default=0.5)
    ap.add_argument("--speed-ref-s-per-dish", type=float, default=20.0,
                    help="T_ref per dish for the speed bonus; 20 s = sim median at 10k (debug run), real was 9 s")
    ap.add_argument("--per-object-s", type=float, default=30.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-per-scene", type=int, default=8)
    ap.add_argument("--eval-at-start", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wave-timeout-s", type=float, default=3600.0)
    ap.add_argument("--isolate-gpu", action=argparse.BooleanOptionalAction, default=True,
                    help="runner sees only its rank's GPU (CUDA_VISIBLE_DEVICES), so rendering stays on that card")
    ap.add_argument("--base-port", type=int, default=8124)
    ap.add_argument("--seed", type=int, default=400000)
    ap.add_argument("--init-expert", default=None, help="safetensors from save_trainable (resume)")
    ap.add_argument("--start-label", default="", help="what --ckpt-dir is, for config.json (e.g. FT1 PyTorch)")
    ap.add_argument("--kl-coef", type=float, default=0.0, help="KL to the start checkpoint at the SDE step (0 = off)")
    ap.add_argument("--bc-coef", type=float, default=0.0,
                    help="flow-matching BC on this update's successful rollouts (in-loop rejection sampling; 0 = off)")
    ap.add_argument("--check-n", type=int, default=0,
                    help="re-score this many +adv / -adv samples after each update (check/dlogp_pos > 0 > _neg)")
    ap.add_argument("--grad-split", action="store_true", help="log RL vs BC gradient norms per optimizer step")
    ap.add_argument("--gap-max", type=float, default=None,
                    help="before the first update: stop if ODE eval (train scenes) - SDE rollout success > this")
    ap.add_argument("--eval-start-train-per-scene", type=int, default=None,
                    help="episodes per training scene in eval_u0000 (default --eval-per-scene); tightens the gap check")
    ap.add_argument("--start-update", type=int, default=0)
    args = ap.parse_args()
    P = args.procs_per_gpu
    if args.base_port <= 8111 < args.base_port + 8 * P:
        raise SystemExit("port 8111 is reserved")
    env_runner.REAL_S_PER_DISH = args.speed_ref_s_per_dish

    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    gloo = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=3))
    run_dir = Path(args.out_root) / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        if args.station is None:
            (run_dir / "station").mkdir(exist_ok=True)
            env_runner.prepare_station(run_dir / "station")
    dist.barrier(group=gloo)
    args.station = args.station or str(run_dir / "station")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s r{rank} %(message)s", force=True,
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / f"rank{rank}.log")])

    cfg = ActorConfig(ckpt_dir=args.ckpt_dir, lr=args.lr, noise_level=args.noise_level, clip_ratio=args.clip_ratio,
                      logprob_type=args.logprob_type, micro_batch=args.micro_batch, update_epochs=args.update_epochs,
                      seed=args.seed + rank + 1009 * args.start_update)   # resume: fresh SDE noise stream
    actor = Actor(cfg, device=f"cuda:{rank}")
    if args.kl_coef > 0:
        actor.snapshot_reference()            # the start checkpoint, before any resume weights
    if args.init_expert:
        from safetensors.torch import load_file
        sd = load_file(args.init_expert)
        with torch.no_grad():
            for name, p in actor.model.named_parameters():
                if name in sd:
                    p.copy_(sd[name].to(p.device, p.dtype))
            for prm, mst in zip(actor.params, actor.masters):
                if mst is not prm:
                    mst.copy_(prm.float())
        logging.info("loaded %d expert tensors from %s", len(sd), args.init_expert)
    logging.info("actor loaded in %.1f s; %.0fM trainable", actor.load_s, actor.n_trainable / 1e6)

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    act_lock = threading.Lock()
    servers = [WaveServer(actor, act_lock) for _ in range(P)]
    ports = [args.base_port + rank * P + j for j in range(P)]
    meta = dict(actor.policy.metadata)
    meta.update(batched_vla_protocol=1, batch_plan_protocol=1, microbatch_size="auto",
                max_microbatch_size="request_size", policy="pim-online-rl flow-grpo multi")
    for srv, port in zip(servers, ports):
        threading.Thread(target=WebsocketPolicyServer(srv, host="127.0.0.1", port=port,
                                                      metadata=meta).serve_forever, daemon=True).start()
    mem = GpuMem(rank)

    if rank == 0:
        config = {**vars(args), "world": world, **{f"actor/{k}": v for k, v in dataclasses.asdict(cfg).items()},
                  "start": f"{args.start_label or 'PyTorch'} ({args.ckpt_dir})", "env": "matched runner, batched envs, sparse render, v2 bins",
                  "exploit_detectors": "not wired", "run_dir": str(run_dir)}
        cfg_name = "config.json" if args.start_update == 0 or not (run_dir / "config.json").exists() \
            else f"config_u{args.start_update:04d}.json"                 # resume: keep the original config
        (run_dir / cfg_name).write_text(json.dumps(config, indent=1, default=str))
        metrics_f = open(run_dir / "metrics.jsonl", "a")

    def write(row):
        if rank == 0:
            metrics_f.write(json.dumps(row, default=float) + "\n")
            metrics_f.flush()

    # ---- eval ------------------------------------------------------------------------------------------------
    def evaluate(u: int, tag: str, per_train: int | None = None) -> dict:
        scenes = list(args.scenes) + list(args.heldout_scenes)
        per_train = per_train or args.eval_per_scene
        n_k = {s: per_train if s in args.scenes else args.eval_per_scene for s in scenes}
        slots = [(s, k) for k in range(max(n_k.values())) for s in scenes if k < n_k[s]]
        per_wave = world * P * args.max_envs
        t0 = time.monotonic()
        rows = []
        for w in range(0, len(slots), per_wave):
            mine = [x for j, x in enumerate(slots[w:w + per_wave]) if j % world == rank]
            n = -(-len(mine) // P) if mine else 0
            parts = [mine[j * n:(j + 1) * n] for j in range(P)] if mine else []
            jobs, dirs = [], []
            for j, part in enumerate(parts):
                if part:
                    d = proc_dir(run_dir / f"{tag}" / f"w{w // per_wave}", rank, j, P)
                    jobs.append(dict(server=servers[j], scene_ids=[s for s, _ in part], wave_dir=d, args=args,
                                     rank=rank, explore=False, port=ports[j]))
                    dirs.append((d, part))
            for (d, part), res in zip(dirs, run_procs(jobs)):
                keep = {i for i, (s, k) in enumerate(part) if k == 0}
                drop_videos(d, keep, len(part))
                for i, e in enumerate(res["envs"]):
                    e.update(k=part[i][1], video=str((d / f"episode_{i:02d}" / "video.mp4").relative_to(run_dir))
                             if i in keep else None)
                    rows.append(e)
            dist.barrier(group=gloo)
        allrows = sum(gather(rows, gloo), [])
        # Envs of a crashed runner (no result.json, e.g. an Isaac render-annotator TypeError at startup) are not policy
        # failures: leave them out of every rate, as the rollout stats do (2026-11-23: 29/232 crashed at FT1 u0).
        failed = sum(not r["ok"] for r in allrows)
        allrows = [r for r in allrows if r["ok"]]
        if rank == 0:
            out = {"kind": "eval", "update": u, "tag": tag, "time/eval_s": time.monotonic() - t0,
                   "eval/failed_envs": failed}
            for name, group in (("train", args.scenes), ("heldout", args.heldout_scenes), ("all", scenes)):
                rs = [r for r in allrows if r["scene"] in group]
                if rs:
                    out[f"eval/{name}/success"] = float(np.mean([r["success"] for r in rs]))
                    out[f"eval/{name}/placed_frac"] = float(np.mean([r["placed_frac"] for r in rs]))
                    out[f"eval/{name}/n"] = len(rs)
            for s in scenes:
                rs = [r for r in allrows if r["scene"] == s]
                out[f"eval_scene/{s[:6]}/success"] = float(np.mean([r["success"] for r in rs])) if rs else float("nan")
                out[f"eval_scene/{s[:6]}/placed_frac"] = float(np.mean([r["placed_frac"] for r in rs])) if rs else float("nan")
            out["videos"] = {r["scene"][:6]: r["video"] for r in allrows if r.get("video")}
            write(out)
            logging.info("EVAL %s u%d: train %.3f heldout %.3f (placed %.3f / %.3f) in %.0f s", tag, u,
                         out.get("eval/train/success", float("nan")), out.get("eval/heldout/success", float("nan")),
                         out.get("eval/train/placed_frac", float("nan")), out.get("eval/heldout/placed_frac", float("nan")),
                         out["time/eval_s"])
            (run_dir / "ckpt").mkdir(exist_ok=True)
            actor.save_trainable(run_dir / "ckpt" / f"expert_u{u:04d}.safetensors")
        torch.cuda.empty_cache()
        dist.barrier(group=gloo)
        return gather(out if rank == 0 else None, gloo)[0]

    t_start = time.monotonic()
    eval0 = None
    if args.eval_at_start and args.start_update == 0:
        eval0 = evaluate(0, "eval_u0000", per_train=args.eval_start_train_per_scene)

    # ---- training ----------------------------------------------------------------------------------------------
    gps = max(1, args.max_envs // args.group_size)          # groups per runner process
    done = args.start_update
    gap_stop = False
    for u in range(args.start_update, args.updates):
        if time.monotonic() - t_start > args.hours * 3600:
            logging.info("time budget reached before update %d", u)
            break
        t_cycle = time.monotonic()
        order = list(np.random.default_rng(args.seed + 7919 * u).permutation(len(args.scenes)))
        slots = [order[i:i + gps] for i in range(0, len(order), gps)]
        waves = [slots[w:w + world * P] for w in range(0, len(slots), world * P)]
        groups, metas = [], []
        mem.take()
        torch.cuda.reset_peak_memory_stats()
        for w, wave in enumerate(waves):
            jobs, mine = [], []
            for j in range(P):                        # rank r's processes take wave slots r, r + world, ...
                if rank + world * j < len(wave):
                    scene_idx = wave[rank + world * j]
                    scene_ids = [args.scenes[i] for i in scene_idx for _ in range(args.group_size)]
                    wave_dir = proc_dir(run_dir / f"u{u:04d}" / f"w{w}", rank, j, P)
                    jobs.append(dict(server=servers[j], scene_ids=scene_ids, wave_dir=wave_dir, args=args, rank=rank,
                                     explore=True, port=ports[j]))
                    mine.append((scene_idx, scene_ids, wave_dir))
            for (scene_idx, scene_ids, wave_dir), res in zip(mine, run_procs(jobs)):
                metas.append(res["meta"])
                for gi, si in enumerate(scene_idx):
                    envs = res["envs"][gi * args.group_size:(gi + 1) * args.group_size]
                    rewards = np.array([e["reward"] for e in envs])
                    best, worst = int(np.argmax(rewards)), int(np.argmin(rewards))
                    off = gi * args.group_size
                    groups.append({"scene": args.scenes[si], "envs": envs, "best": off + best, "worst": off + worst,
                                   "dir": wave_dir})
                drop_videos(wave_dir, {g["best"] for g in groups if g["dir"] == wave_dir} |
                            {g["worst"] for g in groups if g["dir"] == wave_dir}, len(scene_ids))
            dist.barrier(group=gloo)
        rollout_s = time.monotonic() - t_cycle
        logging.info("u%d rollouts done in %.0f s", u, rollout_s)
        rollout_alloc, rollout_gpu = torch.cuda.max_memory_allocated() / 2**30, mem.take()

        samples, adv, group_rows, bc_samples = [], [], [], []
        for g in groups:
            ok = [e for e in g["envs"] if e["ok"]]
            if args.bc_coef > 0:               # every success, also from zero-spread groups (rejection sampling)
                for e in ok:
                    if e["success"]:
                        bc_samples += e["samples"]
            r = np.array([e["reward"] for e in ok]) if ok else np.zeros(0)
            spread = float(r.std()) if len(r) else 0.0
            used = len(ok) >= 2 and spread > 1e-6
            if used:
                a = r - r.mean()
                if args.adv_std_norm:
                    a = a / (spread + 1e-6)
                for e, ai in zip(ok, a):
                    samples += e["samples"]
                    adv += [float(ai)] * len(e["samples"])
            group_rows.append({
                "kind": "group", "update": u, "scene": g["scene"], "n": len(g["envs"]), "ok": len(ok),
                "success": float(np.mean([e["success"] for e in ok])) if ok else float("nan"),
                "placed_frac": float(np.mean([e["placed_frac"] for e in ok])) if ok else float("nan"),
                "reward_mean": float(r.mean()) if len(r) else float("nan"), "reward_std": spread,
                "bonus_mean": float(np.mean([e["bonus"] for e in ok])) if ok else float("nan"),
                "time_s_success_mean": float(np.nanmean([e["time_s"] for e in ok if e["success"]]))
                if any(e["success"] for e in ok) else float("nan"),
                "calls_mean": float(np.mean([e["inferences"] for e in ok])) if ok else float("nan"),
                "used": used, "samples": sum(len(e["samples"]) for e in ok) if used else 0,
                "video_best": str((g["dir"] / f"episode_{g['best']:02d}" / "video.mp4").relative_to(run_dir)),
                "video_worst": str((g["dir"] / f"episode_{g['worst']:02d}" / "video.mp4").relative_to(run_dir))})
        for g in groups:
            for e in g["envs"]:
                e.pop("samples", None)
        all_groups = sum(gather(group_rows, gloo), [])
        n_env = sum(r["ok"] for r in all_groups)
        sde_success = float(np.nansum([r["success"] * r["ok"] for r in all_groups]) / max(n_env, 1))
        if u == 0 and eval0 is not None:
            ode_train = eval0.get("eval/train/success", float("nan"))
            gap = ode_train - sde_success
            stop = args.gap_max is not None and gap > args.gap_max
            write({"kind": "gap_check", "update": u, "ode_train_success": ode_train,
                   "ode_train_n": eval0.get("eval/train/n"), "sde_rollout_success": sde_success,
                   "sde_rollout_n": n_env, "gap": gap, "gap_max": args.gap_max, "stop": stop})
            logging.info("gap check: ODE train %.3f - SDE rollout %.3f = %.3f (max %s) -> %s", ode_train, sde_success,
                         gap, args.gap_max, "STOP before the first update" if stop else "ok")
            if stop:
                gap_stop = True
                break
        logging.info("u%d update start: %d local samples, %d BC samples", u, len(samples), len(bc_samples))
        train_log = update_global(actor, samples, np.asarray(adv, dtype=np.float32), global_batch=args.global_batch,
                                  kl_coef=args.kl_coef, bc_samples=bc_samples, bc_coef=args.bc_coef,
                                  check_n=args.check_n, grad_split=args.grad_split)
        del bc_samples
        torch.cuda.empty_cache()     # hand the update's activation cache back before the next wave's Isaac processes
        logging.info("u%d update done in %.1f s", u, train_log.get("time/update_s", float("nan")))
        train_log["mem/update_gpu_peak_gb"] = mem.take()

        logging.info("u%d gathered", u)
        all_metas = sum(gather(metas, gloo), [])
        all_train = gather({**train_log, "rollout_alloc": rollout_alloc, "rollout_gpu": rollout_gpu}, gloo)
        if rank == 0:
            for row in all_groups:
                write(row)
            n_env = sum(r["ok"] for r in all_groups)
            w_ = lambda k: float(np.nansum([r[k] * r["ok"] for r in all_groups]) / max(n_env, 1))
            log = {"kind": "update", "update": u, "time/rollout_s": rollout_s,
                   "rollout/episodes": n_env, "rollout/success_rate": w_("success"),
                   "rollout/placed_frac": w_("placed_frac"), "rollout/reward_mean": w_("reward_mean"),
                   "rollout/bonus_mean": w_("bonus_mean"),
                   "rollout/groups_used": int(sum(r["used"] for r in all_groups)),
                   "rollout/groups_zero_spread": int(sum(not r["used"] for r in all_groups)),
                   "rollout/failed_envs": int(sum(m["failed_envs"] for m in all_metas)),
                   "rollout/failed_processes": int(sum(m["rc"] != 0 for m in all_metas)),
                   "time/wave_wall_s_mean": float(np.mean([m["wall_s"] for m in all_metas])),
                   "time/wave_wall_s_max": float(np.max([m["wall_s"] for m in all_metas])),
                   "time/policy_ms_per_call": float(np.nanmean([m["policy_ms_per_call"] for m in all_metas])),
                   "time/calls_per_wave": float(np.mean([m["calls"] for m in all_metas])),
                   "mem/rollout_alloc_gb_max": max(t["rollout_alloc"] for t in all_train),
                   "mem/rollout_gpu_gb_max": max(t["rollout_gpu"] for t in all_train),
                   "mem/update_gpu_gb_max": max(t.get("mem/update_gpu_peak_gb", 0) for t in all_train)}
            for r in all_groups:
                log[f"scene/{r['scene'][:6]}/success"] = r["success"]
            for k, v in all_train[0].items():
                if k.startswith(("train/", "time/update", "check/")):
                    log[k] = v
            log["time/cycle_s"] = time.monotonic() - t_cycle
            log["time/elapsed_h"] = (time.monotonic() - t_start) / 3600
            write(log)
            logging.info("update %d: success %.3f placed %.3f groups %d/%d kl %.2e steps %s cycle %.0f s", u,
                         log["rollout/success_rate"], log["rollout/placed_frac"], log["rollout/groups_used"],
                         len(all_groups), log.get("train/approx_kl", float("nan")),
                         log.get("train/optimizer_steps"), log["time/cycle_s"])
        done = u + 1
        if args.eval_every and done % args.eval_every == 0:
            evaluate(done, f"eval_u{done:04d}")
    if gap_stop:                 # exit 3, no done row: run_train.sh writes no DONE, so finish.sh keeps the instance
        dist.barrier(group=gloo)  # for a relaunch at lower noise (eval_u0000 + the u0 rollouts stay in the run dir)
        dist.destroy_process_group()
        raise SystemExit(3)
    last = done
    if last > args.start_update and not (args.eval_every and last % args.eval_every == 0):
        evaluate(last, f"eval_u{last:04d}")
    if rank == 0:
        write({"kind": "done", "update": last, "elapsed_h": (time.monotonic() - t_start) / 3600})
        logging.info("done: %s", run_dir)
    dist.barrier(group=gloo)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
