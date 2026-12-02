"""Global-batch Flow-GRPO update across ranks (torch.distributed), on top of actor.Actor.

The 1-env debug run took one Adam step per 32 samples (16 steps per ~400-sample update) and drifted. Here every rank
splits its local samples into K chunks, K = round(global samples / global_batch) agreed across ranks, and each chunk is
one optimizer step: per-micro-batch gradients accumulate in fp32 on the master copies, are summed across ranks, and the
loss is normalised by the global number of samples in that step, so one step = the mean over ~global_batch samples.
Every rank applies the same reduced gradient to identical masters, so weights stay in sync without broadcasting.

Optional terms (user 2026-11-22, FT1 retry; both off by default, so older runs reproduce):
- kl_coef: KL to the frozen start policy at the sample's SDE step. Both are Gaussians with the same std, so per element
  KL = (mean - mean_ref)^2 / (2 std^2) (the Flow-GRPO form), averaged over the executed chunk x env action dims.
- bc_coef + bc_samples: flow-matching BC on this update's successful rollouts (in-loop rejection sampling). Target =
  the chunk the env executed (chain[-1], normalised, pad dims as sampled), openpi's loss (checked equal to
  PI0Pytorch.forward on identical noise/time, 2026-11-23):
  tau ~ Beta(1.5, 1) * 0.999 + 0.001, x_tau = tau * eps + (1 - tau) * a, MSE(v(x_tau, tau), eps - a). The BC samples are
  split over the same K optimizer steps and normalised by the global BC count per step.
- grad_split: log the local pre-clip gradient norms of the RL part (GRPO + KL) and the BC part per step, to set bc_coef
  so BC anchors without swamping the GRPO signal (costs one fp32 copy of the trainable grads during the step).
- step0_*: log-ratio stats of the first optimizer step's samples, scored before any weight change; anything but
  ratio == 1 there is rollout (request batch) vs update (micro-batch) numerical noise (bf16 / TF32 kernels).
- check: after the steps, re-score up to `check_n` positive- and negative-advantage samples (and BC samples) with the
  new weights: check/dlogp_pos should be > 0 and check/dlogp_neg < 0 if the GRPO step points the right way.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.distributed as dist

from actor import Actor
from flow_sde import gaussian_logprob, get_timesteps, step_mean_std


def _allreduce_int(x: int, device) -> int:
    t = torch.tensor([x], device=device, dtype=torch.long)
    if dist.is_initialized():
        dist.all_reduce(t)
    return int(t.item())


def _allreduce_mean(total: float, n: int, device) -> float:
    t = torch.tensor([total, float(n)], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(t)
    return float(t[0] / t[1]) if t[1] > 0 else float("nan")


def _batch(actor: Actor, mb: list):
    dev = actor.device
    obs = actor._observation([x.inputs for x in mb])
    chains = torch.as_tensor(np.stack([x.chain for x in mb]), device=dev)
    idx = torch.as_tensor([x.idx for x in mb], device=dev, dtype=torch.long)
    with torch.no_grad():
        state, prefix_pad_masks, pkv = actor._prefix(obs)
    return chains, idx, state, prefix_pad_masks, pkv


def _step_logprob(actor: Actor, chains, idx, state, prefix_pad_masks, pkv, ts):
    """Mean/std of the stored SDE step and the log-prob of the stored next state, under the current weights."""
    cfg = actor.cfg
    ar = torch.arange(chains.shape[0], device=actor.device)
    x_pre, x_next = chains[ar, idx], chains[ar, idx + 1]
    v = actor.model.denoise_step(state, prefix_pad_masks, pkv, x_pre, ts[idx]).float()
    mean, std = step_mean_std(x_pre, v, idx, sde=torch.ones_like(idx, dtype=torch.bool),
                              noise_level=cfg.noise_level, num_steps=cfg.num_steps)
    lp = gaussian_logprob(x_next, mean, std)[:, :cfg.exec_chunk, :cfg.action_env_dim]
    return mean, std, lp, x_pre


def _bc_loss(actor: Actor, mb: list, gen: torch.Generator) -> torch.Tensor:
    """Per-sample flow-matching BC loss on the executed chunks of `mb` (openpi's training loss)."""
    cfg, dev = actor.cfg, actor.device
    chains, _, state, prefix_pad_masks, pkv = _batch(actor, mb)
    a = chains[:, -1]        # pad dims kept as sampled: normalised padding is ~+-1, not 0 (smoke 2026-11-23: zeroing
    B = a.shape[0]           # them gave BC loss 2.2 on the pad dims vs 0.02 on the real ones)
    tau = torch.distributions.Beta(torch.tensor(1.5, device=dev), torch.tensor(1.0, device=dev)).sample((B,))
    tau = tau * 0.999 + 0.001
    eps = torch.randn(a.shape, device=dev, generator=gen)
    x_tau = tau[:, None, None] * eps + (1 - tau[:, None, None]) * a
    v = actor.model.denoise_step(state, prefix_pad_masks, pkv, x_tau, tau).float()
    return ((v - (eps - a)) ** 2).mean(dim=(1, 2))


def update_global(actor: Actor, samples: list, advantages: np.ndarray, *, global_batch: int = 2048,
                  kl_coef: float = 0.0, bc_samples: list | None = None, bc_coef: float = 0.0,
                  check_n: int = 0, grad_split: bool = False) -> dict:
    cfg, dev, N = actor.cfg, actor.device, actor.cfg.num_steps
    ts = get_timesteps(N, dev)
    bc_samples = bc_samples if (bc_samples and bc_coef > 0) else []
    n_total = _allreduce_int(len(samples), dev)
    n_bc_total = _allreduce_int(len(bc_samples), dev)
    if n_total == 0 and n_bc_total == 0:
        return {"train/skipped_no_samples": 1}
    if kl_coef > 0 and actor.ref is None:
        raise RuntimeError("kl_coef > 0 needs actor.snapshot_reference()")
    k_steps = max(1, int(round(max(n_total, 1) / global_batch)))
    stats: dict[str, list[float]] = {k: [] for k in (
        "loss", "ratio_mean", "ratio_max", "ratio_min", "clip_frac", "approx_kl", "grad_norm", "logprob_new",
        "kl_ref", "bc_loss", "step0_abs_logratio", "step0_ratio_max", "step0_ratio_min", "gnorm_rl", "gnorm_bc")}
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(dev)
    gen = torch.Generator(device=dev).manual_seed(int(actor.np_rng.integers(1 << 31)))
    chunks, bc_chunks = [], []
    for _ in range(cfg.update_epochs):
        chunks += np.array_split(actor.np_rng.permutation(len(samples)), k_steps)
        bc_chunks += np.array_split(actor.np_rng.permutation(len(bc_samples)), k_steps)
    for ci, (chunk, bc_chunk) in enumerate(zip(chunks, bc_chunks)):
        n_step = _allreduce_int(len(chunk), dev)
        n_bc_step = _allreduce_int(len(bc_chunk), dev)
        for mst in actor.masters:
            mst.grad = None
        for s in range(0, len(chunk), cfg.micro_batch):
            sel = chunk[s:s + cfg.micro_batch]
            mb = [samples[j] for j in sel]
            adv = torch.as_tensor(advantages[sel], device=dev, dtype=torch.float32)
            old_lp = torch.as_tensor(np.stack([x.old_lp for x in mb]), device=dev)
            chains, idx, state, prefix_pad_masks, pkv = _batch(actor, mb)
            if kl_coef > 0:              # reference forward first: no live graph may hold the swapped weights
                with torch.no_grad(), actor.reference():
                    mean_ref, _, _, _ = _step_logprob(actor, chains, idx, state, prefix_pad_masks, pkv, ts)
            mean, std, lp, _ = _step_logprob(actor, chains, idx, state, prefix_pad_masks, pkv, ts)
            if cfg.logprob_type == "chunk":
                log_ratio = (lp - old_lp).sum(dim=(1, 2))
                ratio = torch.exp(log_ratio)
                per = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * adv)
            else:
                log_ratio = lp - old_lp
                ratio = torch.exp(log_ratio)
                a = adv[:, None, None]
                per = -torch.minimum(ratio * a, torch.clamp(ratio, 1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * a)
                per = per.mean(dim=(1, 2))          # token-mean within a sample, then sum over samples
            if kl_coef > 0:
                E, A = cfg.exec_chunk, cfg.action_env_dim
                kl = ((mean - mean_ref) ** 2 / (2 * std ** 2))[:, :E, :A].mean(dim=(1, 2))
                per = per + kl_coef * kl
                stats["kl_ref"].append(float(kl.mean()))
            loss = per.sum() / n_step
            loss.backward()
            _accumulate(actor)
            with torch.no_grad():
                stats["loss"].append(float(loss) * n_step / max(len(mb), 1))
                stats["ratio_mean"].append(float(ratio.mean()))
                stats["ratio_max"].append(float(ratio.max()))
                stats["ratio_min"].append(float(ratio.min()))
                stats["clip_frac"].append(float(((ratio - 1).abs() > cfg.clip_ratio).float().mean()))
                stats["approx_kl"].append(float(((ratio - 1) - log_ratio).mean()))
                stats["logprob_new"].append(float(lp.mean()))
                if ci == 0:              # before any optimizer step: ratio != 1 here is rollout-vs-update numerics
                    lr0 = lp - old_lp
                    stats["step0_abs_logratio"].append(float(lr0.abs().mean()))
                    stats["step0_ratio_max"].append(float(torch.exp(lr0).max()))
                    stats["step0_ratio_min"].append(float(torch.exp(lr0).min()))
        if grad_split and len(bc_chunk):        # local (pre-all-reduce, pre-clip) norms of the RL and BC parts
            g_rl = [None if m.grad is None else m.grad.clone() for m in actor.masters]
            stats["gnorm_rl"].append(_norm([m.grad for m in actor.masters]))
        for s in range(0, len(bc_chunk), cfg.micro_batch):
            mb = [bc_samples[j] for j in bc_chunk[s:s + cfg.micro_batch]]
            bc = _bc_loss(actor, mb, gen)
            (bc_coef * bc.sum() / n_bc_step).backward()
            _accumulate(actor)
            stats["bc_loss"].append(float(bc.mean()))
        if grad_split and len(bc_chunk):
            stats["gnorm_bc"].append(_norm([None if m.grad is None else (m.grad if g is None else m.grad - g)
                                            for m, g in zip(actor.masters, g_rl)]))
            del g_rl
        with torch.no_grad():
            for mst in actor.masters:
                if mst.grad is None:
                    mst.grad = torch.zeros_like(mst)
                if dist.is_initialized():
                    dist.all_reduce(mst.grad)
        grad_norm = torch.nn.utils.clip_grad_norm_(actor.masters, cfg.clip_grad)
        actor.opt.step()
        actor.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for prm, mst in zip(actor.params, actor.masters):
                if mst is not prm:
                    prm.copy_(mst.to(prm.dtype))
                prm.grad = None
        stats["grad_norm"].append(float(grad_norm))
    out = {f"train/{k}": float(np.mean(v)) for k, v in stats.items() if v}
    if stats["ratio_max"]:
        out["train/ratio_max"] = float(np.max(stats["ratio_max"]))
        out["train/ratio_min"] = float(np.min(stats["ratio_min"]))
    if stats["step0_ratio_max"]:
        out["train/step0_ratio_max"] = float(np.max(stats["step0_ratio_max"]))
        out["train/step0_ratio_min"] = float(np.min(stats["step0_ratio_min"]))
    if check_n > 0:
        out.update(_check(actor, samples, advantages, bc_samples, check_n, ts, gen, bc_before=stats["bc_loss"],
                          bc_global=n_bc_total))
    out.update({"train/optimizer_steps": len(chunks), "train/samples_local": len(samples),
                "train/samples_global": n_total, "train/bc_samples_global": n_bc_total,
                "time/update_s": time.monotonic() - t0,
                "mem/update_peak_alloc_gb": torch.cuda.max_memory_allocated(dev) / 2**30})
    return out


def _norm(grads) -> float:
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))


def _accumulate(actor: Actor) -> None:
    with torch.no_grad():
        for prm, mst in zip(actor.params, actor.masters):
            if mst is prm or prm.grad is None:
                continue
            g = prm.grad.float()
            mst.grad = g if mst.grad is None else mst.grad.add_(g)
            prm.grad = None


@torch.no_grad()
def _check(actor: Actor, samples, advantages, bc_samples, n, ts, gen, bc_before, bc_global: int) -> dict:
    """Did the update raise log-probs of positive-advantage steps and lower negative ones? (global means; every
    rank makes the same collective calls whatever its local sample counts)"""
    dev, out = actor.device, {}
    rng = np.random.default_rng(0)
    for name, sel in (("pos", np.flatnonzero(advantages > 0)), ("neg", np.flatnonzero(advantages < 0))):
        pick = rng.choice(sel, size=min(n, len(sel)), replace=False) if len(sel) else []
        tot, cnt = 0.0, 0
        for s in range(0, len(pick), actor.cfg.micro_batch):
            mb = [samples[j] for j in pick[s:s + actor.cfg.micro_batch]]
            old_lp = torch.as_tensor(np.stack([x.old_lp for x in mb]), device=dev)
            chains, idx, state, ppm, pkv = _batch(actor, mb)
            _, _, lp, _ = _step_logprob(actor, chains, idx, state, ppm, pkv, ts)
            tot += float((lp - old_lp).mean(dim=(1, 2)).sum())
            cnt += len(mb)
        out[f"check/dlogp_{name}"] = _allreduce_mean(tot, cnt, dev)
    if bc_global > 0:
        pick = rng.choice(len(bc_samples), size=min(n, len(bc_samples)), replace=False) if bc_samples else []
        tot = 0.0
        for s in range(0, len(pick), actor.cfg.micro_batch):
            tot += float(_bc_loss(actor, [bc_samples[j] for j in pick[s:s + actor.cfg.micro_batch]], gen).sum())
        out["check/bc_loss_after"] = _allreduce_mean(tot, len(pick), dev)
        out["check/bc_loss_during"] = float(np.mean(bc_before)) if bc_before else float("nan")
    return out
