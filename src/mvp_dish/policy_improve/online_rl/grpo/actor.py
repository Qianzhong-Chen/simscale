"""Flow-GRPO actor for pi0.5 (openpi PyTorch): SDE rollouts with log-probs, clipped GRPO update of the action expert.

Rollout (RLinf Pi0RL._predict_train style): the 10-step Euler sampler runs as usual, except one denoise step per
call (chosen uniformly) is a Flow-SDE step; we keep the whole chain and that step's Gaussian log-prob over the
executed chunk x env action dims. Training recomputes the frozen-VLM prefix (no grad), re-runs the action expert
at the stored chain state for the chosen step, and applies a PPO-style clipped ratio with group-relative advantages
(no critic). Only the action expert (+ its in/out/time projections) trains; bf16 weights get fp32 master copies.
"""
from __future__ import annotations

import contextlib
import dataclasses
import sys
import time
from pathlib import Path

import jax
import numpy as np
import torch
from openpi.models import model as model_lib
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.policies import policy_config
from openpi.training import config as train_config_lib

from flow_sde import gaussian_logprob, get_timesteps, step_mean_std

if str(Path(__file__).resolve().parents[5] / "src") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "src"))
from mvp_dish import paths  # noqa: E402  (YAMLAB_CKPT etc.; unset = NFS)

TRAINABLE_PREFIXES = ("paligemma_with_expert.gemma_expert.", "action_in_proj.", "action_out_proj.",
                      "time_mlp_in.", "time_mlp_out.", "action_time_mlp_in.", "action_time_mlp_out.")


@dataclasses.dataclass
class ActorConfig:
    config_name: str = "pi05_yam_delivery_variable_dish_full"
    ckpt_dir: str = str(paths.root("PI05_CKPT") / "delivery_variable_dish_full_30k/pytorch_ckpt/10000")
    num_steps: int = 10
    noise_level: float = 0.5
    exec_chunk: int = 50          # actions the runner executes per call (--chunk-steps)
    action_env_dim: int = 14      # YAM bimanual joints + grippers
    ignore_last: bool = False     # never pick the last denoise step for SDE
    lr: float = 5e-6
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    clip_grad: float = 1.0
    clip_ratio: float = 0.2
    logprob_type: str = "token"   # token: ratio per action element (token-mean); chunk: one ratio per chunk (sum)
    micro_batch: int = 32         # = optimizer batch (one step per micro-batch)
    update_epochs: int = 1
    seed: int = 0


@dataclasses.dataclass
class Sample:
    inputs: dict                  # transformed model inputs for one observation (numpy)
    chain: np.ndarray             # [num_steps + 1, horizon, model_action_dim] float32
    idx: int                      # SDE denoise step index
    old_lp: np.ndarray            # [exec_chunk, action_env_dim] float32


class Actor:
    def __init__(self, cfg: ActorConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        t0 = time.monotonic()
        tc = train_config_lib.get_config(cfg.config_name)
        self.policy = policy_config.create_trained_policy(tc, cfg.ckpt_dir, pytorch_device=device)
        self.model = self.policy._model
        self.model.eval()
        self.load_s = time.monotonic() - t0
        self.H = self.model.config.action_horizon
        self.D = self.model.config.action_dim
        self.gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)

        self.params, self.masters = [], []
        n_train = n_all = 0
        for name, p in self.model.named_parameters():
            n_all += p.numel()
            train = name.startswith(TRAINABLE_PREFIXES) and "lm_head" not in name  # expert lm_head is unused
            p.requires_grad_(train)
            if train:
                n_train += p.numel()
                self.params.append(p)
                self.masters.append(p if p.dtype == torch.float32 else p.detach().float().clone())
        self.n_trainable, self.n_params = n_train, n_all
        self.opt = torch.optim.AdamW(self.masters, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
                                     weight_decay=cfg.weight_decay)
        self.ref: list[torch.Tensor] | None = None

    # ---- frozen reference (KL anchor) --------------------------------------------------------------------
    def snapshot_reference(self) -> None:
        """Keep a copy of the current trainable weights (the start checkpoint) as the KL reference policy."""
        with torch.no_grad():
            self.ref = [p.detach().clone() for p in self.params]

    @contextlib.contextmanager
    def reference(self):
        """Run the model with the reference weights (swap .data, no copies). Use under no_grad, and never while a
        graph that saved the current weights is alive: run the reference forward before the grad forward."""
        assert self.ref is not None, "snapshot_reference() first"
        with torch.no_grad():
            for i, p in enumerate(self.params):
                p.data, self.ref[i] = self.ref[i], p.data
        try:
            yield
        finally:
            with torch.no_grad():
                for i, p in enumerate(self.params):
                    p.data, self.ref[i] = self.ref[i], p.data

    # ---- shared pieces -------------------------------------------------------------------------------
    def _observation(self, inputs: list[dict]) -> model_lib.Observation:
        merged = jax.tree.map(lambda *v: np.stack(v), *inputs)
        tensors = jax.tree.map(lambda x: torch.from_numpy(np.asarray(x)).to(self.device), merged)
        return model_lib.Observation.from_dict(tensors)

    def _prefix(self, obs: model_lib.Observation):
        m = self.model
        images, img_masks, lang_tokens, lang_masks, state = m._preprocess_observation(obs, train=False)
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att_4d = m._prepare_attention_masks_4d(att_2d)
        m.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, past_key_values = m.paligemma_with_expert.forward(
            attention_mask=att_4d, position_ids=position_ids, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True)
        return state, prefix_pad_masks, past_key_values

    # ---- rollout ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def act(self, observations: list[dict], *, explore: bool = True) -> tuple[np.ndarray, list[Sample], float]:
        """Sample one action chunk per observation. explore=False is the plain ODE sampler (eval / serving)."""
        start = time.monotonic()
        cfg, p = self.cfg, self.policy
        inputs = [p._input_transform(jax.tree.map(lambda x: x, o)) for o in observations]
        obs = self._observation(inputs)
        B, N = len(observations), cfg.num_steps
        state, prefix_pad_masks, pkv = self._prefix(obs)
        ts = get_timesteps(N, self.device)
        x = torch.randn(B, self.H, self.D, device=self.device, generator=self.gen)
        hi = N - 2 if cfg.ignore_last else N - 1
        chosen = torch.randint(0, hi + 1, (B,), device=self.device, generator=self.gen)
        if not explore:
            chosen.fill_(-1)
        chain, lp = [x], torch.zeros(B, self.H, self.D, device=self.device)
        for i in range(N):
            idx = torch.full((B,), i, device=self.device, dtype=torch.long)
            v = self.model.denoise_step(state, prefix_pad_masks, pkv, x, ts[i].expand(B)).float()
            sde = chosen == i
            mean, std = step_mean_std(x.float(), v, idx, sde=sde, noise_level=cfg.noise_level, num_steps=N)
            x_new = mean + std * torch.randn(x.shape, device=self.device, generator=self.gen)
            if bool(sde.any()):
                lp = torch.where(sde[:, None, None], gaussian_logprob(x_new, mean, std), lp)
            x = x_new
            chain.append(x)
        chain_np = torch.stack(chain, dim=1).cpu().numpy()
        lp_np = lp[:, :cfg.exec_chunk, :cfg.action_env_dim].cpu().numpy()
        states = obs.state.detach().float().cpu().numpy()
        acts = x.cpu().numpy()
        outs = [p._output_transform({"state": states[i], "actions": acts[i]}) for i in range(B)]
        actions = np.stack([o["actions"] for o in outs]).astype(np.float32)
        samples = [] if not explore else [
            Sample(inputs[i], chain_np[i], int(chosen[i]), lp_np[i]) for i in range(B)]
        return actions, samples, (time.monotonic() - start) * 1000

    # ---- update ----------------------------------------------------------------------------------------
    def update(self, samples: list[Sample], advantages: np.ndarray) -> dict:
        cfg, N = self.cfg, self.cfg.num_steps
        ts = get_timesteps(N, self.device)
        stats: dict[str, list[float]] = {k: [] for k in (
            "loss", "ratio_mean", "ratio_max", "ratio_min", "clip_frac", "approx_kl", "grad_norm", "logprob_new")}
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(self.device)
        steps = 0
        for _ in range(cfg.update_epochs):
            order = self.np_rng.permutation(len(samples))
            for s in range(0, len(order), cfg.micro_batch):
                mb = [samples[j] for j in order[s:s + cfg.micro_batch]]
                adv = torch.as_tensor(advantages[order[s:s + cfg.micro_batch]], device=self.device, dtype=torch.float32)
                obs = self._observation([x.inputs for x in mb])
                chains = torch.as_tensor(np.stack([x.chain for x in mb]), device=self.device)
                idx = torch.as_tensor([x.idx for x in mb], device=self.device, dtype=torch.long)
                old_lp = torch.as_tensor(np.stack([x.old_lp for x in mb]), device=self.device)
                ar = torch.arange(len(mb), device=self.device)
                with torch.no_grad():
                    state, prefix_pad_masks, pkv = self._prefix(obs)
                x_pre, x_next = chains[ar, idx], chains[ar, idx + 1]
                v = self.model.denoise_step(state, prefix_pad_masks, pkv, x_pre, ts[idx]).float()
                mean, std = step_mean_std(x_pre, v, idx, sde=torch.ones_like(idx, dtype=torch.bool),
                                          noise_level=cfg.noise_level, num_steps=N)
                lp = gaussian_logprob(x_next, mean, std)[:, :cfg.exec_chunk, :cfg.action_env_dim]
                if cfg.logprob_type == "chunk":
                    log_ratio = (lp - old_lp).sum(dim=(1, 2))
                    a = adv
                else:
                    log_ratio = lp - old_lp
                    a = adv[:, None, None]
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
                loss = -torch.minimum(ratio * a, clipped * a).mean()
                loss.backward()
                for prm, mst in zip(self.params, self.masters):
                    if mst is not prm:
                        mst.grad = None if prm.grad is None else prm.grad.float()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.masters, cfg.clip_grad)
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for prm, mst in zip(self.params, self.masters):
                        if mst is not prm:
                            prm.copy_(mst.to(prm.dtype))
                        prm.grad = None
                steps += 1
                with torch.no_grad():
                    stats["loss"].append(float(loss))
                    stats["ratio_mean"].append(float(ratio.mean()))
                    stats["ratio_max"].append(float(ratio.max()))
                    stats["ratio_min"].append(float(ratio.min()))
                    stats["clip_frac"].append(float(((ratio - 1).abs() > cfg.clip_ratio).float().mean()))
                    stats["approx_kl"].append(float(((ratio - 1) - log_ratio).mean()))
                    stats["grad_norm"].append(float(grad_norm))
                    stats["logprob_new"].append(float(lp.mean()))
        out = {f"train/{k}": float(np.mean(v)) for k, v in stats.items() if v}
        out["train/ratio_max"] = float(np.max(stats["ratio_max"])) if stats["ratio_max"] else float("nan")
        out["train/ratio_min"] = float(np.min(stats["ratio_min"])) if stats["ratio_min"] else float("nan")
        out["train/optimizer_steps"] = steps
        out["train/samples"] = len(samples)
        out["time/update_s"] = time.monotonic() - t0
        out["mem/update_peak_alloc_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        return out

    def save_trainable(self, path) -> None:
        from safetensors.torch import save_file
        names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        tensors = {n: p.detach().cpu().contiguous() for n, p in self.model.named_parameters() if n in set(names)}
        save_file(tensors, str(path))
