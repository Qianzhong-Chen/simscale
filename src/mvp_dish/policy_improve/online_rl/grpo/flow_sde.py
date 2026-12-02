"""Flow-SDE step math for Flow-GRPO on openpi's PyTorch pi0.5.

Adapted from RLinf (Apache-2.0), rlinf/models/embodiment/openpi/sampling/rl_sampler.py at 461104f:
`get_timesteps`, the `flow_ode` / `flow_sde` branches of `sample_mean_var`, and `gaussian_logprob`.

Convention (same as openpi): t runs 1 -> 0, x_1 is noise, x_0 is the action, v = noise - action,
and the ODE step is x_{t-d} = x_t - d * v.
"""
from __future__ import annotations

import math

import torch


def get_timesteps(num_steps: int, device) -> torch.Tensor:
    """[1, (N-1)/N, ..., 1/N, 0], length N + 1."""
    steps = torch.linspace(1.0, 1.0 / num_steps, num_steps, device=device)
    return torch.cat([steps, torch.zeros(1, device=device)])


def step_mean_std(x_t: torch.Tensor, v_t: torch.Tensor, idx: torch.Tensor, *, sde: torch.Tensor,
                  noise_level: float, num_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std of x_{t_{idx+1}} given x_{t_idx}. `sde` [B] bool picks flow_sde per sample, else flow_ode."""
    ts = get_timesteps(num_steps, x_t.device).to(torch.float32)
    t = ts[idx][:, None, None]
    d = (ts[idx] - ts[idx + 1])[:, None, None]
    x0_pred = x_t - v_t * t
    x1_pred = x_t + v_t * (1 - t)
    denom = torch.where(ts == 1, ts[1], ts)
    sigmas = noise_level * torch.sqrt(ts / (1 - denom))[:-1]
    sigma = sigmas[idx][:, None, None] * sde.to(torch.float32)[:, None, None]
    x0_w = 1 - (t - d)
    x1_w = (t - d) - sigma * sigma * d / (2 * t)
    mean = x0_pred * x0_w + x1_pred * x1_w
    std = torch.sqrt(d) * sigma
    return mean, std.expand_as(mean)


def gaussian_logprob(sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-element Gaussian log-probability; zero where sigma == 0."""
    mask = sigma == 0
    s = torch.where(mask, torch.ones_like(sigma), sigma)
    lp = -torch.log(s) - 0.5 * math.log(2 * math.pi) - 0.5 * ((sample - mu) / s) ** 2
    return torch.where(mask, torch.zeros_like(lp), lp)
