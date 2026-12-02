"""Online QC-FQL with an asymmetric minimum-Q ensemble.

Adapted from the QC authors' distill-DDPG formulation in agents/acfql.py:
behavior flow matching + one-step distillation + chunk-level TD learning.
The VLA is used by the collector, never optimized here.
"""
from __future__ import annotations
import copy
from itertools import chain
import torch
from torch import nn


def masked_mse(prediction, target, valid):
    mask = valid[..., None].to(prediction.dtype)
    return ((prediction - target).square() * mask).sum() / (
        mask.sum().clamp_min(1) * prediction.shape[-1])


def tracking_weight(train_step, config):
    fraction = min(max(train_step / config["anneal_updates"], 0.0), 1.0)
    return config["initial_weight"] + fraction * (
        config["final_weight"] - config["initial_weight"])


def chunk_return(tracking, success, valid, weight, gamma, chunk_size):
    """Discount valid controls. Normalize tracking over the fixed chunk horizon.

    Success is 1 only at the first pass. Store components separately in replay
    so old samples can be relabeled with the current annealing coefficient.
    """
    discounts = gamma ** torch.arange(chunk_size, device=tracking.device)
    rewards = weight * tracking / chunk_size + success
    return (rewards * valid * discounts).sum(-1)


class QChunking:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.target_critics = copy.deepcopy(model.critics).requires_grad_(False)
        self.actor_parameters = list(chain(model.actor.parameters(), model.flow_actor.parameters()))
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters, lr=config["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(model.critics.parameters(), lr=config["critic_lr"])
        self.updates = 0

    def actor_losses(self, batch, use_q):
        model = self.model
        actions, state, valid = batch["actions"], batch["state"], batch["valid"]
        noise = torch.randn_like(actions)
        time = torch.rand(len(state), device=state.device)
        interpolated = (1 - time[:, None, None]) * noise + time[:, None, None] * actions
        flow_loss = masked_mse(model.flow_velocity(state, interpolated, time), actions - noise, valid)
        noise = torch.randn_like(actions)
        with torch.no_grad():
            target = model.flow_chunk(state, noise)
        predicted = model.policy_chunk(state, noise)
        distillation = masked_mse(predicted, target, valid)
        # Direct supervised loss helps the one-step actor during short debug warmups.
        bc_loss = masked_mse(predicted, actions, valid) if not use_q else predicted.new_zeros(())
        q_loss = predicted.new_zeros(())
        if use_q:
            model.critics.requires_grad_(False)
            try:
                q_loss = -model.q_values(state, predicted, batch["privileged"]).min(0).values.mean()
            finally:
                model.critics.requires_grad_(True)
        loss = flow_loss + self.config["distill_weight"] * distillation + bc_loss + q_loss
        return loss, {"loss/flow": flow_loss, "loss/distill": distillation,
                      "loss/bc_direct": bc_loss, "loss/actor_q": q_loss, "loss/actor": loss}

    def _actor_step(self, batch, use_q):
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.actor_losses(batch, use_q)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite actor loss")
        loss.backward()
        metrics["grad/actor"] = nn.utils.clip_grad_norm_(
            self.actor_parameters, self.config["max_grad_norm"])
        self.actor_optimizer.step()
        return metrics

    def bc_update(self, batch):
        return {key: float(value.detach()) for key, value in self._actor_step(batch, False).items()}

    def update(self, batch, weight):
        model, cfg = self.model, self.config
        with torch.no_grad():
            next_action = model.policy_chunk(batch["next_state"])
            next_q = model.q_values(batch["next_state"], next_action, batch["next_privileged"],
                                    self.target_critics).min(0).values
            reward = chunk_return(batch["tracking"], batch["success"], batch["valid"],
                                  weight, cfg["gamma"], model.chunk_size)
            duration = batch["valid"].sum(-1)
            target = reward + cfg["gamma"] ** duration * (~batch["done"]).float() * next_q
        self.critic_optimizer.zero_grad(set_to_none=True)
        qs = model.q_values(batch["state"], batch["actions"], batch["privileged"])
        per_critic = (qs - target.unsqueeze(0)).square().mean(-1)
        critic_loss = per_critic.mean()
        if not torch.isfinite(critic_loss):
            raise FloatingPointError("nonfinite critic loss")
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(model.critics.parameters(), cfg["max_grad_norm"])
        self.critic_optimizer.step()
        metrics = self._actor_step(batch, True)
        with torch.no_grad():
            for source, target_param in zip(model.critics.parameters(), self.target_critics.parameters()):
                target_param.lerp_(source, cfg["tau"])
        self.updates += 1
        metrics.update({"loss/critic": critic_loss, "q/min": qs.min(), "q/mean": qs.mean(),
                        "q/target": target.mean(), "grad/critic": critic_grad})
        metrics.update({f"loss/critic_{i}": loss for i, loss in enumerate(per_critic)})
        return {key: float(value.detach()) for key, value in metrics.items()}

    def state_dict(self):
        return {"actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "target_critics": self.target_critics.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.target_critics.load_state_dict(state["target_critics"])
        self.updates = state["updates"]
