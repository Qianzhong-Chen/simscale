"""Chunk adapter around the vendored RSL-RL PPO implementation.

PPO.update (clipped objective, value loss, entropy, KL learning-rate adaptation,
gradient clipping and optimizer step) is inherited unchanged. This adapter
supplies duration-aware GAE, masked Gaussian likelihoods, all five V heads,
and an optimizer-step hook for exact budgets/checkpoint/logging callbacks.
"""
from __future__ import annotations
import math
import torch
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.storage.chunk_rollout import ChunkRolloutStorage
from rsl_rl.utils.dish_rewards import masked_mse


class DishPPO(PPO):
    def __init__(self, model, config, num_envs, rollout_steps, device):
        self.model, self.config = model, config
        example = TensorDict({'policy': torch.zeros(num_envs, model.state_dim, device=device),
            'privileged': torch.zeros(num_envs, model.privileged_dim, device=device),
            'action_mask': torch.zeros(num_envs, model.chunk_dim, device=device)}, [num_envs])
        storage = ChunkRolloutStorage(num_envs, rollout_steps, example, model.chunk_dim,
                                      model.num_critics, device)
        super().__init__(model.actor, model.critic, storage, device=str(device), **config['ppo'])
        self.updates, self.rollouts = 0, 0
        self.on_step = None
        self.kl_stops = 0
        storage.before_batch = self._check_batch_kl
        self.bc_optimizer = torch.optim.Adam(model.actor.mlp.parameters(), lr=config['bc_lr'])
        self.optimizer.register_step_post_hook(self._after_step)

    @torch.no_grad()
    def _check_batch_kl(self, batch):
        # Stop BEFORE computing exp(new_logp-old_logp) on an overly changed
        # 700-dimensional policy. The next iteration collects fresh data.
        self.actor(batch.observations, stochastic_output=True)
        divergence = self.actor.get_kl_divergence(batch.old_distribution_params,
                                                 self.actor.output_distribution_params)
        if not torch.isfinite(divergence).all():
            raise FloatingPointError('nonfinite old/current policy KL')
        if divergence.max() > self.config.get('max_rollout_kl', .1):
            self.kl_stops += 1
            return False
        return True

    @torch.no_grad()
    def act(self, obs):
        if self.storage.policy_version is None:
            self.storage.policy_version = self.updates
        if self.storage.policy_version != self.updates:
            raise RuntimeError('PPO rollout mixed policy versions')
        return super().act(obs)

    @torch.no_grad()
    def record_chunk(self, rewards, dones, valid):
        mask = valid.repeat_interleave(self.model.action_dim, -1).float()
        self.transition.observations['action_mask'] = mask
        self.actor.action_mask = mask
        # Recompute under exactly the distribution that sampled the raw latent.
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions).detach()
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_chunk(self.transition, valid)
        self.transition.clear()

    @torch.no_grad()
    def compute_returns(self, obs):
        st = self.storage
        next_value = self.critic(obs).min(-1, keepdim=True).values
        advantage = torch.zeros_like(next_value)
        for step in reversed(range(st.step)):
            baseline = st.values[step].min(-1, keepdim=True).values
            discount = self.gamma ** st.durations[step]
            continuation = (~st.dones[step].bool()).float()
            delta = st.rewards[step] + discount*continuation*next_value-baseline
            advantage = delta + discount*self.lam*continuation*advantage
            advantage = advantage*st.active[step, :, None]
            st.advantages[step] = advantage
            st.returns[step] = (advantage+baseline).expand_as(st.values[step])
            next_value = baseline
        valid = st.active[:st.step]
        advantages = st.advantages[:st.step][valid]
        if not self.normalize_advantage_per_mini_batch:
            st.advantages[:st.step][valid] = (advantages-advantages.mean()) / (
                advantages.std(unbiased=False)+1e-8)

    def bc_update(self, batch):
        self.bc_optimizer.zero_grad(set_to_none=True)
        loss = masked_mse(self.model.policy_chunk(batch['state']), batch['actions'], batch['valid'])
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite BC loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.actor.mlp.parameters(), self.max_grad_norm)
        self.bc_optimizer.step()
        return {'loss/bc': float(loss.detach()), 'grad/bc': float(grad)}

    @torch.no_grad()
    def _after_step(self, optimizer, args, kwargs):
        self.updates += 1
        batch = self.storage.current_batch
        if batch is None:
            raise RuntimeError('PPO optimizer step outside its rollout batch')
        # Distribution and values here are the pre-step tensors used by PPO.update.
        log_probability = self.actor.get_output_log_prob(batch.actions)
        log_ratio = log_probability-batch.old_actions_log_prob.squeeze(-1)
        ratio, advantage = log_ratio.exp(), batch.advantages.squeeze(-1)
        policy_loss = torch.maximum(-advantage*ratio,
            -advantage*ratio.clamp(1-self.clip_param, 1+self.clip_param)).mean()
        values = self.critic.last_values
        losses = (values-batch.returns).square()
        if self.use_clipped_value_loss:
            clipped = batch.values+(values-batch.values).clamp(-self.clip_param, self.clip_param)
            losses = torch.maximum(losses, (clipped-batch.returns).square())
        metrics = {'loss/policy': float(policy_loss), 'loss/value': float(losses.mean()),
            'policy/entropy': float(self.actor.output_entropy.mean()),
            'policy/approx_kl': float(((ratio-1)-log_ratio).mean()),
            'policy/clip_fraction': float(((ratio-1).abs()>self.clip_param).float().mean()),
            'policy/std': float(self.actor.output_std.mean()), 'learning_rate': self.learning_rate,
            'policy/kl_early_stops': self.kl_stops}
        metrics.update({f'loss/value_{i}': float(losses[:, i].mean()) for i in range(self.model.num_critics)})
        for name, params in (('actor', self.actor.parameters()), ('critic', self.critic.parameters())):
            grads = [parameter.grad.norm().square() for parameter in params if parameter.grad is not None]
            metrics[f'grad/{name}'] = float(torch.stack(grads).sum().sqrt()) if grads else 0.
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError('nonfinite PPO update statistics')
        self.actor.distribution.log_std_param.clamp_(math.log(self.config['std_min']),
                                                    math.log(self.config['std_max']))
        if self.on_step is not None:
            self.on_step(metrics)

    def update(self, max_updates=None):
        self.storage.max_updates = max_updates
        before = self.updates
        # This is the actual vendored PPO update, not a separate surrogate trainer.
        metrics = super().update()
        count = self.updates-before
        self.rollouts += 1
        factor = self.num_learning_epochs*self.num_mini_batches/max(count, 1)
        return {name: value*factor for name, value in metrics.items()}

    def state_dict(self):
        return {'name': 'ppo', 'optimizer': self.optimizer.state_dict(),
                'bc_optimizer': self.bc_optimizer.state_dict(), 'updates': self.updates,
                'rollouts': self.rollouts, 'learning_rate': self.learning_rate,
                'kl_stops': self.kl_stops}

    def load_state_dict(self, state):
        if state.get('name') != 'ppo':
            raise ValueError('PPO requires a PPO checkpoint; QC-FQL optimizer state is incompatible')
        self.optimizer.load_state_dict(state['optimizer'])
        self.bc_optimizer.load_state_dict(state['bc_optimizer'])
        self.updates, self.rollouts = state['updates'], state['rollouts']
        self.learning_rate = state['learning_rate']
        self.kl_stops = state.get('kl_stops', 0)
        # A BC-complete checkpoint has no PPO optimization state yet. Honor
        # the requested initial PPO learning rate when starting that phase.
        if self.updates == 0:
            self.learning_rate = self.config['ppo']['learning_rate']
            for group in self.optimizer.param_groups:
                group['lr'] = self.learning_rate
