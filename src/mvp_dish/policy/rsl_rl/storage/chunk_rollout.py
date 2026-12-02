"""RSL rollout storage with ensemble values, active slots and chunk durations."""
from __future__ import annotations
import torch
from rsl_rl.storage.rollout_storage import RolloutStorage


class ChunkRolloutStorage(RolloutStorage):
    def __init__(self, num_envs, num_transitions, obs, chunk_dim, num_critics, device):
        super().__init__('rl', num_envs, num_transitions, obs, [chunk_dim], device)
        self.values = torch.zeros(num_transitions, num_envs, num_critics, device=device)
        self.returns = torch.zeros_like(self.values)
        self.active = torch.zeros(num_transitions, num_envs, dtype=torch.bool, device=device)
        self.durations = torch.zeros(num_transitions, num_envs, 1, device=device)
        self.current_batch = None
        self.max_updates = None
        self.policy_version = None
        self.before_batch = None

    def add_chunk(self, transition, valid):
        if (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError('executed controls must be a contiguous prefix')
        self.active[self.step] = valid.any(-1)
        self.durations[self.step, :, 0] = valid.sum(-1)
        super().add_transition(transition)

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        valid = self.active[:self.step].flatten().nonzero().flatten()
        if not len(valid):
            raise ValueError('no active transitions in rollout')
        obs = self.observations[:self.step].flatten(0, 1)
        def flat(tensor):
            return tensor[:self.step].flatten(0, 1)
        count = 0
        try:
            for _ in range(num_epochs):
                shuffled = valid[torch.randperm(len(valid), device=valid.device)]
                for index in shuffled.tensor_split(min(num_mini_batches, len(valid))):
                    if self.max_updates is not None and count >= self.max_updates:
                        return
                    self.current_batch = RolloutStorage.Batch(
                        observations=obs[index], actions=flat(self.actions)[index],
                        values=flat(self.values)[index], returns=flat(self.returns)[index],
                        advantages=flat(self.advantages)[index],
                        old_actions_log_prob=flat(self.actions_log_prob)[index],
                        old_distribution_params=tuple(flat(p)[index] for p in self.distribution_params))
                    if self.before_batch is not None and not self.before_batch(self.current_batch):
                        return
                    count += 1
                    yield self.current_batch
        finally:
            self.current_batch = None

    def clear(self):
        super().clear()
        self.active.zero_()
        self.durations.zero_()
        self.policy_version = None
