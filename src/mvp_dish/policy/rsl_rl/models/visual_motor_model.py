"""Visual-only QC-FQL actor and asymmetric chunk-Q ensemble.

Behavior flow and one-step actor follow the distill-DDPG variant in
https://github.com/ColinQiyangLi/qc/blob/main/agents/acfql.py .
MLPs use the vendored RSL-RL component.
"""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
from rsl_rl.modules import MLP


class FrozenSiglipEncoder(nn.Module):
    def __init__(self, checkpoint: str, vision_model: nn.Module | None = None):
        super().__init__()
        if vision_model is None:
            from transformers import SiglipVisionModel
            vision_model = SiglipVisionModel.from_pretrained(
                checkpoint, local_files_only=True, use_safetensors=True)
        self.vision_model = vision_model.requires_grad_(False).eval()
        self.embedding_dim = vision_model.config.hidden_size

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision_model.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError('images must be [batch, cameras, 3, height, width]')
        batch, cameras = images.shape[:2]
        pixels = images.flatten(0, 1).to(dtype=next(self.vision_model.parameters()).dtype)
        pooled = [self.vision_model(pixel_values=part).last_hidden_state.mean(1)
                  for part in pixels.split(8)]
        return torch.cat(pooled).reshape(batch, cameras * self.embedding_dim).float()


class VisualMotorActor(nn.Module):
    """Execution needs only the frozen vision tower and visual actors."""
    def __init__(self, siglip_checkpoint: str, num_cameras: int, proprio_dim: int,
                 action_dim: int, chunk_size: int, actor_hidden_dims: list[int],
                 flow_steps: int = 10, activation: str = 'elu', vision_model=None):
        super().__init__()
        if min(num_cameras, proprio_dim, action_dim, chunk_size, flow_steps) < 1:
            raise ValueError('model dimensions and flow_steps must be positive')
        self.encoder = FrozenSiglipEncoder(siglip_checkpoint, vision_model)
        self.num_cameras, self.proprio_dim = num_cameras, proprio_dim
        self.action_dim, self.chunk_size, self.flow_steps = action_dim, chunk_size, flow_steps
        self.state_dim = num_cameras * self.encoder.embedding_dim + proprio_dim
        self.chunk_dim = action_dim * chunk_size
        self.flow_actor = MLP(self.state_dim + self.chunk_dim + 1, self.chunk_dim,
                              actor_hidden_dims, activation)
        self.actor = MLP(self.state_dim + self.chunk_dim, self.chunk_dim,
                        actor_hidden_dims, activation)

    def encode_state(self, images, proprio):
        if images.ndim != 5 or images.shape[1] != self.num_cameras:
            raise ValueError('wrong number of cameras or image dimensions')
        if proprio.shape != (images.shape[0], self.proprio_dim):
            raise ValueError('wrong proprioception dimensions')
        return torch.cat((self.encoder(images), proprio.float()), -1)

    def flow_velocity(self, state, noisy_chunk, time):
        time = torch.as_tensor(time, device=state.device, dtype=state.dtype)
        time = time.reshape(-1).expand(state.shape[0]).unsqueeze(-1)
        result = self.flow_actor(torch.cat((state, noisy_chunk.flatten(1), time), -1))
        return result.reshape(-1, self.chunk_size, self.action_dim)

    def policy_chunk(self, state, noise=None):
        if noise is None:
            noise = torch.randn(state.shape[0], self.chunk_size, self.action_dim,
                                device=state.device, dtype=state.dtype)
        return self.actor(torch.cat((state, noise.flatten(1)), -1)).reshape(
            -1, self.chunk_size, self.action_dim).clamp(-1, 1)

    @torch.no_grad()
    def flow_chunk(self, state, noise=None):
        if noise is None:
            noise = torch.randn(state.shape[0], self.chunk_size, self.action_dim,
                                device=state.device, dtype=state.dtype)
        chunk = noise.clone()
        for index in range(self.flow_steps):
            chunk += self.flow_velocity(state, chunk, index / self.flow_steps) / self.flow_steps
        return chunk.clamp(-1, 1)

    @torch.no_grad()
    def select_chunk(self, images, proprio):
        return self.policy_chunk(self.encode_state(images, proprio))

    def actor_state_dict(self):
        # Reference the frozen tower by path rather than duplicating it in every snapshot.
        return {key: value for key, value in self.state_dict().items()
                if key.startswith(('actor.', 'flow_actor.'))}


class VisualMotorModel(VisualMotorActor):
    def __init__(self, critic_hidden_dims: list[int], privileged_dim: int, num_qs: int = 5,
                 **actor_config):
        super().__init__(**actor_config)
        if num_qs < 1 or privileged_dim < 1:
            raise ValueError('num_qs and privileged_dim must be positive')
        self.privileged_dim = privileged_dim
        self.critics = nn.ModuleList(
            MLP(self.state_dim + privileged_dim + self.chunk_dim, 1,
                critic_hidden_dims, actor_config.get('activation', 'elu')) for _ in range(num_qs))

    def q_values(self, state, chunk, privileged, critics=None):
        if privileged.shape != (state.shape[0], self.privileged_dim):
            raise ValueError('wrong privileged state dimensions')
        inputs = torch.cat((state, privileged, chunk.flatten(1)), -1)
        return torch.stack([critic(inputs).squeeze(-1)
                            for critic in (self.critics if critics is None else critics)])

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides):
        import yaml
        config = yaml.safe_load(Path(path).read_text())
        config.update(overrides)
        return cls(**config)
