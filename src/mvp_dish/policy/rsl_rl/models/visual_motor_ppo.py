"""Frozen visual encoder, Gaussian chunk actor, and privileged V ensemble for PPO."""
from __future__ import annotations
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.models.visual_motor_model import FrozenSiglipEncoder
from rsl_rl.modules import MLP


class MaskedGaussianModel(MLPModel):
    """RSL actor with likelihoods restricted to the executed chunk prefix.

    PPO stores the unsquashed Gaussian sample. The collector executes tanh(z).
    The transform's Jacobian cancels in the old/new likelihood ratio.
    """
    def forward(self, obs, **kwargs):
        self.action_mask = obs.get('action_mask', None)
        return super().forward(obs, **kwargs)

    def _masked_sum(self, values):
        return (values if self.action_mask is None else values*self.action_mask).sum(-1)

    def get_output_log_prob(self, outputs):
        return self._masked_sum(Normal(self.output_mean, self.output_std).log_prob(outputs))

    @property
    def output_entropy(self):
        return self._masked_sum(Normal(self.output_mean, self.output_std).entropy())

    def get_kl_divergence(self, old_params, new_params):
        return self._masked_sum(kl_divergence(Normal(*old_params), Normal(*new_params)))


class PrivilegedValueEnsemble(nn.Module):
    is_recurrent = False

    def __init__(self, input_dim, hidden_dims, num_critics, activation):
        super().__init__()
        self.heads = nn.ModuleList(MLP(input_dim, 1, hidden_dims, activation) for _ in range(num_critics))
        self.last_values = None

    def forward(self, obs, **kwargs):
        features = torch.cat((obs['policy'], obs['privileged']), -1)
        values = torch.cat([head(features) for head in self.heads], -1)
        self.last_values = values.detach()
        return values

    def get_hidden_state(self):
        return None

    def update_normalization(self, obs):
        pass

    def reset(self, *args, **kwargs):
        pass


class VisualMotorPPOActor(nn.Module):
    """Actor-only execution model: frozen SigLIP, proprioception, Gaussian MLP."""
    def __init__(self, siglip_checkpoint, num_cameras, proprio_dim, action_dim, chunk_size,
                 actor_hidden_dims, init_std=.1, activation='elu', vision_model=None):
        super().__init__()
        if min(num_cameras, proprio_dim, action_dim, chunk_size) < 1 or init_std <= 0:
            raise ValueError('model dimensions and init_std must be positive')
        self.encoder = FrozenSiglipEncoder(siglip_checkpoint, vision_model)
        self.num_cameras, self.proprio_dim = num_cameras, proprio_dim
        self.action_dim, self.chunk_size = action_dim, chunk_size
        self.state_dim = num_cameras*self.encoder.embedding_dim+proprio_dim
        self.chunk_dim = action_dim*chunk_size
        example = TensorDict({'policy': torch.zeros(1, self.state_dim)}, [1])
        self.actor = MaskedGaussianModel(example, {'actor': ['policy']}, 'actor', self.chunk_dim,
            hidden_dims=actor_hidden_dims, activation=activation,
            distribution_cfg={'class_name': 'rsl_rl.modules:GaussianDistribution',
                              'init_std': init_std, 'std_type': 'log'})

    def encode_state(self, images, proprio):
        if images.ndim != 5 or images.shape[1] != self.num_cameras:
            raise ValueError('wrong camera dimensions')
        if proprio.shape != (images.shape[0], self.proprio_dim):
            raise ValueError('wrong proprioception dimensions')
        return torch.cat((self.encoder(images), proprio.float()), -1)

    def policy_chunk(self, state, stochastic=False):
        latent = self.actor(TensorDict({'policy': state}, [len(state)]), stochastic_output=stochastic)
        return latent.tanh().reshape(-1, self.chunk_size, self.action_dim)

    @torch.no_grad()
    def select_chunk(self, images, proprio):
        return self.policy_chunk(self.encode_state(images, proprio))

    def actor_state_dict(self):
        return {key: value for key, value in self.state_dict().items() if key.startswith('actor.')}


class VisualMotorPPOModel(VisualMotorPPOActor):
    def __init__(self, critic_hidden_dims, privileged_dim, num_critics=5, **actor_config):
        super().__init__(**actor_config)
        self.privileged_dim, self.num_critics = privileged_dim, num_critics
        if num_critics < 1 or privileged_dim < 1:
            raise ValueError('critic dimensions must be positive')
        self.critic = PrivilegedValueEnsemble(self.state_dim+privileged_dim, critic_hidden_dims,
                                             num_critics, actor_config.get('activation', 'elu'))
