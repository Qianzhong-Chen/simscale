"""Figure 3 of AlphaNIST: cloud ELU encoder and independent SimBa models.

All parameters start randomly initialized. RSL-RL supplies the Gaussian policy
interface and PPO implementation. Point coordinates, not cached embeddings, are
stored in rollouts so gradients reach both independent cloud encoders.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.modules.distribution import GaussianDistribution


class BoundedGaussianDistribution(GaussianDistribution):
    """Optional safeguards for a Gaussian whose samples are bounded by the env.

    Parameter names match the original distribution for checkpoint compatibility.
    Bounds are task choices, not hyperparameters reported by AlphaNIST.
    """
    def __init__(self, output_dim, init_std, min_std=None, max_std=None, mean_limit=None):
        super().__init__(output_dim, init_std=init_std, std_type='log')
        if (min_std is None) != (max_std is None):
            raise ValueError('set both min_std and max_std, or neither')
        if min_std is not None and not (0 < min_std <= init_std <= max_std < math.inf):
            raise ValueError('require 0 < min_std <= init_std <= max_std < infinity')
        if mean_limit is not None and not (0 < mean_limit < math.inf):
            raise ValueError('mean_limit must be finite and positive')
        self.min_std, self.max_std, self.mean_limit = min_std, max_std, mean_limit

    @torch.no_grad()
    def project_parameters(self, *args):
        if self.min_std is not None:
            self.log_std_param.clamp_(math.log(self.min_std), math.log(self.max_std))

    def update(self, mlp_output):
        mean = self.deterministic_output(mlp_output)
        log_std = self.log_std_param
        if self.min_std is not None:
            log_std = log_std.clamp(math.log(self.min_std), math.log(self.max_std))
        self._distribution = torch.distributions.Normal(mean, log_std.exp().expand_as(mean))

    def deterministic_output(self, mlp_output):
        return mlp_output if self.mean_limit is None else self.mean_limit * torch.tanh(mlp_output/self.mean_limit)


class SimBaBlock(nn.Module):
    def __init__(self, width=256, expansion=4):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * expansion),
                                 nn.SiLU(), nn.Linear(width * expansion, width))

    def forward(self, x):
        return x + self.net(x)


class AlphaNISTModel(MLPModel):
    """RSL-compatible model; actor and critic consume identical TensorDicts."""
    def __init__(self, num_points, proprio_dim, output_dim, *, stochastic=False,
                 cloud_hidden=256, cloud_embedding=128, proprio_embedding=150,
                 width=256, blocks=2, expansion=4, init_std=0.5,
                 weight_init='xavier_uniform', output_gain=None,
                 min_std=None, max_std=None, mean_limit=None):
        nn.Module.__init__(self)
        if min(num_points, proprio_dim, output_dim, cloud_hidden, cloud_embedding,
               proprio_embedding, width, blocks, expansion) < 1:
            raise ValueError('model dimensions must be positive')
        if weight_init not in ('xavier_uniform','kaiming_uniform'):
            raise ValueError('weight_init must be xavier_uniform or kaiming_uniform')
        output_gain = (0.01 if stochastic else 1.0) if output_gain is None else output_gain
        if any(not math.isfinite(v) or v <= 0 for v in (init_std,output_gain)):
            raise ValueError('initial action std and output gains must be finite and positive')
        self.num_points, self.proprio_dim = num_points, proprio_dim
        self.cloud_encoder = nn.Sequential(nn.Flatten(1), nn.Linear(3*num_points, cloud_hidden),
            nn.ELU(), nn.Linear(cloud_hidden, cloud_embedding), nn.ELU())
        self.proprio_projection = nn.Linear(proprio_dim, proprio_embedding)
        self.proprio_normalizer = EmpiricalNormalization(proprio_embedding)
        self.distribution = (BoundedGaussianDistribution(output_dim, init_std, min_std, max_std, mean_limit)
                             if stochastic else None)
        self.mlp = nn.Sequential(nn.Linear(cloud_embedding+proprio_embedding, width),
            *(SimBaBlock(width, expansion) for _ in range(blocks)), nn.LayerNorm(width),
            nn.Linear(width, output_dim))
        self._initialize_weights(weight_init,output_gain)

    def _initialize_weights(self, method, output_gain):
        """Initialize feature layers explicitly and use a scaled PPO output head.

        Xavier with unit gain is the default for the mixed ELU/SiLU network.
        Optional Kaiming uses fan-in/ReLU gain as an approximation for those
        activations. Output heads use orthogonal weights and independent gains;
        Gaussian exploration parameters and normalization statistics are intact.
        """
        output = self.mlp[-1]
        for module in self.modules():
            if not isinstance(module,nn.Linear):
                continue
            if module is output:
                nn.init.orthogonal_(module.weight,gain=output_gain)
            elif method == 'xavier_uniform':
                nn.init.xavier_uniform_(module.weight,gain=1.0)
            else:
                nn.init.kaiming_uniform_(module.weight,mode='fan_in',nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def get_latent(self, obs, masks=None, hidden_state=None):
        return torch.cat((self.cloud_encoder(obs['point_cloud']),
            self.proprio_normalizer(self.proprio_projection(obs['proprio']))), -1)

    @torch.no_grad()
    def update_normalization(self, obs):
        self.proprio_normalizer.update(self.proprio_projection(obs['proprio']))


def split_model_config(config):
    """Resolve independent network settings, including older shared checkpoints."""
    if 'actor' in config or 'critic' in config:
        if set(config) != {'actor','critic'} or not all(isinstance(config[k],dict) for k in ('actor','critic')):
            raise ValueError('model must contain actor and critic configuration sections')
        return {role:dict(config[role]) for role in ('actor','critic')}
    # Historical checkpoints used one shared model block and role-specific gains.
    shared = dict(config)
    actor_gain = shared.pop('actor_output_gain',0.01)
    critic_gain = shared.pop('critic_output_gain',1.0)
    actor,critic = dict(shared),dict(shared)
    actor.setdefault('output_gain',actor_gain)
    critic.setdefault('output_gain',critic_gain)
    for key in ('init_std','min_std','max_std','mean_limit'):
        critic.pop(key,None)
    return dict(actor=actor,critic=critic)


def make_actor(obs, config, action_dim=7):
    actor_config = split_model_config(config)['actor']
    return AlphaNISTModel(obs['point_cloud'].shape[1],obs['proprio'].shape[1],action_dim,
                          stochastic=True,**actor_config)


def make_models(obs, config, action_dim=7):
    settings = split_model_config(config)
    dims = dict(num_points=obs['point_cloud'].shape[1], proprio_dim=obs['proprio'].shape[1])
    actor = AlphaNISTModel(**dims, **settings['actor'], output_dim=action_dim, stochastic=True)
    critic = AlphaNISTModel(**dims, **settings['critic'], output_dim=1)
    return actor, critic
