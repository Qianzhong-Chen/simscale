from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from rsl_rl.models import VisualMotorModel
from rsl_rl.models.visual_motor_model import VisualMotorActor


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.projection = nn.Conv2d(3, 8, 1)

    def forward(self, pixel_values):
        # Pool first to keep pipeline tests small even with real 224x224 preprocessing.
        features = self.projection(pixel_values.mean((-1, -2), keepdim=True)).flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=features)


def make_model(privileged_dim=7):
    config = Path(__file__).resolve().parents[1] / 'config/qcfql_visual_motor.yaml'
    return VisualMotorModel.from_yaml(config, vision_model=TinyVision(), privileged_dim=privileged_dim,
        actor_hidden_dims=[16, 16, 16], critic_hidden_dims=[16, 16, 16], flow_steps=2)


def test_visual_motor_shapes_gradients_and_frozen_encoder():
    model = make_model()
    model.train()
    images, proprio = torch.randn(2, 3, 3, 8, 8), torch.randn(2, 14)
    state = model.encode_state(images, proprio)
    assert state.shape == (2, 38)
    assert not model.encoder.vision_model.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    chunk = torch.randn(2, 50, 14)
    velocity = model.flow_velocity(state, chunk, torch.rand(2))
    values = model.q_values(state, chunk, torch.zeros(2, 7))
    assert velocity.shape == chunk.shape
    assert values.shape == (5, 2)
    (velocity.square().mean() + values.square().mean()).backward()
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    selected = model.select_chunk(images, proprio)
    assert selected.shape == (2, 50, 14)
    assert selected.abs().max() <= 1
    # Actor can be loaded without constructing critics or asking for privileged state.
    actor = VisualMotorActor('unused', 3, 14, 14, 50, [16]*3, flow_steps=2, vision_model=TinyVision())
    actor.load_state_dict(model.actor_state_dict(), strict=False)
    assert not hasattr(actor, 'critics')
