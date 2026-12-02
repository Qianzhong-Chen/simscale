"""Configuration, reference client, observation processing and local run logging."""
from __future__ import annotations
import copy
from datetime import datetime
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
import yaml


def merge_dict(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = merge_dict(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def load_trainable(model, state):
    incompatible = model.load_state_dict(state, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.startswith('encoder.')]
    if missing or incompatible.unexpected_keys:
        raise ValueError(f'incompatible checkpoint: missing={missing}; extra={incompatible.unexpected_keys}')


def load_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    parent = config.pop("base", None)
    if parent:
        config = merge_dict(load_config(path.parent / parent), config)
    if isinstance(config.get("model"), str):
        config["model"] = yaml.safe_load((path.parent / config["model"]).read_text())
    return config


def validate_config(config):
    for section, old_key, new_key in (
        ('training', 'total_env_steps', 'total_updates'),
        ('checkpoint', 'every_env_steps', 'every_updates'),
        ('reward', 'anneal_steps', 'anneal_updates'),
    ):
        if old_key in config[section]:
            raise ValueError(f'{section}.{old_key} counts environment controls; use {section}.{new_key} for policy updates')
    is_ppo = config['algorithm'].get('name') == 'ppo'
    required = (config['training']['rollout_steps'], config['algorithm']['ppo']['num_learning_epochs'],
                config['algorithm']['ppo']['num_mini_batches']) if is_ppo else (
                config['training']['updates_per_chunk'], config['training']['learning_starts'])
    for value in (*required, config["warmup"]["trajectories"], config["warmup"]["updates"],
                  config["training"]["total_updates"], config["checkpoint"]["every_updates"],
                  config["reward"]["anneal_updates"], config["training"]["batch_size"],
                  config["training"]["log_every_updates"],
                  config["env"]["num_envs"], config["env"]["episode_seconds"]):
        if value <= 0:
            raise ValueError("trajectory/update/step counts, batch sizes and durations must be positive")
    critic_key = 'num_critics' if is_ppo else 'num_qs'
    if config["model"]["chunk_size"] != 50 or config["model"][critic_key] != 5:
        raise ValueError("this pipeline requires 50-action chunks and five critics")
    if not 0 <= config["warmup"]["validation_fraction"] < 1:
        raise ValueError("invalid validation fraction")
    cache = config['warmup'].get('cache', {})
    if cache.get('encode_batch_size', 8) < 1:
        raise ValueError('cache.encode_batch_size must be positive')
    if cache.get('fps', 30) != 30 or cache.get('render_mode', 'dense') != 'dense':
        raise ValueError('VLA caches must use dense rendering at 30 fps')
    if config['vla'].get('microbatch_size', 0) < 0:
        raise ValueError('vla.microbatch_size must be nonnegative')
    if config["model"]["action_dim"] != 14 or config["model"]["num_cameras"] != 3:
        raise ValueError("dish observations require three cameras and 14 actions")
    gamma = config['algorithm']['ppo']['gamma'] if is_ppo else config['algorithm']['gamma']
    trace = config['algorithm']['ppo']['lam'] if is_ppo else config['algorithm']['tau']
    if not 0 < gamma <= 1 or not 0 < trace <= 1:
        raise ValueError("gamma and tau must be in (0, 1]")
    if not is_ppo and config['training']['learning_starts'] > config['training']['replay_capacity']:
        raise ValueError('learning_starts cannot exceed replay capacity')
    if is_ppo:
        if config['algorithm'].get('max_rollout_kl', .1) <= 0:
            raise ValueError('max_rollout_kl must be positive')
        if config['algorithm']['ppo'].get('normalize_advantage_per_mini_batch', False):
            raise ValueError('masked PPO uses rollout advantage normalization; singleton minibatches are possible')
        if not 0 < config['algorithm']['std_min'] <= config['model']['init_std'] <= config['algorithm']['std_max']:
            raise ValueError('initial policy std must lie between std_min and std_max')


def evaluation_output_dir(run_dir, source):
    """Shared automatic/manual layout; each evaluation has its own directory."""
    if source not in ("automatic", "manual"):
        raise ValueError("evaluation source must be automatic or manual")
    now = datetime.now().astimezone()
    return Path(run_dir) / 'evaluations' / now.strftime('%Y%m%d') / now.strftime('%H%M%S')


class ActionTransform:
    def __init__(self, config, device):
        import torch
        self.center = torch.tensor(config["center"], device=device)
        self.scale = torch.tensor(config["scale"], device=device)
        if self.center.shape != (14,) or self.scale.shape != (14,) or (self.scale <= 0).any():
            raise ValueError("action normalization requires 14 positive scales")

    def normalize(self, actions):
        return ((actions - self.center) / self.scale).clamp(-1, 1)

    def denormalize(self, actions):
        return actions * self.scale + self.center


def encode_observations(model, observations, device):
    """Letterbox to SigLIP resolution; normalize uint8 RGB to [-1,1]."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    cameras = ("top_camera-images-rgb", "left_camera-images-rgb", "right_camera-images-rgb")
    tensors = []
    for key in cameras:
        images = torch.from_numpy(np.stack([obs[key] for obs in observations])).to(device)
        images = images.permute(0, 3, 1, 2).float() / 127.5 - 1
        height, width = images.shape[-2:]
        ratio = max(height / 224, width / 224)
        resized_h, resized_w = int(height / ratio), int(width / ratio)
        images = F.interpolate(images, (resized_h, resized_w), mode="bilinear", align_corners=False)
        top, left = (224-resized_h)//2, (224-resized_w)//2
        images = F.pad(images, (left, 224-resized_w-left, top, 224-resized_h-top), value=-1)
        tensors.append(images)
    proprio = torch.from_numpy(np.stack([obs["state"] for obs in observations])).to(device)
    with torch.no_grad():
        return model.encode_state(torch.stack(tensors, 1), proprio)


class VLAReference:
    def __init__(self, config):
        # Match the evaluator's protocol without importing anything under vla/.
        client_path = Path.home() / "openpi/packages/openpi-client/src"
        if client_path.is_dir() and str(client_path) not in sys.path:
            sys.path.insert(0, str(client_path))
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect
        self.codec = msgpack_numpy
        self.packer = msgpack_numpy.Packer()
        self.ws = connect(f"ws://{config['host']}:{config['port']}", compression=None,
                          max_size=None, open_timeout=10, close_timeout=5)
        self.metadata = msgpack_numpy.unpackb(self.ws.recv(timeout=config["timeout_seconds"]))
        self.timeout = config["timeout_seconds"]
        self.microbatch_size = config.get('microbatch_size', 0) or 0
        if self.microbatch_size < 0:
            self.close()
            raise ValueError('microbatch_size must be nonnegative; zero means full request')
        self.last_policy_timing = None
        if self.metadata.get("batched_vla_protocol") != 1:
            self.close()
            raise RuntimeError("reference server must support batched_vla_protocol=1")

    def actions(self, observations):
        import numpy as np
        if not observations:
            raise ValueError('VLA requires at least one observation')
        maximum = self.microbatch_size or len(observations)
        pieces, batches, sizes, elapsed = [], [], [], 0.
        for offset in range(0, len(observations), maximum):
            part = observations[offset:offset+maximum]
            self.ws.send(self.packer.pack({"batch": part}))
            response = self.ws.recv(timeout=self.timeout)
            if isinstance(response, str):
                raise RuntimeError(f"VLA reference error: {response}")
            payload = self.codec.unpackb(response)
            piece = np.asarray(payload['actions'], np.float32)
            if piece.shape != (len(part), 50, 14) or not np.isfinite(piece).all():
                raise ValueError(f'invalid VLA reference chunk: {piece.shape}')
            pieces.append(piece)
            timing = payload.get('policy_timing', {})
            actual = timing.get('microbatches', [len(part)])
            model_sizes = timing.get('model_batch_sizes', [len(part)])
            if (timing.get('batch_size', len(part)) != len(part) or sum(actual) != len(part)
                    or len(actual) != len(model_sizes) or any(a < 1 or a > b for a, b in zip(actual, model_sizes))):
                raise ValueError(f'invalid VLA batch plan: {timing}')
            batches.extend(actual)
            sizes.extend(model_sizes)
            elapsed += float(timing.get('infer_ms', 0))
        actions = np.concatenate(pieces)
        self.last_policy_timing = dict(batch_size=len(observations), microbatches=batches,
                                       model_batch_sizes=sizes, infer_ms=elapsed)
        if actions.shape != (len(observations), 50, 14) or not np.isfinite(actions).all():
            raise ValueError(f"invalid VLA reference chunk: {actions.shape}")
        return actions

    def close(self):
        self.ws.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class RunLogger:
    def __init__(self, config, run_dir=None):
        self.config = config
        if run_dir is None:
            now = datetime.now().astimezone()
            run_dir = (Path(config["checkpoint"]["root"]) / config["task"] / config["model_name"]
                       / now.strftime('%Y%m%d') / now.strftime('%H%M%S'))
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (self.run_dir / "run.json").write_text(json.dumps(dict(started_at=datetime.now().astimezone().isoformat(),
            git_commit=commit, command=sys.argv), indent=2) + "\n")
        self.file = (self.run_dir / "metrics.jsonl").open("a", buffering=1)
        self.log = logging.getLogger(f"dish_rl.{self.run_dir.name}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        for handler in (logging.StreamHandler(), logging.FileHandler(self.run_dir / "train.log")):
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self.log.addHandler(handler)
        self.wandb = None
        wb = config["wandb"]
        if wb["mode"] != "disabled":
            import wandb
            self.wandb = wandb.init(project=wb["project"], entity=wb.get("entity"),
                name=self.run_dir.name, config=config, dir=str(self.run_dir), mode=wb["mode"])
            self.wandb.define_metric('train_step')
            self.wandb.define_metric('bc_updates')
            self.wandb.define_metric('*', step_metric='train_step')
            self.wandb.define_metric('bc/*', step_metric='bc_updates')
        self.event = 0

    def write(self, metrics, step=0, phase="rl", *, env_steps=0):
        row = dict(metrics, train_step=int(step), env_steps=int(env_steps),
                   phase=phase, event=self.event, wall_time=time.time())
        self.file.write(json.dumps(row, allow_nan=False) + "\n")
        self.log.info(json.dumps(row, allow_nan=False))
        if self.wandb is not None:
            payload = dict(row)
            if phase == 'bc':
                for key in metrics:
                    if key.startswith(('loss/', 'grad/', 'validation/')):
                        payload[f'bc/{key}'] = payload.pop(key)
            self.wandb.log(payload, step=self.event)
        self.event += 1

    def close(self):
        self.file.close()
        if self.wandb is not None:
            self.wandb.finish()
        for handler in list(self.log.handlers):
            handler.close()
            self.log.removeHandler(handler)
