"""Trajectory BC warmup followed by online actor-generated chunk replay."""
from __future__ import annotations
import random
import time
import numpy as np
import torch
from rsl_rl.algorithms.q_chunking import QChunking, tracking_weight, masked_mse
from rsl_rl.storage.chunk_replay import ChunkReplay
from rsl_rl.utils.dish_utils import ActionTransform, RunLogger, encode_observations, evaluation_output_dir


def load_trainable(model, state):
    incompatible = model.load_state_dict(state, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.startswith('encoder.')]
    if missing or incompatible.unexpected_keys:
        raise ValueError(f'incompatible checkpoint: missing={missing}; extra={incompatible.unexpected_keys}')


class DishRunner:
    def __init__(self, env, reference, model, config, run_dir=None):
        self.env, self.reference, self.model, self.config = env, reference, model, config
        self.device = next(model.actor.parameters()).device
        self.transform = ActionTransform(config['actions'], self.device)
        self.algorithm = QChunking(model, config['algorithm'])
        self.logger = RunLogger(config, run_dir)
        self.env_steps, self.bc_updates, self.completed_trajectories = 0, 0, 0
        self.phase = 'bc'
        self.replay = ChunkReplay(config['training']['replay_capacity'])
        self.started = time.perf_counter()

    @property
    def train_step(self):
        """One completed online actor update, paired with one critic update."""
        return self.algorithm.updates

    def log(self, metrics, phase='rl'):
        self.logger.write(dict(metrics, bc_updates=self.bc_updates), self.train_step,
                          phase=phase, env_steps=self.env_steps)

    def encode(self, observations):
        return encode_observations(self.model, observations, self.device)

    def collect_bc(self):
        cfg, env = self.config['warmup'], self.env
        capacity = min(cfg['capacity'], cfg['trajectories'] * (
            (env.episode_steps + self.model.chunk_size - 1) // self.model.chunk_size))
        train, validation = ChunkReplay(capacity), ChunkReplay(capacity)
        total, launched = cfg['trajectories'], 0
        # Split entire trajectories; neighboring chunks never leak into validation.
        validation_count = min(total-1, max(1, round(total * cfg['validation_fraction']))) if total > 1 and cfg['validation_fraction'] else 0
        held_out = set(np.random.default_rng(self.config['env']['seed']).choice(
            total, validation_count, replace=False).tolist())
        while launched < total:
            count = min(env.num_envs, total - launched)
            env.reset(count)
            while env.running.any():
                ids = np.flatnonzero(env.running)
                observations = env.observations()
                selected = [observations[i] for i in ids]
                state = self.encode(selected)
                raw = self.reference.actions(selected)
                targets = self.transform.normalize(torch.from_numpy(raw).to(self.device))
                # Store the normalized command that is actually sent through the same transform.
                actions = np.zeros((env.num_envs, self.model.chunk_size, 14), np.float32)
                actions[ids] = self.transform.denormalize(targets).cpu().numpy()
                result = env.step_chunk(actions)
                valid = torch.from_numpy(result['valid'][ids]).to(self.device)
                for held, buffer in ((False, train), (True, validation)):
                    keep = torch.tensor([(launched+int(i) in held_out) == held for i in ids], device=self.device)
                    buffer.add(state=state[keep], actions=targets[keep], valid=valid[keep])
            launched += count
            self.completed_trajectories = launched
            self.log(dict(trajectories=launched, requested_trajectories=total,
                train_chunks=len(train), validation_chunks=len(validation),
                successes=sum(x is not None and x['status'] == 'pass' for x in env.verdicts[:count])),
                phase='bc_collect')
        return train, validation

    def warmup(self):
        train, validation = self.collect_bc()
        self.model.train()
        if not len(train):
            raise RuntimeError('no BC training data; check validation split and trajectory count')
        batch_size = self.config['training']['batch_size']
        for step in range(self.bc_updates, self.config['warmup']['updates']):
            metrics = self.algorithm.bc_update(train.sample(batch_size, self.device))
            self.bc_updates = step + 1
            if self.bc_updates % self.config['training']['log_every_updates'] == 0 or step == 0:
                if len(validation):
                    with torch.no_grad():
                        batch = validation.sample(batch_size, self.device)
                        prediction = self.model.policy_chunk(batch['state'])
                        metrics['validation/action_mse'] = float(masked_mse(prediction, batch['actions'], batch['valid']))
                self.log(metrics, phase='bc')
        # BC data are discarded; neither critic nor RL replay ever sees teacher transitions.
        self.phase = 'rl'
        if len(self.replay):
            raise AssertionError('RL replay must be empty after supervised warmup')
        self.save('bc_complete.pt')

    def save(self, name):
        state = {key: value for key, value in self.model.state_dict().items() if not key.startswith('encoder.')}
        path = self.logger.run_dir / name
        temporary = path.with_suffix('.tmp')
        torch.save(dict(format_version=2, step_unit='policy_update', train_step=self.train_step,
            config=self.config, model=state,
            algorithm=self.algorithm.state_dict(), actor=self.model.actor_state_dict(),
            env_steps=self.env_steps, bc_updates=self.bc_updates, phase=self.phase,
            completed_trajectories=self.completed_trajectories,
            rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                     torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])), temporary)
        temporary.replace(path)
        self.log(dict(checkpoint=str(path)), phase='checkpoint')
        return path

    def resume(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        load_trainable(self.model, checkpoint['model'])
        self.algorithm.load_state_dict(checkpoint['algorithm'])
        if checkpoint.get('train_step', self.train_step) != self.train_step:
            raise ValueError('checkpoint train_step disagrees with completed policy updates')
        for key in ('env_steps', 'bc_updates', 'completed_trajectories', 'phase'):
            setattr(self, key, checkpoint[key])
        rng = checkpoint['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        if torch.cuda.is_available() and rng['cuda']:
            torch.cuda.set_rng_state_all([item.cpu() for item in rng['cuda']])
        self.log(dict(resumed_from=str(path), replay_restarted_empty=True), phase='resume')

    def export_actor(self):
        path = self.logger.run_dir / 'policy.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(dict(config=self.config, actor=self.model.actor_state_dict(),
                        train_step=self.train_step, step_unit='policy_update',
                        env_steps=self.env_steps, bc_updates=self.bc_updates), temporary)
        temporary.replace(path)
        return path

    def online(self):
        cfg, env = self.config['training'], self.env
        interval = self.config['checkpoint']['every_updates']
        if self.train_step < cfg['total_updates']:
            env.reset()
        self.started = time.perf_counter()
        starting_env_steps = self.env_steps
        self.log(dict(tracking_weight=tracking_weight(self.train_step, self.config['reward'])), phase='rl_start')
        self.model.train()
        while self.train_step < cfg['total_updates']:
            if not env.running.any():
                env.reset()
            ids = np.flatnonzero(env.running)
            observations = env.observations()
            selected = [observations[i] for i in ids]
            state = self.encode(selected)
            privileged = torch.from_numpy(env.privileged_state()[ids]).to(self.device)
            weight = tracking_weight(self.train_step, self.config['reward'])
            with torch.no_grad():
                actions = self.model.policy_chunk(state)
                reference = self.transform.normalize(torch.from_numpy(self.reference.actions(selected)).to(self.device)) if weight > 0 else actions
            raw = np.zeros((env.num_envs, self.model.chunk_size, 14), np.float32)
            raw[ids] = self.transform.denormalize(actions).cpu().numpy()
            result = env.step_chunk(raw)
            # Capture next observations BEFORE any reset. Every stored action caused this next state.
            observations = env.observations()
            next_state = self.encode([observations[i] for i in ids])
            next_privileged = torch.from_numpy(env.privileged_state()[ids]).to(self.device)
            valid = torch.from_numpy(result['valid'][ids]).to(self.device)
            success = torch.from_numpy(result['success'][ids]).to(self.device)
            done = torch.from_numpy(result['done'][ids]).to(self.device)
            tracking = -(actions-reference).square().mean(-1)
            self.replay.add(state=state, actions=actions, privileged=privileged,
                next_state=next_state, next_privileged=next_privileged, valid=valid,
                success=success, tracking=tracking, done=done)
            self.env_steps += int(valid.sum())
            if len(self.replay) >= cfg['learning_starts']:
                count = min(len(ids) * cfg['updates_per_chunk'], cfg['total_updates'] - self.train_step)
                for _ in range(count):
                    weight = tracking_weight(self.train_step + 1, self.config['reward'])
                    metrics = self.algorithm.update(self.replay.sample(cfg['batch_size'], self.device), weight)
                    if self.train_step % cfg['log_every_updates'] == 0:
                        self.log(dict(metrics, tracking_weight=weight, replay_chunks=len(self.replay)))
                    if self.train_step % interval == 0:
                        self.save(f'step_{self.train_step:010d}.pt')
            self.log(dict(tracking_weight=weight, tracking_mse=float(-tracking[valid].mean()),
                **{'reward/tracking': float((weight * tracking * valid).sum() / self.model.chunk_size),
                   'reward/success': float(success.sum()),
                   'reward/total': float((weight * tracking * valid).sum() / self.model.chunk_size + success.sum())},
                successes=int(success.sum()), completed_trajectories=int(done.sum()),
                active_slots=int(env.running.sum()), replay_chunks=len(self.replay),
                env_steps_per_second=(self.env_steps-starting_env_steps)/max(time.perf_counter()-self.started, 1)), phase='rollout')
        return self.save('final.pt')

    def run(self, resume=None):
        try:
            if resume:
                self.resume(resume)
            if self.phase == 'bc':
                self.warmup()
            final = self.online()
            self.export_actor()
            self.reference.close()
            if self.config['evaluation']['at_end']:
                from rsl_rl.runners.dish_evaluation import evaluate
                from rsl_rl.models.visual_motor_model import VisualMotorActor
                actor_config = {key: value for key, value in self.config['model'].items()
                                if key not in ('critic_hidden_dims', 'num_qs', 'privileged_dim')}
                actor = VisualMotorActor(**actor_config, vision_model=self.model.encoder.vision_model).to(self.device)
                load_trainable(actor, self.model.actor_state_dict())
                output = evaluation_output_dir(self.logger.run_dir, 'automatic')
                metrics = evaluate(self.env, actor, self.config, output, source='automatic',
                                   record_video=self.config['evaluation'].get('record_video', True))
                self.log(dict(metrics, evaluation_dir=str(output)), phase='eval')
                if metrics['eval/success_rate'] > 0:
                    import shutil
                    shutil.copyfile(final, self.logger.run_dir / 'best.pt')
            return final
        except BaseException as exc:
            self.log(dict(error=f'{type(exc).__name__}: {exc}'), phase='error')
            raise
        finally:
            self.logger.close()
