# Dish PPO training

The default training pipeline is **PPO**, implemented by the vendored RSL-RL
`PPO.update` with a chunk rollout adapter. The actor receives frozen fine-tuned
SigLIP features and proprioception. Five state-value critics also receive full
simulator state. The VLA is frozen and supplies BC warmup targets, followed by
an annealed tracking reward during RL. There is no VLA imitation, distillation,
or reference-policy KL term in the PPO loss.

Nothing under `vla/` is changed or imported. Existing robot USD assets are read
only. Initial per-slot asset/background selection stays fixed for a process;
subsequent trajectories resample object and bin poses. `env.robot_usd` can
override the serrated arm USD.

## Debug run

Start the existing batched VLA server separately. From the repository root:

```bash
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/policy/train_rl.py \
  --config src/mvp_dish/policy/rsl_rl/config/debug.yaml
```

The debug config collects **16 complete VLA trajectories**, performs **100 BC
optimizer updates**, then **1,000 actual PPO optimizer updates**. It uses four
slots with five-second episodes. The longer-run config is `config/train.yaml`.

One `train_step` is one PPO minibatch optimizer step, updating the actor and all
five value critics. It excludes BC updates and environment interactions. A PPO
iteration consists of fresh rollout collection followed by epochs/minibatches;
the exact optimizer-step budget is capped even partway through that iteration.
`env_steps` separately counts actual active-slot controls at 30 Hz (four 120 Hz
physics ticks). BC uses `bc_updates`.

## Models and PPO

- Frozen SigLIP mean-pools patch tokens independently for three calibrated views.
  Pooling is provisional. The actor and each critic have three 1,024-wide hidden
  layers, parameterized in `config/visual_motor.yaml`.
- The actor reuses RSL-RL `MLPModel` and `GaussianDistribution`. It predicts a
  Gaussian latent for a complete 50x14 action chunk. The collector executes
  `tanh(latent)` and converts normalized commands back to robot units.
- PPO stores the original unsquashed Gaussian latent, never a clipped sample.
  Old/new density ratios are correct because the fixed tanh Jacobian cancels.
  Log probabilities, entropy and KL exclude controls after episode termination.
- The critics predict **V(s)**, not Q(s,action). The minimum of the five values
  supplies the conservative baseline and bootstrap value. Every critic head is
  trained against the GAE return, with its own clipped value-loss term.
- Privileged features include both arms' root/joint positions and velocities,
  padded object poses/velocities, bounds, physical properties, bin pose/bounds,
  object masks, remaining episode time and the verifier's full dwell history.
  Actor inference requires neither these features nor any critic or VLA server.
- `algorithms/dish_ppo.py` subclasses RSL-RL PPO. Its clipped surrogate, value
  loss, entropy, gradient clipping and optimization run through the original
  `PPO.update`; the upstream file is unchanged.
- A KL guard checks the current/old Gaussian before each update. If the summed
  KL for any sample exceeds `algorithm.max_rollout_kl`, optimization of that
  rollout stops and fresh samples are collected. This prevents joint-ratio
  overflow for a 700-dimensional chunk. Defaults use a small fixed learning
  rate; RSL's optional adaptive schedule has a 1e-5 floor that is too high for
  the initial actor/chunk scale tested here.

## On-policy collection and early completion

BC splits data by whole trajectory and masks unexecuted chunk tails. It performs
no value or Bellman updates. BC data are discarded before PPO starts.

Each PPO rollout uses one fixed actor snapshot. Finished slots remain inactive
until the whole wave resets, and their later transitions are excluded from
training. The collector records actual chunk durations and captures the next
observation before any reset. Only valid active transitions reach minibatches.

PPO uses fresh rollouts, with no RL replay buffer. Configured optimization epochs
reuse only the current rollout; all its transitions are discarded afterward.
The rollout records its policy version and rejects mixing samples across updates.

For duration `L`, GAE uses:

```
delta = chunk_reward + gamma**L * (1-done) * min(V_next) - min(V_current)
advantage = delta + gamma**L * lam * (1-done) * next_advantage
```

`gamma` is per control; `lam` is per chunk decision. Success and finite episode
timeouts both terminate the task and have zero bootstrap. Advantages are
normalized over valid rollout entries, not padded or singleton minibatches.

## Two-part reward

At each chunk boundary the VLA receives the **current RL observation**. The RL
actor's own chunk causes the next state. Rewards are:

```
tracking[j] = -mean((normalized_RL_target[j] - normalized_VLA_target[j])**2)
r[j] = tracking_weight * tracking[j] / chunk_size + success[j]
chunk_reward = sum(gamma**j * r[j]) over executed controls
```

Success is exactly 1 at the first verifier `pass`, otherwise 0. No other task
reward is added. The tracking weight decreases linearly from 0.9 to 0, driven by
`reward.anneal_updates`. It is frozen while collecting and optimizing one rollout
so PPO's rewards/advantages stay consistent. The new weight applies to the next
rollout. Debug schedules zero at update 800; subsequent rollouts use task reward
only. The collector stops querying VLA once the weight reaches zero.

Action center/scale vectors are explicit in the config. Joint targets use radians
and gripper targets use [0,1]; the simulator retains joint/rate-limit handling.

## Main hyperparameters

| Setting | Meaning |
| --- | --- |
| `warmup.trajectories` | Complete VLA episodes to collect |
| `warmup.updates` | Supervised BC optimizer steps |
| `training.total_updates` | Exact PPO optimizer-step budget |
| `training.rollout_steps` | Chunk decisions per slot before PPO optimization |
| `algorithm.ppo.num_learning_epochs` | Passes over the current rollout |
| `algorithm.ppo.num_mini_batches` | Minibatches per epoch |
| `algorithm.ppo.clip_param` | PPO likelihood-ratio clipping |
| `algorithm.ppo.entropy_coef` | Gaussian entropy regularization |
| `algorithm.ppo.learning_rate` | PPO optimizer learning rate |
| `algorithm.max_rollout_kl` | Stop reusing a rollout if any sample exceeds this KL |
| `algorithm.ppo.desired_kl` | RSL adaptive schedule target, when that schedule is enabled |
| `reward.anneal_updates` | Policy update at which tracking reaches zero |
| `checkpoint.every_updates` | Exact optimizer-step checkpoint interval |

`training.batch_size` controls BC minibatches. PPO minibatch sizes derive from
valid rollout entries and `num_mini_batches`.

## Logging, checkpoints and resume

W&B is disabled by default: no login or sync. Set `wandb.mode: online` or `offline`
explicitly for future runs. Console, `train.log` and `metrics.jsonl` include PPO
policy/value losses, each value head, entropy, approximate KL, KL early stops, clip fraction,
policy std, gradients, reward components, BC validation, and both step counters.

Runs are saved at:

```
/nfs_us/david_chen/rl_ckpt/<task>/<model_name>/<YYYYMMDD>/<HHMMSS>/
```

Each run saves its resolved config and metadata. `bc_complete.pt`, numbered
`step_*.pt` snapshots, `final.pt` and compact actor-only `policy.pt` are kept.
Periodic checkpoints use exact **policy optimizer steps** (debug: 500; longer
runs: 250,000). Frozen SigLIP weights are referenced by path and not duplicated.
Checkpoints contain no rollout or BC tensors. VLA demonstrations can be saved
separately in the LeRobot cache described below; PPO rollout data are never saved.

## Reusable VLA warmup data (LeRobot)

`warmup.cache.save: true` saves newly collected VLA warmup demonstrations by
default. Recording renders all three calibrated 640x480 policy views **at 30 fps**,
one frame per control, with the observation captured **before** its paired action.
RGB streams are H.264/yuv420p MP4s; state/action/terminal/chunk fields are Parquet.
LeRobot in `deps/lerobot` writes metadata, episode tables and low-dimensional
statistics. It uses the repository's LeRobot v2.0 format and the same episode
directory layout as v2.1 datasets such as `fold_shorts_bc_0429`.

The default cache directory is:

```
/nfs_us/david_chen/real2sim2real_data/vla_warmup_cache/<task>/<vla_ckpt_name>/YYYYMMDD/HHMMSS/
```

The checkpoint name derives from `vla.checkpoint_dir`, e.g.
`delivery_variable_dish_full_30k_10000`, and can be set explicitly with
`vla.checkpoint_name`. Each dataset also saves the collection config, server
metadata, reset scenes, episode lengths and verifier results. Only executed
controls are recorded. Inactive slots and post-terminal controls are excluded;
an interrupted cache is rejected by BC loading.

Collect data independently, without constructing or training an RL model:

```bash
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/policy/collect_vla_warmup.py \
  --config src/mvp_dish/policy/rsl_rl/config/collect_vla.yaml \
  --trajectories 128 --num-envs 32
```

The collection config allows 30 simulated seconds per episode and verifier early
stopping. `--time-limit` overrides that limit. The batch server must already be
running. Collection allows up to `env.reset_max_attempts` (default 5 in the
collection config) to resample an unstable reset; rejected resets produce no
dataset rows. No inference cap is applied by default: each active environment is sent
in a single request, and the adaptive server chooses the model batch. An explicit
`--microbatch-size 8` caps client requests at eight; the server may apply its own
smaller cap. This optional flag is also available in `eval_vla.py` (omitted/zero
keeps full-request batching). The evaluator's adapted runner is copied outside
`vla/`; the server and files under `vla/` remain untouched.

To reuse the dataset for BC, set these values in the training config:

```yaml
warmup:
  trajectories: 128
  cache:
    load: /absolute/path/to/the/LeRobot/dataset
    encode_batch_size: 8
```

This skips live VLA collection, loads raw observations/actions and computes fresh
frozen-SigLIP features. BC then runs the configured number of optimizer updates,
followed by the existing online PPO pipeline. Recorded chunk boundaries are
preserved; final chunks are padded and masked. Whole episodes define the
training/validation split. Existing local v2.0/v2.1 datasets are supported with
the same three camera keys and `state`/`actions` (or `observation.state`/`action`);
datasets without chunk markers use nonoverlapping 50-control windows. The VLA
server is still used for the subsequent online tracking reward.

Resume with `--resume /path/to/PPO_checkpoint.pt`, using a larger
`training.total_updates` to continue. Actor/critics, optimizer states, counters,
phase and RNG states are restored; collect a fresh on-policy rollout afterward.
The requested configuration supplies the annealing schedule. QC-FQL checkpoints
are incompatible with PPO and are rejected explicitly.

## Evaluation and MP4s

Training automatically evaluates at the end when `evaluation.at_end` is true.
Manual evaluation needs only the saved policy:

```bash
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/policy/eval_rl.py --checkpoint /path/to/policy.pt \
  --num-envs 4 --trajectories 16 --time-limit 30
```

Both use `<run>/evaluations/YYYYMMDD/HHMMSS/episode_XXXX/` with scene reports,
verifier results and `video.mp4`. Recording is enabled by default. FFmpeg
converts the hidden temporary recording to H.264/yuv420p with fast-start headers;
frame counts and full decoding are checked before publishing `video.mp4`.
FFmpeg and ffprobe must be on PATH. Manual `--no-video` explicitly disables it.

The evaluator also supports historical QC-FQL policy exports by their checkpoint
format; it never initializes a critic or VLA client.

## Tests and historical QC-FQL

```bash
PYTHONPATH=src/mvp_dish/policy ~/miniforge3/envs/yam_lab/bin/python -m pytest -q \
  src/mvp_dish/policy/rsl_rl/tests
```

The earlier QC-FQL implementation/configs remain as `qcfql_*.yaml` for historical
artifacts and regression tests. They are not the default trainer. New training
uses `DishPPORunner`, `DishPPO` and `VisualMotorPPOModel`.
