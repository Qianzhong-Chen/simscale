# AlphaNIST-style dish RL

## Next run: all plates, all bins, six stages

The next-run settings are edited directly in `config/train.yaml`. Previous
five-stage experiments keep their immutable launch configs and banks.

```yaml
env:
  assets_assignment: assets_assignment/alphanist_all_plates_bins_reach.json
  arm: nearest
  randomization:
    plate_xy: [[0.44, -0.41], [0.54, 0.41]]
    bin_xy: [[0.54, -0.12], [0.65, 0.12]]
training:
  total_updates: 100_000
  init_checkpoint: null
algorithm:
  learning_rate: 1e-4
```

Use `alphanist.configuration.load_config` when reading this configuration.
Write integers with underscores (`100_000`) and floats in scientific notation
(`1e-4`, `5.0e-3`). PyYAML reads `1e-4` without a decimal point as a string; the
loader converts it to a float, without arbitrary expression evaluation. Older
configs written as `1*10^5` or `1*10^-5` still load. Resolved configs retain numeric values; each
run also saves the original `source_config.yaml` and resolved asset assignment.
The shared VLA configuration loader is unchanged.

The assignment JSON contains the catalog reference and explicit type IDs:
**51 plate/dish types and all nine bins**, with bowls, cups and mugs excluded.
Every type participates. The one flat-placement-incompatible pairing, the
largest square platter with the smallest bin, is excluded with the existing
1 cm verifier margin. Of 458 compatible plate/bin pairs, **102 pairings** are
selected for the first run: two distinct bins per plate, all nine bins covered,
with capacity-balanced matching favoring tighter and looser fits. The resolved
assignment also records the 356 compatible held-out pairings.

Each environment instantiates **one plate and one bin**, distributed across
these pairs. It does not simulate 51 inactive dishes and nine inactive bins per
slot. Pair identity stays fixed for each slot; SGS samples states *conditioned
on that pair*, with the existing 20% balanced family/arm exploration component.
This is an explicit scaling adaptation from global SGS. Reported family reset
probabilities aggregate the conditional probabilities over the slot allocation.
SGS success estimates initially pool outcomes by plate type and stage. Once a
pair/stage has 32 outcomes, its own history is blended with the pooled estimate
using a 32-episode prior. This is configured by `success_estimator: hierarchical`
and `pair_refine_min_episodes`; legacy checkpoints retain per-entry estimation.

Both plate and bin positions vary in workstation coordinates. Rejection sampling
prevents initial footprint overlap and limits distance from the selected arm.
The arm nearest the **pickup** position is selected once and retained through
all snapshots of that grasp. Both arms use the same seven-action policy; the
other arm stays at its default pose. Observation dimensions and actor/critic
network settings are unchanged, allowing optional weight initialization.

| Family | Episode start |
|---|---|
| `placement` | Dish held over the randomized bin |
| `transport_horizontal` | Dish held above its pickup location |
| `transport_vertical` | Dish grasped on the table |
| `near_grasp` | Open gripper beside the dish |
| `reach` | Open gripper extended in the air, about 13 cm above the grasp target |
| `ordinary` | Arm at its default pose; dish on the table |

The new bank format saves plate/bin identity, active arm, randomized bin state,
pickup position, full object state and robot state. It validates pair identity
and nearest-arm selection. Each accepted grasp supplies five cached families;
`ordinary` samples fresh plate/bin layouts on every reset and uses a virtual
pair/arm identity for SGS, with no cached simulator state. All six families retain
equal mass in the balanced component despite different physical entry counts.
held states must survive restoration in two slots with the same geometry,
and pre-lift states must pass a restored lift/hold probe. Every accepted bundle
must also pass an open/withdraw terminal-success probe (`validate_release: true`),
so the placement family has an observed positive reward for each cached grasp.
The reach snapshot
must actually reach its aerial target. Grasp offsets scale with plate size.
Preparation proposes bin layouts within 0.42 m XY of the selected arm, varies
grasp pad height for thin/deep plates, and carries the dish root 0.13 or 0.20 m above
the bin rim after an extra-clearance lift. These proposal settings are separate
from fresh ordinary resets, which retain the environment's full randomization.
The former 0.055 m clearance blocked transport for several plate shapes.
Geometry, physics and validation settings bind the progress signature; proposal
tuning preserves already validated snapshots and records `proposal_history`.
When resuming a partial bank, `focus_incomplete_pairs` assigns the preparation
batch to unfinished pairs and directs candidate arms toward missing quotas.

With `entries_per_pair_arm: 4`, the target is **4,080 states**:
102 pairs × two arms × four grasp sequences × five cached stages. Preparation defaults to
204 environments (two per pair), independent of the 4,096 training batch. It
checkpoints generation progress in `.generation.pt` after each attempt and
publishes the final bank only when every pair/arm quota is complete. Repeating
the prepare command continues from saved progress with another attempt budget.

```bash
# Prepare and validate the new bank (no RL training).
/home/david_chen/miniforge3/envs/yam_lab/bin/python -u \
  src/mvp_dish/policy/train_alphanist.py --mode prepare \
  --config src/mvp_dish/policy/alphanist/config/train.yaml
/home/david_chen/miniforge3/envs/yam_lab/bin/python -u \
  src/mvp_dish/policy/train_alphanist.py --mode validate \
  --config src/mvp_dish/policy/alphanist/config/train.yaml
```

To initialize from the current run's 20k checkpoint, set
`training.init_checkpoint` to that checkpoint's full path. Actor/critic weights
and their normalizers load, while optimizer, SGS history, LR cycles and counters
start fresh. This differs from `--resume`, which restores the old task/config.
The initialization field is currently unset; no new training has started.

Geometry surfaces are deterministic per USD/content/point-count and cached in
`env.geometry_cache`, so training and evaluation see identical point ordering.
Periodic evaluation remains 48 balanced-family plus 48 fresh ordinary episodes,
with six separate top-camera videos. It logs type coverage and success by plate,
bin and arm; a 48-episode pass samples a subset of 102 pairs. Videos stay local.
The six-stage LR milestone needs eight episodes per family. Legacy four/five-stage
bank evaluation remains supported, including the original distribution seeds.

**Validation status:** 95 CPU tests pass, including assignment/layout/arm routing,
conditional SGS, stage coverage, cache reproducibility, bank serialization,
resumable generation, procedural ordinary resets, pooled SGS and weight initialization.
A six-environment GPU smoke passed (864 points, finite PPO losses, selective
partial reset). The complete bank has 4,080 snapshots and four unique starts per
cached pair/arm/stage group. Independent validation restored all 816 placement
starts without unstable grasps and passed 804 release probes, with positives
for every pair. The 4,096-environment smoke passed 20 optimizer updates with
finite losses, changed cloud encoder weights and correct partial resets. Peak
process GPU usage was 12,631 MiB; total startup and smoke runtime was 295.6 s.
The normal training command is ready; full training has not been started.

## Five-stage baseline reference

The following describes the previously validated five-stage setup and its
historical artifacts. Use the next-run section above for the current YAML.

Independent implementation for one dish per episode across several dish shapes.
The existing SigLIP/VLA/50-action-chunk training and evaluation paths are unchanged.

## Implemented method

- Standard vendored RSL-RL PPO, without changing its loss/update implementation.
- Separate actor and single critic, consuming the same observations and owning
  independent trainable point-cloud encoders. All weights start from scratch.
- AlphaNIST Figure 3: flattened XYZ -> 256 ELU -> 128 ELU; proprioception and
  previous action -> 150 projection/running normalization; concatenate -> 256
  projection -> two SimBa residual blocks -> layer normalization/output.
- One active YAM arm, seven Gaussian commands: six joint increments and a
  gripper increment at 25 Hz. The Gaussian sample is stored for PPO; tanh bounds
  execution. YAM dimensions/controller parameters replace the paper's Franka.
- Cached USD surface points for dish, bin, and articulated robot links. Runtime
  transforms are batched GPU operations. No cameras, RGB, SigLIP, VLA server,
  demonstrations for BC, or frozen embeddings are used during training.
- Full simulator reset bank covering placement, horizontal transport, vertical
  transport, near-grasp and ordinary starts. All families use the same final-success reward. SGD/PPO minibatches
  contain raw coordinates, so encoder gradients are preserved.
- Global AlphaNIST-style sampling: `floor + sqrt((p + success_offset) * (1-p))`,
  with a rolling outcome history per bank entry. The next-run default offset is
  `0.05`, adding priority for zero-success starts; `0` recovers paper Eq. 4.
  Simultaneous episodes using the same entry are all counted. The offset,
  outcome history and sampler random generator are checkpointed.
- Binary terminal success plus a small configurable squared-action, velocity and
  torque cost. The GPU outcome implementation preserves the existing rollout
  criteria: containment, release/clearance, bin support, orientation, and two
  seconds of stability. Grasping/lifting is not an additional success condition.
  Containment uses all visual/collision mesh vertices, reduced to their convex
  hull without changing directional extrema. It retains the 1 cm inward margin;
  it no longer rotates a catalog box containing empty corners of round dishes.
  Geometry is cached once per asset and transformed in bounded GPU batches.

## Task adaptations and unspecified paper details

This reproduces the published recipe on YAM/dishes, not the original 20-task
Franka/NIST benchmark or its compute scale. AlphaNIST code/configuration was not
publicly available when this implementation was written.

The gripper coordinate frame, fixed per-asset point ordering, point counts,
bank size, history/floor, PPO hyperparameters, controller limits, cost coefficient,
and 30-second episode horizon are explicit configuration choices. The network
diagram, standard PPO and separate actor/critic follow the paper. The sampling
kernel includes a configurable failure bonus; setting `success_offset: 0`
recovers the published equation. Sampling history 100 is adopted from SGS. The bin pose is a reachable
single-arm task setup rather than a requirement from the paper.

The observation adds remaining episode time and dwell-history fill fraction to
robot pose/twist, joint positions and the previous action. Evaluation uses the
same observations and the actor alone.

Actor and critic network sizes and initialization are configured independently:

```yaml
model:
  actor:
    cloud_hidden: 256
    cloud_embedding: 128
    proprio_embedding: 150
    width: 256
    blocks: 2
    expansion: 4
    weight_init: xavier_uniform
    output_gain: 0.01
    init_std: 0.5  # initial Gaussian action standard deviation
  critic:
    cloud_hidden: 256
    cloud_embedding: 128
    proprio_embedding: 150
    width: 256
    blocks: 2
    expansion: 4
    weight_init: xavier_uniform
    output_gain: 1.0
```

The default dimensions match AlphaNIST Figure 3 for both networks. Each section
can be tuned separately; the actor and critic always own separate weights.
`model.actor.init_std` controls action sampling. Each network's `output_gain`
controls its orthogonal output-head initialization. Evaluation constructs the
actor alone using the actor settings saved in its checkpoint. Checkpoints with
the older shared model block remain readable for evaluation and resume.

Hidden layers default to Xavier uniform with unit gain; every Linear bias is
zeroed. The optional Kaiming initializer uses fan-in/ReLU gain as an approximation
for this network's ELU/SiLU activations. Output heads use their separate
orthogonal gains, keeping initial action means small. The initializer does not
change action-distribution parameters or normalization statistics. Loading a
checkpoint restores its saved weights, overriding the fresh initialization.
These initialization choices are explicit task adaptations; AlphaNIST does not
report an initialization recipe.

The actor and critic contain no dropout layers. AlphaNIST Figure 3 shows no
dropout and its text does not specify a rate; this is not a verified statement
about unpublished implementation defaults. For the initial PPO baseline,
dropout remains off. Independently sampled masks during rollouts and policy
updates can destabilize likelihood ratios. Supporting dropout would require
appropriate mask handling, as discussed in
[Consistent Dropout for Policy Gradient Reinforcement Learning](https://arxiv.org/abs/2202.11818).

To switch asset identities at reset without respawning USD, each slot contains
the configured variants and parks inactive bodies on the floor outside the
workspace. Exactly one variant participates in the task or observation. The
extra actors still have a physics/memory cost; the capacity benchmark
includes this arrangement. Physics actor topology stays fixed because
changing disable-simulation flags reorders tensor-view indexing in this Isaac
version.

## Commands

The current settings are in `config/train.yaml` and are used by the normal launch:

```bash
python src/mvp_dish/policy/train_alphanist.py
```

The configured five-stage production bank was prepared and validated on
2026-10-21. The direct launch is ready; no additional preparation command is
needed. See `RUNNING.md` and `VALIDATION.md` for the 4,096-environment debug checks.

Do not resume the previous noise-diverged checkpoint: resume intentionally
restores its original model/curriculum config. This preset retains the network
sizes, task and reward, and adds these explicit task adaptations:

- `model.actor.min_std: 0.1`, `max_std: 1.0`: bound learned Gaussian spread,
  projecting its parameter after every optimizer step. Initial spread remains 0.5.
- `model.actor.mean_limit: 2.0`: smooth bound on the Gaussian mean before noise
  and the environment's final tanh. Deterministic evaluation uses the same mean.
- `algorithm.learning_rate: 0.0001`: start each cosine cycle at this peak.
- `training.learning_rate_schedule`: cosine decay to `0.00001` over 25,000 actual
  optimizer steps, then hold the minimum until a harder curriculum is confirmed.
  `training.max_learning_rate: 0.0001` caps the peak. KL adaptation is disabled.
- `algorithm.entropy_coef: 0.0`: disable the latent-Gaussian entropy incentive
  for this initial stabilization experiment.
- `curriculum.uniform_mix: 0.2`: mix 80% SGS with 20% exploration balanced over
  reset-family/dish-shape groups. Each of five families gets at least 4%, even
  if expanding the bank creates unequal numbers of entries per family.

`config/train.yaml` matches run 20261022/013704, which reached 95.8% on the
balanced bank and 91.7% on ordinary starts at 55k updates. The code also has
optional settings that are off in this preset: `env.outcome.arm_speed_limit`,
`arm_joint_speed_limit`, `release_force` and `release_hold` (a still arm and no
finger contact at success), `env.placement_action_cost` and
`post_release_speed_cost` (placement penalties), and `env.ordinary_arm_start`
(moved-joint arm starts). Fresh runs that turned on the success or penalty terms
lost placement success early: the speed penalty dropped placement from 64 of 64
to 2 of 64 starts by 10k updates, and a 0.1 rad release hold let a fresh policy
succeed on 1 of 32 placement starts.

These are not reported AlphaNIST defaults. Tune the training settings directly
in `config/train.yaml`.
The original experiment's settings remain in its immutable saved run config.
Setting both `uniform_mix` and `success_offset` to zero restores literal Eq. 4;
`uniform: true` remains the paper's uniform-over-entries ablation. Mixture settings
and RNG are checkpointed. Safeguards do not establish task convergence.

SGS mixes reset families continuously, so it does not announce discrete stage
starts. The cosine restart therefore uses a monotonic progress milestone from
the balanced evaluations: a harder family must reach at least 5% success, with
at least two successes among at least nine episodes, in two consecutive evaluations.
Family order is placement, horizontal transport, vertical transport, near-grasp,
then ordinary. A confirmed
advance restarts cosine at `1e-4`; drawing a different family or regressing to an
easier family does not restart it. If several harder families qualify together,
the furthest one is used. These milestones label LR cycles only and do not
change the sampler or add a stage identifier to observations.

All thresholds and decay duration are configurable in `train.yaml`.
`restart_on_curriculum_progress: false` disables automatic revival. It requires
periodic balanced-bank results; without those, cosine simply decays and holds
its floor. The cosine phase, evidence counters and last evaluation update are
checkpointed, including evaluations occurring at a retained checkpoint boundary.
W&B logs the actual learning rate as `train/learning_rate` and cycle details
under `train/lr_schedule/`. Curriculum restarts also appear in terminal eval
summaries and `evaluation_metrics.jsonl`.

Run from the repository root in the `yam_lab` environment:

```bash
python src/mvp_dish/policy/train_alphanist.py --mode smoke --num-envs 2

# Small correctness bank: all five families for each of the three shapes.
python src/mvp_dish/policy/train_alphanist.py \
  --config src/mvp_dish/policy/alphanist/config/debug.yaml --mode prepare
python src/mvp_dish/policy/train_alphanist.py \
  --config src/mvp_dish/policy/alphanist/config/debug.yaml --mode validate

# Small training test, then automatic actor-only evaluation/video generation.
python src/mvp_dish/policy/train_alphanist.py \
  --config src/mvp_dish/policy/alphanist/config/debug.yaml

# Prepare the new bank, validate it, then launch only when desired.
python src/mvp_dish/policy/train_alphanist.py --mode prepare --num-envs 192
python src/mvp_dish/policy/train_alphanist.py --mode validate --num-envs 96
python src/mvp_dish/policy/train_alphanist.py

# Manual evaluation and resume.
python src/mvp_dish/policy/train_alphanist.py --mode eval --checkpoint /path/to/final.pt
python src/mvp_dish/policy/train_alphanist.py --resume /path/to/final.pt --updates 200000
```

`--num-envs` overrides the configured count. Training defaults to 4,096 and
debug runs to six; evaluation renders four environments by default.
see [parallelism measurements](PARALLELISM.md) for tested larger counts.
`--updates` counts actual optimizer steps, not
controls, environment transitions, or PPO rollout iterations.

Training uses a compact terminal display by default:

```text
PPO 2000/100000 [12:40<10:20:40] |████░░░░| pi=-0.002 v=0.05 SR=61% t/s=17000
```

The [tqdm](https://tqdm.github.io/docs/tqdm/) bar counts actual optimizer updates,
including the starting count when resuming. `pi` is actor surrogate loss, `v` is
value loss, `SR` is success among episodes completed in the latest reported
rollout, and `t/s` includes collection and optimization. `SR=--` means no episodes
completed in that rollout. Elapsed time and estimated remaining time appear in
brackets. The run directory and W&B dashboard URL are printed once.

All simulator, SDK and detailed progress output is captured in `<run>/train.log`;
JSONL metrics and W&B retain the full metrics. Automatic and manual evaluation
use a separate episode progress bar and capture their worker output in
their evaluation folder under `evaluation.output_root`. The terminal prints
the final checkpoint and the complete evaluation folder location.

These options control terminal output without changing metric logging:

```yaml
logging:
  console: compact       # verbose streams the complete worker log to the terminal
  progress_bar: true     # false prints occasional compact status lines instead
```

`training.log_every_updates` controls the console reporting interval (currently
20 updates). Ctrl+C forwards an interrupt to the isolated worker and gives its
W&B logger time to flush before exit. Existing checkpoint intervals still apply.

Preparation uses contact-only IK to create initial states, without training on
its actions. A bundle is accepted only after the dish is physically lifted,
carried over the bin, and both aerial states survive restoration under gravity.
For vertical transport, the closed grasp is saved while the mesh bottom is still
at table height. It must remain stable, survive restoration, and pass a fresh
lift-and-hold probe; remaining stationary on the table alone does not validate it.
`held_validation_permutations: 2` restores every held candidate in two different
slots and maps failures back to the original candidate, rejecting fragile grasps
without loosening the 18 mm drift limit.
It fails without publishing an incomplete bank. Existing bank files are not
overwritten: select a new path in the configuration to regenerate them.

The independent `validate` probe restores held states, opens the gripper and
withdraws, then applies the final verifier. It records per-shape results and
requires at least one positive terminal result in the shared task mixture.
Some shapes can require additional alignment; the probe is not a trained policy.

## Reset-bank sampling and coverage

The bank stores valid simulator initial states, not actions or replay transitions.
SGS draws a cached state at each reset; rollouts then use the current actor.
The present bank is fixed. It does not generate fresh held poses online or jitter
contacts independently at reset.

The previous production bank has 384 states: three shapes, four families, 32 entries per
cell. Ordinary positions span approximately 4 cm in XY; placement positions for
the plate and saucer span only about 0.5 mm, although grasp/joint states differ.
Only post-lift and above-bin endpoints are cached along transport. Distinct state
IDs therefore do not establish continuous workspace coverage.

The next-run config requests **480 states**, with 32 entries for each of three
shapes and five reset families:

| Family | Initial state |
|---|---|
| `placement` | Dish held above the bin |
| `transport_horizontal` | Dish already lifted near its pickup location |
| `transport_vertical` | Dish grasped but still resting on the table |
| `near_grasp` | Open gripper beside the dish |
| `ordinary` | Ordinary tabletop start with the arm at its default pose |

The prepared target is `reset_bank_transport_vertical.pt` beside the original bank.
It contains 480 states across 15 stage/shape groups, with 32 distinct states in
each group. Independent placement release/withdrawal validation passed 96/96
with the mesh verifier. Training fails before starting the simulator if the bank
is missing. Existing bank files are never overwritten by preparation. Old four-stage banks and
their integer labels remain readable with their original configs; a five-stage
config rejects a four-stage bank. The old `transport` evaluation name aliases
`transport_horizontal`; it cannot supply a missing vertical stage.

New runs save `reset_bank_coverage.json`: counts, duplicate-state checks and
position/joint ranges per family/shape. A broader bank needs quotas across
distance-to-bin, lift height, grasp geometry, object pose and workspace position,
plus held-out generation seeds for evaluation. New held states should be sampled
along physically executed approaches, grasps, lifts and carries, then restored
and validated under gravity. Independently jittering object and fingers can
destroy a valid grasp. The current generator does not yet produce this denser
stratified bank; adding the pre-lift snapshot fills one specific stage gap.

SGS is not a stage-promotion rule. With the original kernel (`success_offset: 0`),
a 99%-successful entry has about 996 times the weight of a zero-success entry
at the configured floor. The next-run `curriculum.success_offset: 0.05` gives
zero-success entries nontrivial priority while retaining maximum weight near
47.5% success. `uniform_mix: 0.2` reserves 4% per family in the five-stage
balanced bank. The offset variant can allocate approximately 84% of resets to
the last unsolved family once the other families saturate.

The offset is saved in sampler checkpoints. Loading an older checkpoint without
this field restores offset zero, preserving its original sampling probabilities;
the configured 0.05 applies to fresh runs. The offset alone needs no new bank;
the added vertical-transport stage does require one.

## Parallelism benchmark

```bash
python src/mvp_dish/policy/benchmark_alphanist.py
# Explicit counts, or longer confirmation beyond the 30-second episode horizon:
python src/mvp_dish/policy/benchmark_alphanist.py --counts 1024 2048 4096
python src/mvp_dish/policy/benchmark_alphanist.py --counts 4096 --iterations 25
```

Each count runs in a fresh process with the full scene, raw point-cloud rollout
storage, independent actor/critic encoders, and real PPO updates. One warmup
iteration is excluded from throughput. CUDA synchronization bounds the timing;
external GPU memory sampling includes PhysX and other allocations outside Torch.
Workers check finite observations/losses/weights, changed encoders, independent
resets and full-batch timeout resets. PhysX buffer overflow invalidates a trial
even if the process finishes normally. The sweep stops at the first failed count.

The training and benchmark configs set `env.physx.gpu_max_rigid_patch_count` to
2,097,152: the IsaacLab default 163,840 overflows at 1,024 environments in this
scene. Optional `env.physx` values are passed to IsaacLab's `PhysxCfg`; omitted
values preserve its defaults. No reward, model, controller or scene is simplified.
The existing 12-state debug reset bank is used to measure capacity. This does
not measure convergence or replace preparation of the larger training bank.
No checkpoints, videos, or W&B sessions are created by the benchmark. Configs,
worker logs, GPU samples and result JSONs are saved under the benchmark run.

## Artifacts and evaluation

Runs are saved under:

```text
/nfs_us/david_chen/rl_ckpt/<task>/<model>/YYYYMMDD/HHMMSS/
```

Each run saves its resolved `config.yaml`, provenance/reset-bank SHA256,
`metrics.jsonl` (losses, timing, episode/success counts by family), periodic
optimizer-update checkpoints, `final.pt`, and actor export `policy.pt`.
Resume checks the reset-bank digest and restores optimizer, normalization,
sampler, random-generator states and update counters, then collects fresh episodes.
It does not replay a partially optimized rollout or promise identical PhysX
contact-solver continuation across process restarts.

The GPU is shared. If PhysX cannot allocate memory, it keeps serving stale state
and logs errors such as `PhysX error: ... failed to allocate memory`. Training
stops at the first PhysX error rather than learn from a dead scene. Resume from
the run's latest `checkpoint_*.pt` with `--resume` once memory is free.

The training config enables online W&B logging to `stanford-qianzhong/mvp_dish_rl`
using the locally authenticated account. `wandb.entity`, `project`, `name`,
`group`, `tags`, and `mode` are configurable. Debug and benchmark configs disable
W&B. Credentials are read by the SDK and are never saved in the run config.

The current default settings are 4,096 environments, 32 controls per rollout
(131,072 transitions), five PPO epochs, four minibatches (32,768 transitions per
minibatch), Adam at `1e-4` with curriculum-restarted cosine decay to `1e-5`,
discount `0.999`, GAE lambda `0.99`, PPO clip `0.2`, entropy coefficient `0`, value
coefficient `1.0`, gradient clipping `1.0`, initial action standard deviation
`0.5` bounded to `[0.1,1.0]`, and 20% balanced curriculum exploration. The budget
is 100,000 actual optimizer updates, with retained checkpoints
every 10,000 updates. These task hyperparameters are initial choices for this
adaptation, not a claim that the paper reported every value.

W&B charts use actual `optimizer_updates` on the x-axis. They include actor,
value and combined losses, entropy/action spread, learning rate, episode return
and length, success rates by reset family, SGS sampling allocation, and training
throughput. Training success rates describe the sampled curriculum mixture.
Periodic evaluation measures balanced-bank and ordinary starts; a separate
curriculum-mixture pass is optional. Final/manual evaluation defaults to ordinary
tabletop starts.

The launcher prints the resolved LR schedule, action-distribution bounds,
entropy coefficient, sampling mixture and evaluation budget before starting its
worker. Check this summary when beginning a run; `launch_config.yaml` and
`config.yaml` preserve the actual settings used by that run.

Curriculum charts are grouped by metric, with the reset stage as the final key:

```text
curriculum/sampling_probability/<stage>
curriculum/success_rate/<stage>
curriculum/episodes/<stage>
```

Here `<stage>` is `placement`, `transport_horizontal`, `transport_vertical`,
`near_grasp`, or `ordinary`.
Success rates and episode counts refer to episodes completed in the latest
rollout. A success rate is omitted when no episodes from that stage completed.
The five sampling probabilities sum to one and describe the next reset draw.

Each run writes `wandb.json` with its dashboard URL and identity. Checkpoints
preserve this identity; resume in the same project/entity reconnects to that run
with `resume="allow"`, following the [W&B resume API](https://docs.wandb.ai/guides/runs/resuming/).
The run config, provenance, JSONL metrics and checkpoints are also saved locally.

Periodic evaluation runs every 5,000 actual optimizer updates by default. A new
worker evaluates a frozen checkpoint while the training scene pauses in memory.
It does not reset training slots, change training RNG, update normalizers, collect
training transitions, or update SGS history. GPU space is needed for a second
small simulation context; the training worker remains camera-free.

The camera-free pass evaluates 48 episodes from each of two distributions
(96 total), each in one parallel wave:

- `balanced_bank`: approximately equal coverage of the 15 family/shape cells
  (3–4 per cell, 9–12 per reset family).
- `ordinary`: fresh tabletop positions with balanced shapes, requiring the
  whole task. Fixed seeds allow comparisons across checkpoints.

The current curriculum mixture's SR is already logged during training, so its
separate evaluation pass is disabled by default. Adding `curriculum` to
`evaluation.periodic.distributions` enables a frozen-checkpoint mixture pass.

The balanced pass reuses training-bank starts; it is not a held-out reset-bank
generalization test. Actions are stochastic by default, matching training;
`evaluation.periodic.action_mode` can select deterministic actions. Fixed seeds
do not guarantee identical contact trajectories.

A separate small camera worker records one illustrative trajectory for each
`evaluation.periodic.video_distributions` entry: placement, horizontal transport,
vertical transport, near-grasp and ordinary (five MP4s total). The first four explicitly select
their reset-bank family; ordinary uses a fresh tabletop full-task start.
With `vary_video_seed: true`, video seeds are the configured base plus optimizer
update count. Starts vary reproducibly between checkpoints. Metric seeds stay fixed.
Only the top camera is instantiated;
wrist cameras are disabled. These videos are separate from the metric episodes;
their outcomes do not replace the metric results. W&B receives:

```text
eval/success_rate/{balanced_bank,ordinary}
eval/balanced/success_rate/<stage>
eval/success_rate_by_asset/<distribution>/<asset>
eval/checks/<distribution>/<verifier_condition>
policy/action_saturation_fraction
policy/action_std_min, policy/action_std_max, policy/action_mean_abs
```

Evaluation MP4s are saved locally. `evaluation.periodic.upload_videos: false`
disables W&B video uploads; scalar evaluation metrics continue to be logged.

Tune `evaluation.every_updates` and `evaluation.periodic`. Setting the interval
to zero disables periodic evaluation. All evaluation artifacts use
`evaluation.output_root`, defaulting to
`/nfs_us/david_chen/yamlab_output/mvp_dish/rl`, and
`evaluation.algorithm_name`, defaulting to `alphanist`. They are grouped by
task, algorithm and training-run date/time:

```text
<output_root>/<task>/<algorithm_name>/<run_date>/<run_time>/evaluations/
  evaluation_metrics.jsonl
  update_000005000/
    summary.json
    metrics_config.yaml
    metrics.log
    metrics/resolved_config.yaml
    metrics/results.json
    videos_config.yaml
    videos.log
    videos/resolved_config.yaml
    videos/results.json
    videos/<stage>/trajectory_*.mp4
```

The complete evaluation folder contains configs, worker logs, per-episode
results, metric summaries and videos. Camera-free evaluations use the same
output root. Terminal summaries report the whole folder, and W&B records it as
`latest_evaluation_output`. Evaluation videos are not uploaded to W&B by default.

The metric pass remains 48 balanced-bank plus 48 ordinary episodes. Video
coverage is configured independently, and video outcomes do not replace metric
results. Configs without `video_distributions` retain their original video
distribution list; configs without `vary_video_seed` retain their original seeds.

Each episode and its recording stop on verifier success or another terminal
condition. Finished slots receive no further policy inference or video frames;
unfinished slots continue independently. The evaluator stops the wave once all
requested slots finish. The 30-second limit is a timeout, not a required video
duration. Success still includes the verifier's stability dwell and orientation
checks; visual containment alone can be insufficient. Per-episode results include
termination reason, simulated seconds, checks and recorded frame count.

Checkpoint retention stays every 10,000 updates. Evaluation at intervening 5,000
boundaries uses a temporary snapshot, removed after evaluation.

Final evaluation runs in a new process after training exits and releases its
GPU scene. Final/manual evaluation defaults to ordinary tabletop starts. Each
trajectory has a top-camera H.264/yuv420p MP4, probed after finalization:

```text
<output_root>/<task>/<algorithm_name>/<run_date>/<run_time>/evaluations/YYYYMMDD/HHMMSS/
  config.yaml
  resolved_config.yaml
  evaluation.log
  results.json
  ordinary/trajectory_*.mp4
```

Training rollouts are not saved or recorded as videos.

## Sources

- [AlphaNIST paper](https://arxiv.org/abs/2610.13354)
- [Success-Guided Sampling paper](https://arxiv.org/abs/2610.12465)
- IsaacLab's vendored Dexsuite surface sampler is reused for USD geometry.
- RSL-RL's vendored PPO, Gaussian distribution, rollout storage and running
  normalization are reused directly.
