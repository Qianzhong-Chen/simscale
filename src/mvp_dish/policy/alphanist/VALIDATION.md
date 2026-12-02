# Correctness validation — 2026-10-19

## Six-stage multi-asset development — 2026-10-21

**95 CPU tests pass; 4,096-environment heterogeneous GPU smoke passed.** Bank
generation completed with 204 environments. No new full RL training run has
started. New-scene evidence is recorded separately from the five-stage results below.

Implemented the aerial `reach` reset, all 51 plate/dish types and nine bins,
explicit JSON assignments, rejection-sampled randomized layouts and nearest
pickup arm. The six-family bank stores complete bin/object/robot/arm state and
selects 102 of 458 compatible pairs (the largest platter/smallest-bin pairing fails
the unchanged flat footprint margin). Both types remain in other pairings.

To retain batch efficiency, each slot has one fixed plate/bin pair; SGS samples
within that pair and aggregates logged family probabilities over slot allocation.
The scene uses IsaacLab's heterogeneous USD spawner, separate from the existing
legacy scene. Surface triangulation/FPS reuse IsaacLab; deterministic content-
keyed caching preserves identical train/eval ordering without advancing training
RNG. PPO, the model, action dimensionality and observation sizes are unchanged.

CPU checks cover numeric expression types/rejection of arbitrary expressions,
immutable assignment resolution, all 204 selected pair/arm layout combinations, arm-
selective partial writes, conditional SGS histories/resume and geometry matching,
six-family evaluation counts, v2 bank identity/nearest-arm validation, cache
invalidation and RNG isolation, weight initialization with fresh optimizer,
procedural ordinary identities, hierarchical plate/stage success pooling, and
quota-complete/resumable generation using a CPU state fixture. These fixtures
do not establish physical grasp feasibility for the new types/layouts.

The generator saves compact preallocated state tensors, resumes its next attempt
budget from `.generation.pt`, filters unreachable aerial starts and physically
validates grasps before publishing. Main target: 4,080 states, with ordinary
starts sampled fresh. GPU smoke used 864 points, finite PPO losses, changed cloud
encoder weights, and verified selective reset. Bank generation/release probes
are complete; full training-batch smoke passed. Existing checkpoint evaluation
and distribution seeds are preserved by the regression suite.

Preparation transport correction: 0.13 m rim clearance with an elevated lift
passed complete restore/release checks for 15/22 targeted starts, versus 0/22
for 0.055 m under the same sampled layouts. The tighter proposal reach does not
change ordinary reset ranges. A regression verifies that proposal tuning retains
existing cached tensors while physics/validation changes reject incompatible
progress. Progress migration preserves an untouched backup and diagnostic sources.

Final bank: 4,080 snapshots, 816 per cached stage, 51 plates, nine bins, 102 pairs,
two arms, four unique starts per pair/arm/stage group. All 728 pre-fix validated
sequences remain bit-identical. Independent validation restored every held
placement successfully and passed 804/816 release probes (98.53%), with a positive
probe for every pair. The full 4,096-env smoke completed 20 optimizer updates with
finite value/surrogate losses 0.29857/-0.003922, changed the cloud encoder and
verified selective reset. Peak process GPU memory was 12,631 MiB; Torch peak
allocation was 3.785 GB. Startup plus smoke took 295.6 seconds. Artifacts:
`preparation_logs/20261021/201833/{bank_integrity,readiness_smoke_4096,status}.json`
beside the completed reset bank. Full RL training has not been started.

## Launch readiness — 2026-10-21

**Passed: 72 regression tests, bank preparation/physical validation, 4,096-env
PPO debug, periodic evaluation, full MP4 decoding and W&B scalar-record checks.**
The full training run has not been launched. The exact requested command uses
the updated `config/train.yaml` and requires no further bank preparation.

The new `reset_bank_transport_vertical.pt` contains **480 finite states**:
five families, three shapes, 32 distinct states per group. A first preparation
attempt was rejected after an independent probe found one grasp with 23 mm drift
against the unchanged 18 mm limit. That attempt and its diagnostics are archived
under `preparation_logs/20261021/110459/rejected_bank_attempt_001/` beside the bank.
The generator now restores each held candidate in two different slots, mapping
the validity mask back to its original candidate. The new bank excludes that
grasp, passes pre-lift restoration/lift tests, and the independent placement
release/withdrawal probe succeeds **96/96** across all three shapes.

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/debug_alphanist_five_stage_readiness/20261021/111225/
```

- Exactly **100 actual optimizer updates**, 1,048,576 transitions, 8,394 completed
  training episodes and 1,487 verifier successes from curriculum starts. This is
  a correctness check; it does not establish ordinary-start task convergence.
- Both independent point-cloud encoders changed between checkpoints 50 and 100;
  actor and critic tensors/losses stayed finite. Final Gaussian std is
  0.49743–0.49916. All 480 reset entries were seen. The sampler saves offset
  0.05 and balanced mixture 0.2 with its five-family history.
- Periodic evaluation ran with the 4,096-training-env scene still loaded: 48
  balanced-bank plus 48 fresh ordinary episodes, and five explicit stage videos.
  The metric pass reports 8/96 successes after this short random-initialized run.
- Every MP4 passed full FFmpeg decode, H.264/yuv420p and exact terminal frame-count
  checks. Placement succeeded at 80 controls/frames (3.2 seconds); the other four
  videos ended at the debug timeout of 125 controls (five seconds).
- The actual offline W&B datastore contains eight loss rows and one evaluation
  row, optimizer count 100, all five family probabilities, and no video records
  or MP4s. Existing credentials authenticated and accessed the configured
  `stanford-qianzhong/mvp_dish_rl` project without login or synchronization.
- Full training remains unstarted. All workers exited; GPU usage returned to
  20 MiB. No CUDA OOM or contact/patch-buffer overflow was reported.

Evaluation artifacts:

```text
/nfs_us/david_chen/yamlab_output/mvp_dish/rl/delivery_single_dish/alphanist/20261021/111225/evaluations/update_000000100/
```

Evidence is in the debug run's `training_validation.json`, `wandb_validation.json`
and the evaluation folder's `video_decode_validation.json`. Debug-only settings
were outside the repo in `/tmp/alphanist_five_stage_readiness_20261021_110636/request.yaml`.
The production YAML retains **4,096 envs, 30-second episodes, 100k optimizer
updates, 10k checkpoint retention, 5k evaluations and online W&B**, with video
uploads disabled. Its SHA256 is
`e512101056b63c1619cda3ee16cd3e832b88af8422c4d64b2006ff37541d05ce`.

## Five-stage next-run development — 2026-10-20

**Code developed only. No tests, simulator, bank generation, training or
evaluation were executed for this revision, at the user's request.** Earlier
passing-test counts below refer to their earlier revisions.

- Fixed containment geometry: cache all visual/collision mesh vertices in the
  rigid-body frame, including nested transforms and scale; retain their convex
  hull and transform it in bounded GPU batches. A hull preserves directional
  extrema, avoiding empty corners of the rotated catalog box. The 1 cm margin,
  support, release, orientation and stability requirements remain in force.
- Added `transport_vertical` (closed grasp still on the table), and renamed the
  existing lifted family to `transport_horizontal`. The generator validates
  tabletop stability, restores the pre-lift snapshot, and requires a successful
  fresh lift/hold probe before publishing its bundle. Family IDs come from bank
  metadata, preserving old four-stage banks and evaluation aliases.
- The new main bank target is `reset_bank_transport_vertical.pt`, with 480
  states requested. The debug bank also has a new path. Neither was generated;
  training reports a missing bank before simulator startup. Old banks are kept.
- SGS retains the approved success offset 0.05 and 20% balanced component,
  guaranteeing at least 4% per family with five families. PPO counters, W&B
  names, LR milestones and sampler groups support all five family IDs.
- Periodic metric budget remains 48 balanced-bank plus 48 ordinary trajectories
  every 5k optimizer steps. The LR milestone minimum is nine episodes to match
  the five-family balanced budget. Five explicit stage videos use reproducibly
  varying seeds; metric starts retain fixed seeds. Video uploads remain off.
- Added regression tests for the diagnosed deep-dish pose and real USD mesh
  (when available), nested USD transforms/hidden collision meshes, exact hull
  extrema and batching, five-stage bank round trips/missing-stage rejection,
  legacy transport aliases, sampling floors, LR resume and PPO metric indexing.
  These tests have not been executed.

## Next-run SGS success offset — 2026-10-20

`curriculum.success_offset: 0.05` is now active in `train.yaml`. The kernel is
`floor + sqrt((p + success_offset) * (1-p))`, retaining the existing 20% balanced
mixture. Setting the offset to zero recovers AlphaNIST Eq. 4. The environment
passes the setting to the sampler, startup prints it, and sampler checkpoints
store it. Legacy configs/checkpoints default to zero so existing evaluation
requests and resumes retain the original kernel. A fresh run uses the new offset;
the existing reset bank can be reused.

The CPU suite has **52 passing tests**, covering zero-success priority, retained
balanced sampling, original-kernel behavior, sampler sequence/offset restoration,
legacy checkpoints and invalid offset values. A read-only CPU audit of the 60k
checkpoint reproduces its original sampling probabilities with offset zero.
No active training process, launch snapshot, checkpoint or bank was changed.

## Next-run family videos and sampling audit — 2026-10-20

`train.yaml` now selects four explicit video starts via
`evaluation.periodic.video_distributions`: placement, transport, near-grasp,
and a fresh ordinary full-task start. Videos are labeled by distribution in
their paths. The 96-episode metric budget and sampler are unchanged. Legacy
video requests retain their distribution seeds and reset plans, including
balanced-bank seed 101009 selecting entry 44 in the production bank. No active
run config, checkpoint or process was modified; verification used CPU only.
The CPU suite has **45 passing tests**, including explicit family selection,
shape coverage, family-labeled videos and legacy launcher compatibility.

Read-only inspection of `20261020/125515/checkpoint_000030000.pt` confirms that
sampler history sums match their stored Boolean rings, all entries have 100
recorded outcomes, and probabilities sum to one. The 384-entry bank contains
96 entries per family. At 30k:

| Family | Successes / stored outcomes | Mixed-outcome entries | Sampling probability |
|---|---:|---:|---:|
| Placement | 9596 / 9600 | 1 (96% success) | 31.01% |
| Transport | 9596 / 9600 | 4 (99% success each) | 56.57% |
| Near grasp | 0 / 9600 | 0 | 6.21% |
| Ordinary | 0 / 9600 | 0 | 6.21% |

The five mixed entries receive 75.47% of all reset probability, equivalent
to an effective entry count of 7.94 out of 384. Per-entry SGS weights are
`0.0001 + sqrt(p*(1-p))`; a 99%-successful entry has approximately 996 times
the weight of a 0%- or 100%-successful entry. A finite 100-episode ring lets
rare failures enter and expire, causing sharp probability changes near
saturation. If every entry reaches exactly 0% or 100%, weights become equal;
another rare failure immediately concentrates sampling again.

Between 20k and 30k, placement probability ranged 5.57–81.08%, transport
6.31–83.30%, and near-grasp 5.02–25.00%. Through 30k, near-grasp completed
36,531 training episodes with one success; ordinary completed 36,676 with
none. Thus near-grasp is receiving the 20% balanced mixture's approximate
5%-per-family minimum, with little positive signal for SGS to emphasize.
Sampling probability describes resets, not the fraction of simulation steps;
long failing episodes can still consume substantial interaction time.

The remaining curriculum gap is between an open gripper beside the dish and
an already-grasped, lifted transport start. More intermediate physically valid
held/pre-lift starts, followed by less concentrated sampling, are candidates
for the next run; this audit does not change curriculum behavior.

## Complete evaluation output folders — 2026-10-20

All evaluation artifacts now use `evaluation.output_root`, defaulting to
`/nfs_us/david_chen/yamlab_output/mvp_dish/rl`, under
`<task>/<algorithm_name>/<run_date>/<run_time>/evaluations/`. The configured
algorithm folder is `alphanist`. Periodic, final and manual evaluations keep
configs, resolved configs, worker logs, reports and MP4s together. Periodic
summaries and `evaluation_metrics.jsonl` also live under this root. Terminal
output reports the complete folder, and W&B retains `latest_evaluation_output`.

The CPU suite has **37 passing tests**, including camera-free output routing,
manual/final and periodic launcher artifacts, old-checkpoint defaults, and
independent episode termination. A normal CLI evaluation of the retained 10k
checkpoint produced a complete folder at:

```text
/nfs_us/david_chen/yamlab_output/mvp_dish/rl/delivery_single_dish/alphanist/20261020/023857/evaluations/20261020/124958/
  config.yaml
  resolved_config.yaml
  evaluation.log
  results.json
  balanced_bank/trajectory_0000.mp4
```

The episode passed all five verifier checks and stopped after 55 controls
(2.2 seconds). Its H.264/yuv420p MP4 contains exactly 55 frames and passes full
FFmpeg decode. No training or W&B synchronization was launched for this check.

## Terminal recording validation — 2026-10-20

The evaluator stops each recording on success or another terminal signal,
explicitly latches finished slots, skips their subsequent policy inference,
and ends the wave once all requested episodes finish. It verifies that MP4 frame
count matches the recorded terminal control count. Reports now include terminal
reason, simulated seconds and frame count. The existing success verifier still
requires stability, support, release, containment and orientation.

The CPU suite has **32 passing tests**, including different completion times
within one batch, success without a simultaneous done flag, camera-free early
exit, no inference or extra frames after completion, and periodic/manual video
path routing.

A normal CLI evaluation of the retained 10k actor used the original 30-second
horizon and genuinely succeeded after 55 control steps (2.2 seconds). The
top-camera H.264/yuv420p MP4 contains exactly 55 frames, passes full FFmpeg decode,
and was saved at this earlier video-only path (superseded by the layout above):

```text
/nfs_us/david_chen/yamlab_output/delivery_single_dish/alphanist_pointcloud_sgs/20261020/023857/evaluations/20261020/124121/balanced_bank/trajectory_0000.mp4
```

The old 65k placement video already stopped at 59 steps. The old 70k placement
video timed out because its orientation check failed despite the other checks
passing; the new terminal reason and checks make this distinction explicit.

## Default-launch configuration regression — 2026-10-20

The run `alphanist_pointcloud_sgs/20261020/023857` reproduced the original
unbounded-noise settings because the normal launch used `train.yaml`, while
the fixes were kept in a separate configuration. Its saved config has initial
LR 0.0003, KL adaptation, entropy coefficient 0.005, no action mean/std bounds,
and no balanced sampling mixture. At update 70,200, LR is 0.01 and mean action
std is 1.69e9. Its 14 evaluations and 28 MP4s were produced successfully.

The corrected defaults and all training tuning now live directly in `train.yaml`.
The default CLI path is regression-tested against the current settings, and
startup prints the resolved settings before simulation.
The suite has **27 passing tests**.

A six-env, 20-optimizer-step run inherited the corrected defaults through the
debug config, with W&B disabled and no extra end evaluation:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/debug_alphanist_default_config/20261020/112327/
```

Its saved checkpoint confirms cosine peak LR 0.0001, applied final LR
0.00009999987, action std 0.49920–0.50068, saturation zero, finite actor/critic
weights and sampling mixture 0.2. These checks establish that the requested
settings are active; 20 updates do not establish task convergence. The detailed
checks are in that run's `training_validation.json`.

## Lighter evaluation and top-camera videos — 2026-10-20

Periodic defaults are now 48 balanced-bank and 48 ordinary episodes, each run in
one 48-environment camera-free wave. The separate current-mixture pass is
optional because training already logs its success rate. Each family has 12
balanced episodes; the next-run LR restart minimum was reduced to 12 accordingly.
Two illustrative top-camera videos are recorded. Wrist cameras are disabled in
the AlphaNIST scene before creation, including final and manual evaluations.

A standalone evaluation of the existing 20-update debug actor produced two
640x480 H.264/yuv420p MP4s, each 125 frames at 25 fps:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/debug_alphanist_periodic/20261020/014626/evaluations/20261020/023634/
```

Both videos passed complete FFmpeg decoding. The CPU suite has 26 passing tests,
including a check that the reduced evaluation budget can still trigger the
configured curriculum LR restart. This validation performed no training updates.

## Curriculum cosine schedule — 2026-10-20

The next-run preset now peaks at 0.0001 and uses cosine decay to 0.00001 over
25,000 actual optimizer steps per cycle. A harder family's confirmed progress
in balanced evaluation can restart the cycle; sampler draws do not restart it.
The former KL-adaptive schedule is disabled for this preset.

The CPU suite has **25 passing tests**, including real PPO optimizer-step LR
checks, floor holding, repeated/failed-evidence handling, monotonic curriculum
restarts, saved pending confirmations, and checkpoint resume without accidental
LR revival. A retained checkpoint at an evaluation boundary is verified to
contain the post-evaluation restart state. This change did not launch another
simulator training run.

## Periodic evaluation and stabilization — 2026-10-20

The first full run was stopped at the user's request. Its last logged optimizer
count is 60,880; the last retained checkpoint is 60,000. The new changes were
checked with a separate short run, with W&B disabled:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/debug_alphanist_periodic/20261020/014626/
```

- Six training environments, five-second episodes, 20 actual optimizer steps,
  one rollout and 192 transitions; this is a correctness check, not convergence.
- The proposed next-run bounds and sampler mixture were enabled. Final Gaussian
  spread was 0.49948–0.50054; actor and critic weights were finite. Actual learning
  rate remained below the 0.0003 cap (the adaptive schedule ended at 0.00001).
- Periodic evaluation fired at update 20, using a temporary checkpoint while
  training retained its scene. It completed 12 trajectories per distribution
  for curriculum, balanced-bank, and ordinary starts. Balanced-bank success was
  1/12, entirely placement; curriculum and ordinary success were zero.
- A separate camera worker produced three 1920×480 H.264/yuv420p MP4s, 125 frames
  each at 25 fps. All passed full FFmpeg decoding with error detection enabled.
- The temporary snapshot was removed. Final training artifacts and evaluation
  results/logs/configs remain under the run directory; all GPU workers exited.
- CPU regression checks cover constrained noise under repeated entropy updates,
  an actual LR cap on each optimizer step, guaranteed family sampling mass with
  unequal bank sizes, sampler resume, exact periodic optimizer-step boundaries,
  W&B evaluation axes/zero success metrics, checkpoint retention, and balanced
  evaluation reset coverage. The suite has 19 passing tests.

The production bank was audited without changing its states. The audit and XY
scatter plot are saved beside it as `reset_bank.coverage.json` and
`reset_bank.coverage.png`. They show a gap between post-lift and above-bin
states; the generator has not yet been expanded to fill it. Periodic balanced
evaluation reuses the training bank and does not establish held-out reset
generalization. The 4,096-training-env plus periodic-worker combination has not
been benchmarked in this short six-env validation.

These initial small correctness runs deferred maximum parallelism at the user's
request. Subsequent capacity measurements are in [PARALLELISM.md](PARALLELISM.md).
The results below are not convergence experiments. W&B remained disabled.

## Final integrated run

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/debug_alphanist_pointcloud_sgs/20261019/163846/
```

- Six environments; one task-active dish per slot across three shapes.
- Trainable 864-point XYZ encoder; separate actor and one critic with identical
  observation inputs; one seven-dimensional action at 25 Hz.
- Exactly **100 actual PPO optimizer updates**, eight fresh rollouts and 1,536
  environment transitions. No BC, VLA inference, SigLIP or pretrained weights.
- Actor and critic weights/losses remained finite; actor normalization observed
  exactly 1,536 samples.
- SGS recorded 13 completed episodes and **four terminal verifier successes**,
  all from placement starts: three for `speckled_cream_plate` and one for
  `blue_ornate_saucer`. This confirms positive task signals exist in the shared
  curriculum; it does not demonstrate ordinary-start grasping or transport.
- Retained checkpoints at optimizer updates 50 and 100, plus `final.pt` and
  actor export `policy.pt`. Saved resolved config, bank digest, sampler state,
  optimizer/normalizer/random-generator state, JSONL losses, and validation logs.
- `training_validation.json` contains the counter/finite-weight checks.

## Reset bank and physical probes

```text
/nfs_us/david_chen/real2sim2real_data/alphanist_reset_bank/delivery_single_dish/debug_reset_bank.pt
```

This is a **small debug bank of 12 states**: placement, transport, near-grasp,
and ordinary for each of three shapes. It is not the larger training bank;
the main config requests 32 states per family and shape.

Contact-only IK produced actual grasps. Both transport and placement states
were restored and checked for holding under full object gravity before the
bank was published. The independent three-environment validation restored
all three near-goal grasps, opened the fingers, withdrew, and checked the final
outcome after the stability dwell:

| Shape | Final verifier after simple release probe |
|---|---|
| speckled_cream_plate | Pass |
| blue_ornate_saucer | Pass |
| cream_deep_dish | Containment does not pass |

The deep dish passes release, support, stability, and functional orientation.
Its rotated conservative bounding box needs further alignment for this bin;
it has not been labeled solved. The verifier and reward were not relaxed.
Per-shape telemetry is saved beside the bank in `.validation.json`.

Inactive variants are parked on the floor outside the workspace. A tested
disable-simulation optimization did not preserve correct collection-state
mappings and was removed. The final two-environment smoke run verifies that
inactive actors remain outside the workspace and a partial reset leaves other
slots' robot/object states exactly unchanged. It also executes 20 real PPO
updates and confirms the cloud encoder changes.

## Automatic evaluation and videos

```text
<run>/evaluations/20261019/163912/
```

- Actor-only evaluation from ordinary tabletop starts: **0/4 successes** after
  this short debug run.
- Four MP4s, each containing 125 frames at 25 fps, three views composed into
  1920×480 pixels, H.264 and yuv420p with faststart.
- All four recordings passed frame-count/codec checks and a complete FFmpeg
  decode with `-xerror`. A rendered frame was visually inspected as well.
- No training-rollout videos or replay data were saved.

## Automated checks

- **Six new tests pass:** both encoders receive PPO gradients, independent model
  parameters, SGS frontier weights and repeated-entry rolling histories,
  sampler RNG resume, incomplete-bank rejection, combined terminal criteria and
  dwell, exact optimizer budgets, checkpoint intervals and resume counters.
- Python compilation passed for every new module and the entry point.
- A broader run produced **28 passed, one failed** across the new and existing
  policy tests. The existing failure is
  `test_eval_vla_microbatch_is_opt_in`: the current `eval_vla.parse_args` does not
  raise `SystemExit` for `--microbatch-size -1`. This was reproduced independently
  with the vendored policy directory on `PYTHONPATH`. Existing VLA code and its
  separate workspace edits were left unchanged.

The initial development run at `20261019/162749` remains available; the final
integrated validation above uses the completed floor-parking implementation.
