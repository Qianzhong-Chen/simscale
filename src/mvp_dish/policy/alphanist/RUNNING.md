# Next-run changes — 2026-10-21

**Status: ready to launch; 95 CPU checks and 4,096-environment GPU smoke passed.** The reduced
multi-asset bank is complete: 4,080 snapshots, all 204 pair/arm quotas filled.
Independent validation passed 804/816 release probes with every restored grasp
stable and every pair having a positive probe. The 4,096-env smoke passed 20
optimizer updates, finite losses, changed encoder weights and partial resets.
Peak process GPU memory: 12,631 MiB. Startup plus smoke took 295.6 seconds.
Previous runs/banks are preserved; no new full RL training has started.

The tuning file remains `config/train.yaml`. New defaults:

- Six stages: placement, horizontal transport, vertical transport, near-grasp,
  `reach` (arm extended in the air), ordinary.
- `env.assets_assignment` points to
  `config/assets_assignment/alphanist_all_plates_bins_reach.json`.
- All 51 plate/dish types and nine bins; 102 coverage-balanced pairs (356 compatible
  pairs held out). Bowls/cups/mugs
  are excluded. One plate and one bin are instantiated per environment.
- Randomized plate/bin positions with non-overlap and arm-distance checks;
  nearest pickup arm selected per episode. The shared seven-action model keeps
  its prior observation dimensions.
- Conditioned SGS within each fixed pair, offset 0.05 and 20% balanced sampling.
- Success history pooled by plate/stage, refined toward pair/stage after 32 outcomes.
- Ordinary starts randomized procedurally at each reset, with sampling identities
  but no cached simulator states.
- Numeric literals such as `100_000`, `1e-4`, `1e-5` in the YAML (older `1*10^5` form still loads).
- Separate v2 bank target `reset_bank_all_plates_bins_reach_coverage.pt`: 4,080 states
  with four grasp sequences per pair/arm. Preparation resumes from saved progress.
- Eight metric episodes per stage, six stage videos, local MP4s and W&B scalars.
- Optional `training.init_checkpoint` loads weights/normalizers with fresh
  optimizer/curriculum. It is currently unset.

All **95 CPU tests and the full-batch runtime check passed**. The normal command
uses the completed bank directly. `training.init_checkpoint` is currently null,
so this starts a fresh policy unless a weights checkpoint is explicitly selected.
See the first section of `README.md` for preparation and initialization commands.

### Transport preparation correction

The initial generator stalled on a small set of plate/arm groups. Targeted
physics checks found that the low carry path often grasped/lifted successfully
but failed to reach a valid held pose above the bin. At fixed sampled layouts,
raising clearance from 0.055 to 0.13 m passed all checks in 15/22 starts, versus
0/22 for the lower path. Preparation now uses the higher path, a clearance lift,
0.42 m bank-layout reach and mixed pad-height proposals. Verifier, gravity and
stability/restore checks are unchanged. Existing proofs were backed up and
retained; the migration report and diagnostics live beside preparation logs.
Focused resume completed the last seven grasp sequences in one 204-env wave.
Integrity checks confirm all 728 pre-fix validated sequences remain bit-identical
and every cached group has four unique states (rounded to 0.1 mm).

## Previous five-stage launch validation

**Status: ready to launch. Preparation and debug validation passed; full training has not started.**

The normal entry point now uses the stabilized defaults directly:

```bash
/home/david_chen/miniforge3/envs/yam_lab/bin/python -u \
  src/mvp_dish/policy/train_alphanist.py \
  --config src/mvp_dish/policy/alphanist/config/train.yaml
```

`config/train.yaml` is the tuning source. It uses peak LR 0.0001 with curriculum-restarted cosine decay,
bounded action std 0.1–1.0, Gaussian mean limit 2.0, entropy coefficient zero,
and 20% balanced sampling. New runs use `curriculum.success_offset: 0.05` in
`floor + sqrt((p + success_offset) * (1-p))` to give zero-success starts priority.
Containment uses the exact mesh footprint with the existing 1 cm margin,
fixing the confirmed rotated-box false negative for the deep dish.
Startup prints the resolved settings, sampler offset, stage names, bank and eval budget.
Start a fresh run rather than resuming a checkpoint whose noise has diverged.

The next run has five reset families: placement, `transport_horizontal`,
`transport_vertical`, near-grasp and ordinary. The new vertical stage begins
with the dish grasped on the table. Its generator requires restoration followed
by a successful lift/hold probe. The 20% balanced component now guarantees
at least 4% of resets per family. The prepared bank has 480 states (32 per
family/shape), at:

```text
/nfs_us/david_chen/real2sim2real_data/alphanist_reset_bank/delivery_single_dish/reset_bank_transport_vertical.pt
```

The bank is generated and validated. Each held candidate must survive restoration
in two different slots; the vertical stage must also pass a fresh lift/hold probe.
The independent placement release/withdrawal probe passed **96/96**, including
all three shapes. Each stage/shape group has 32 distinct cached states. The old
384-state bank is preserved.

All **72 regression tests passed**. A separate debug run completed exactly
**100 optimizer updates at 4,096 environments**, with finite actor/critic weights,
updates to both point-cloud encoders and final action std 0.49743–0.49916.
All 480 bank entries were sampled. Periodic evaluation ran while the training
scene remained loaded: 96 metric episodes and five top-camera MP4s. All MP4s
passed complete FFmpeg decoding; the successful placement stopped at 80 controls
(3.2 seconds). All workers exited and released GPU memory.

Debug overrides were in a temporary request, not `train.yaml`. Production retains
30-second episodes, 100,000 updates, 10k checkpoint retention, 5k evaluations and
online W&B. Debug used five-second episodes, 100 updates and offline W&B; actual
scalar history was checked for loss/evaluation/five-stage metrics and zero video
entries. Existing W&B credentials can access `stanford-qianzhong/mvp_dish_rl`.

Debug evidence:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/debug_alphanist_five_stage_readiness/20261021/111225/training_validation.json
/nfs_us/david_chen/yamlab_output/mvp_dish/rl/delivery_single_dish/alphanist/20261021/111225/evaluations/update_000000100/
```

Periodic evaluation remains every 5,000 optimizer updates, with 48 balanced-bank
and 48 fresh ordinary episodes. It records five top-camera videos, one per stage.
Video seeds vary with update count; metric seeds stay fixed. All artifacts go
under `/nfs_us/david_chen/yamlab_output/mvp_dish/rl/<task>/alphanist/`.
W&B receives scalar metrics; video uploads remain disabled.

## Historical run with diverged exploration noise

The run at `20261020/023857` used the former base settings instead of the fixes
previously kept only in a separate configuration. Its last logged update is 70,200; the
last retained checkpoint is 70,000. This configuration split has been removed.
There are 14 completed evaluations at 5k intervals through 70k, each with 96
metric episodes and two top-camera videos. Latest artifacts:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/alphanist_pointcloud_sgs/20261020/023857/evaluations/update_000070000/
```

In W&B, look under `eval/success_rate/` and `eval/episodes/`. Evaluation video
uploads are disabled in `train.yaml`; MP4s remain in the local evaluation folder.
Metric episodes are camera-free; the two videos are separate illustrative
rollouts. The 70k evaluation has 2/48 balanced successes and 0/48 ordinary
successes; all successful balanced episodes are placement starts.

## Historical initial full RL run — 2026-10-19

**Status: stopped at the user's request after 80 logged optimizer updates.**
Training and its supervisor have exited, and GPU memory is released. Await
explicit confirmation after config and W&B review before restarting. No policy
checkpoint was saved: the first periodic save is at 10,000 updates.

Config: `config/train.yaml`. The immutable launch snapshot and resolved run
config are saved in the run directory:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/alphanist_pointcloud_sgs/20261019/170840/
```

This is the first full AlphaNIST-style PPO/SGS run, with randomly initialized,
independent point-cloud actor and critic. No VLA, SigLIP, or BC warmup is used.
Training is camera-free. Four-environment actor-only evaluation with MP4s runs
after the training worker exits.

| Parameter | Value |
|---|---:|
| Parallel environments | 4,096 |
| Rollout controls per environment | 32 |
| Transitions per rollout | 131,072 |
| PPO epochs / minibatches | 5 / 4 |
| Transitions per minibatch | 32,768 |
| Actual optimizer updates per rollout | 20 |
| Budget, actual optimizer updates | 100,000 |
| Checkpoint interval, optimizer updates | 10,000 |
| Learning rate | 0.0003, adaptive to KL target 0.01 |
| Discount / GAE lambda | 0.999 / 0.99 |
| Clip / entropy / value coefficient | 0.2 / 0.005 / 1.0 |
| Gradient clip / initial action std | 1.0 / 0.5 |

## Historical four-stage reset-bank preparation

The production bank contains 384 full simulator reset states: 32 independently
sampled grasp sequences per shape, each providing placement, transport,
near-grasp, and ordinary starts, across the three configured dish geometries.
It was generated using 192 parallel environments and no policy training.
Held transport and placement states were restored and checked under gravity
before inclusion. Both preparation and the independent release probe passed.

```text
/nfs_us/david_chen/real2sim2real_data/alphanist_reset_bank/delivery_single_dish/reset_bank.pt
```

The independent probe tested all 96 placement states: 62 passed the final
verifier after opening and withdrawing. At least one success was observed for
the speckled cream plate and blue ornate saucer. The deep dish failed the former
box-based containment check. Subsequent mesh auditing confirmed that this check
can reject valid placements; the next-run mesh footprint fixes that geometry
error while retaining the containment margin.
Probe results are bootstrap validation, not learned-policy success rates.

## Monitoring

```bash
tail -f /nfs_us/david_chen/rl_ckpt/delivery_single_dish/alphanist_pointcloud_sgs/20261019/170840/train.log
```

`launch.json` records the supervisor process and exact command. `wandb.json`
records the live dashboard URL after initialization. `metrics.jsonl` records
losses, timing, family outcomes and SGS allocation on every PPO iteration.
Periodic checkpoints, the final checkpoint and actor export stay on NFS.

Seven core tests passed before launch, including W&B metric contents,
optimizer-update chart axes and checkpoint-based W&B resume identity.
