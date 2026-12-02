# PPO debug validation

Validated on 2026-10-18 in `yam_lab`, RTX 5090, with the real fine-tuned SigLIP
checkpoint, Isaac simulation and the running batched VLA reference server.

## Implementation

The default entrypoint is PPO: `VisualMotorPPOModel`, `DishPPORunner`, and
`DishPPO`. The original vendored RSL-RL `PPO.update` is called for all actual
optimization and was verified byte-for-byte against the installed RSL-RL copy.
There is no QC/FQL, flow-matching or VLA-distillation loss during PPO training.
The VLA is frozen and used only for BC warmup and the two-part reward reference.

The Gaussian actor produces a 50x14 chunk from frozen visual features and
proprioception. PPO stores unsquashed latents and computes likelihood ratios
only over executed chunk prefixes. All five privileged V heads are trained;
their minimum supplies GAE's baseline/bootstrap. Rollouts are fresh on-policy,
with inactive slots masked out and no RL replay or target-Q networks.

## Successful debug run

Artifacts:
`/nfs_us/david_chen/rl_ckpt/delivery_variable_dish/debug_siglip_ppo_chunk50/20261018/214447/`

- Warmup collected exactly **16 complete VLA trajectories** (five-second debug
  limit) and performed **100 supervised BC updates**. The BC checkpoint is in
  `../213919/bc_complete.pt` and was reused after numerical-stability tuning;
  collection and BC were not repeated for each retry.
- Completed exactly **1,000 PPO minibatch optimizer updates**, checked against
  all 1,000 consecutive `train_step` entries. Each update also trained all five
  value heads. This is not an environment-step budget.
- Collected **26 fresh PPO rollouts**, 312 valid chunk transitions and 15,600
  active-slot control steps. Each rollout was discarded after optimization.
- Used a fixed debug learning rate of **1e-7** for the 700-dimensional joint
  Gaussian. The analytic KL guard triggered once, discarding the rest of that
  rollout's optimization and collecting fresh samples. All final-run losses
  and likelihood-ratio diagnostics remained finite.
- Training took **174.2 seconds** after loading BC, including rollout collection,
  PPO optimization and the periodic checkpoint writes. Final serialization and
  evaluation followed separately.
- Checked `step_0000000500.pt`: exactly 500 policy updates and 7,800 controls.
  Checked `step_0000001000.pt`: exactly 1,000 policy updates and 15,600 controls.
  The full `final.pt` and actor-only `policy.pt` have an explicit `ppo` tag.
- The tracking schedule reached zero, and the final PPO rollouts used task reward
  only, with no VLA inference. W&B remained disabled. No rollout/replay data or
  training videos were serialized; frozen SigLIP weights were not duplicated.
- Automatic evaluation completed **four five-second episodes, 0/4 successes**.
  This short debug run is not evidence of a useful learned policy.
- Automatic recordings are in `evaluations/20261018/214747/episode_XXXX/video.mp4`.
  All four were verified as H.264/yuv420p, with 51 decoded frames per clip.
- Standalone `eval_rl.py` loaded the PPO actor without a critic or VLA client,
  completed one additional short episode and exited with status 0. Its default
  MP4 is in `evaluations/20261018/214843/`.

## Issues found and fixed

The initial PPO attempt at `20261018/213919/` stopped after 54 updates because
repeated optimization of a tiny batch with a 700-dimensional Gaussian produced
overflowing joint likelihood ratios. RSL's adaptive learning-rate floor of 1e-5
was too high for this setup.

A pre-update analytic KL guard now stops optimization before an overly changed
policy reaches the ratio calculation. A 1e-6 trial was finite but recollected
frequently with the tiny debug minibatches; that trial was stopped explicitly
at update 97 for learning-rate tuning (`20261018/214255/run_status.json`).
Debug now uses 1e-7 with the guard enabled; the larger-run config starts at 1e-6.
These are initial settings, not tuned performance claims.

## Tests

**16 tests pass**, including:

- BC trajectory counts, whole-trajectory validation splitting, and no PPO updates
  or critic changes during BC;
- exact optimizer budgets, checkpoint/resume, and empty rollout after update;
- terminal/inactive masking, unexecuted Gaussian tails, old/new log-probability
  equality before optimization, and policy-version consistency;
- minimum-of-five GAE, duration discounting, task terminals and nonterminal
  rollout-cutoff bootstrapping (including a single valid sample);
- KL-guard rejection before overflow and fresh collection afterward;
- actor-only export/evaluation, frozen visual parameters, date/time paths,
  disabled W&B, H.264/faststart decoding and safe video finalization failures.

No files under `vla/` or `eval_vla.py` were changed.
