# VLA warmup cache validation — 2026-10-19

## Dataset

```
/nfs_us/david_chen/real2sim2real_data/vla_warmup_cache/delivery_variable_dish/delivery_variable_dish_full_30k_10000/20261019/001542
```

- 128 complete trajectories; 108,594 executed controls; 14 verifier successes.
  Both successful and timed-out trajectories are retained, matching live BC.
- Three calibrated 640x480 RGB views, densely rendered at the 30 Hz control rate.
- 384 H.264/yuv420p MP4s at 30 fps, plus native LeRobot v2.0 Parquet/metadata/stats.
- Video payload: 1,697,013,070 bytes; total dataset approximately 1.7 GiB.
- Each observation precedes its paired desired action. Finished slots have no
  subsequent rows; only the last row of each episode has `next.done=true`.
- `chunk_index` and `chunk_step` preserve 50-action inference boundaries.
- Config, scenes, checkpoint identity, collection log and outcomes are in `meta/`.

Collection tried 64 environments first; the first inference exhausted GPU memory.
Batch 48 initially hit an unstable sampled reset, then exhausted memory after
13.33 simulated seconds in a retry. Collection adds bounded reset retries without
changing the normal training reset default. Batch 32 completed all four waves.
No microbatch cap was used: requests contained every active trajectory and the
server performed one model call of that size. The collection config now defaults
to the successful batch of 32. Failed unpublished attempts were removed; their
outcomes are recorded in `meta/collection_attempts.json`.

## Checks

- Validated every episode table: lengths, finite 14-D state/actions, timestamps,
  contiguous frame/chunk indices, and no post-terminal rows.
- Checked all 384 video headers against episode lengths, codec, resolution and fps.
- Fully decoded all three views in episodes 0, 64 and 127 (nine videos).
- `meta/validation.json` records these checks.
- Loaded two cached trajectories through LeRobot and the actual frozen SigLIP,
  yielding 18 train and 18 validation chunks. One real BC update completed with
  loss `0.1734286249`; gradients were finite. The actor changed; encoder parameters
  stayed frozen and the critics received no gradients. There were zero simulation
  calls, VLA calls, and PPO optimizer updates.
- `meta/bc_load_validation.json` records the BC test.
- Full policy test suite: **23 passed**. After bounding cached BC allocations to
  the actual chunk count, all **7 cache tests** passed again. Coverage includes
  LeRobot v2.1 input, post-terminal rows, independent early termination, partial
  waves, cached/live warmup, reset retries and opt-in microbatching.
- `git diff --check` passed.

## Evaluator integration

`eval_vla.py` uses a copied runner outside `vla/`. No existing source file under
`vla/` was edited for this change. The policy server's adaptive batching remains
the default; only an explicit `--microbatch-size` caps client requests.

A real two-environment, one-second dense evaluation with `--microbatch-size 1`
completed with batch plan `microbatches=[1,1]`, `model_batch_sizes=[1,1]` and two
finalized videos. Output:

```
/nfs_us/david_chen/yamlab_output/mvp_dish/vla/20261019/004254/
```

The policy server started for collection was stopped after validation. W&B was
never started. No online PPO training or PPO rollout recording was performed.

## Reuse

Set `warmup.cache.load` to the dataset directory and `warmup.trajectories` to 128
(or a smaller requested subset). The configured BC optimizer budget runs first,
then the existing fresh-rollout PPO pipeline starts. The online tracking reward
still requires the frozen VLA server.
