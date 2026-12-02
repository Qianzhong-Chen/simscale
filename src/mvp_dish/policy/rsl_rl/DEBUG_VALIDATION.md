# Debug validation

This document records the historical QC-FQL runs. The current default is PPO;
see [PPO_DEBUG_VALIDATION.md](PPO_DEBUG_VALIDATION.md) for the new training results.

Validated on 2026-10-18 in `yam_lab` using the local batched VLA server, actual
fine-tuned SigLIP checkpoint, RTX 5090, and four Isaac environments.

## Corrected policy-update budget

Artifacts:
`/nfs_us/david_chen/rl_ckpt/delivery_variable_dish/debug_siglip_qcfql_chunk50/20261018/211410/`

- Resumed the saved BC-complete checkpoint: 16 VLA trajectories and 100 BC updates
  were already complete. No VLA collection or BC updates were repeated.
- Completed exactly **1,000 online policy optimizer updates**, each paired with
  a five-critic update and target update. All 1,000 consecutive update records
  were checked in `metrics.jsonl`. Actor and critic losses remained finite.
- Collected 100 online chunks and 5,000 control steps. These are independent
  interaction counts, not the training budget. Debug uses ten updates per new
  chunk; the longer-run config uses one. RL replay started empty after BC.
- Checked that `step_0000000500.pt` contains exactly 500 completed policy updates
  (2,600 controls) and `step_0000001000.pt` contains exactly 1,000 updates (5,000
  controls). `final.pt` and the compact `policy.pt` were also saved.
- The tracking coefficient was driven by policy updates and reached zero at
  update 1,000. W&B stayed disabled; no replay data or replay video was exported.
- Automatic actor-only evaluation completed four five-second episodes, with
  **0/4 successes**. All four `episode_XXXX/video.mp4` files were verified with
  `ffprobe` (51 frames each). This is a debugging run, not evidence of learning
  effectiveness.
- Automatic evaluation artifacts are in `evaluations/20261018/211609/` under
  this run. A separate manual CLI evaluation, invoked without `--video`, also
  exited successfully and generated an MP4 in `evaluations/20261018/211646/`.
  Both entry points now record MP4s by default.
- Eight CPU tests pass. They cover early completion masks, exact update budgets
  and checkpoint intervals (including within one update batch), update-based
  annealing, action/next-state causality, conservative targets, terminal masks,
  checkpoint/resume, date/time paths, actor-only exports and disabled W&B.

## Video playback correction

The initial MP4V files decoded with FFmpeg, but Chrome did not support their
codec. All six saved recordings were converted in place to H.264/yuv420p with
fast-start MP4 headers. Chrome then played a repaired file with no media error
and readyState 4. The original files are backed up outside the run tree at
`/tmp/yamlab_rl_mp4_originals_j3fuc0x2/`.

The evaluation writer now captures to a hidden temporary recording and publishes
`video.mp4` atomically only after conversion, matching frame counts, and full
decode verification. A new one-second simulator evaluation completed through
this path in `evaluations/20261018/212514/`. Ten tests now pass, including real
H.264 decoding/fast-start checks and preservation of the source on encode failure.

The full run began before the final path/video-default changes were made. Its
completed outputs were moved into the requested date/time layout without
changing historical log entries. Evaluation configs record the effective video
setting. New processes use this layout directly.

## Original smoke run

Artifacts:
`/nfs_us/david_chen/rl_ckpt/delivery_variable_dish/debug_siglip_qcfql_chunk50/20261018/205103/`

The first run incorrectly used a 1,000-environment-control budget. It performed
only **20 actual RL policy updates**, and did not satisfy the requested training
budget. Its historical logs/checkpoints retain those original units.

That run collected exactly 16 five-second VLA trajectories, split 48 usable
chunks into 42 training / 6 validation chunks, and completed 100 BC updates.
Collection took 88.8 seconds excluding initialization; the logged BC update
interval took 4.64 seconds. Sampled validation action MSE changed from 0.1531 to
0.0687. The corrected run reused this BC checkpoint.

The first automatic evaluation was originally placed in singular `evaluation/`.
It is now preserved at `evaluations/20261018/205331/`. The old manual checks also
share `evaluations/`, with separate date/time directories. Evaluations that did
not originally record images cannot have their original videos reconstructed.

The initial simulator run exposed an Isaac shutdown hang after saving results.
The CLI exit path was fixed and checked by standalone evaluation and a simulator
resume check, now stored at `debug_resume_check/20261018/205553/` in the task root.

No files under `vla/` or `eval_vla.py` were changed. Existing archived robot USDs
are referenced read only. Asset/background selection stays fixed per simulator
slot; later trajectories resample object and bin poses.
