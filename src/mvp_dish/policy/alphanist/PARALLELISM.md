# Parallelism measurements — 2026-10-19

Selected training batch: **4,096 environments**. The default training config
uses this count and the tested larger PhysX contact-patch buffer. Debug runs
remain six environments; actor-only video evaluation uses four.

## Measured configuration

- One NVIDIA GeForce RTX 5090, 32,607 MiB usable VRAM; driver 580.65.06.
- Full workstation, both YAM arms, bin, three dish variants per slot with one
  task-active variant; inactive variants remain simulated outside the workspace.
- Camera-free training. 864 XYZ points and 30 proprioceptive inputs per slot.
- Independent point-cloud actor and critic, raw 32-control rollout storage,
  five PPO epochs and four minibatches. All models train from scratch.
- Existing 12-state debug reset bank; unchanged 30-second episode horizon,
  physics, controllers and final-success checks. This bank measures capacity,
  not training diversity or convergence.

Every successful count completed **100 actual optimizer updates**: one warmup
rollout/update iteration and four measured iterations (80 measured updates).
Throughput below includes rollout collection and PPO optimization, excluding
startup, warmup, and final reset assertions. CUDA synchronization bounds timing;
external GPU memory sampling includes allocations outside PyTorch.

| Environments | Transitions/sec including PPO | Peak GPU memory, GiB | Result |
|---:|---:|---:|---|
| 32 | 739 | 4.28 | Pass, original buffer |
| 64 | 1,443 | 4.34 | Pass, original buffer |
| 128 | 2,711 | 4.54 | Pass, original buffer |
| 256 | 4,522 | 4.84 | Pass, original buffer |
| 512 | 7,400 | 5.46 | Pass, original buffer |
| 1,024 | 9,338 | 6.85 | Pass, larger buffer |
| 2,048 | 13,109 | 9.68 | Pass, larger buffer |
| **4,096** | **17,019** | **15.52** | **Selected** |
| 8,192 | 20,234 | 28.49 | Pass, larger buffer |
| 9,216 | — | 31.28 sampled | CUDA OOM during PPO; invalid |

The initial 1,024-environment run overflowed IsaacLab's default contact-patch
buffer (163,840 entries). It was rejected despite finite PPO losses and a zero
exit code. Retesting with 2,097,152 entries passed without PhysX errors. This
larger buffer is now parameterized under `env.physx` and enabled for training.

At 4,096, the complete training workload used 15,889 MiB, leaving approximately
16.3 GiB of VRAM. Startup took 56.9 seconds. Measured collection took 28.69
seconds and PPO took 2.11 seconds over four iterations, producing 524,288
transitions and 80 measured optimizer updates (2.60 updates/sec overall).

Checks include finite observations/rewards/losses/parameters, updates to both
encoders, independent partial resets and simultaneous timeout/reset of every
slot. Successful runs had no PhysX buffer errors. The 9,216 probe failed during
PPO allocation; no higher probe was started. All benchmark workers have exited.

These are short capacity tests (6.4 simulated seconds per environment plus an
explicit full-batch timeout test). A longer run across naturally elapsed
30-second episodes was not performed before the user selected 4,096 and stopped
further probing. 8,192 is the largest successful tested count, not an exact
per-environment hardware boundary.

## Rendering

Training does not render RGB or depth. Surface points are sampled from USD
meshes once, then transformed using simulator dish/bin/link poses into the
active gripper frame on the GPU each control step. This is a privileged full
geometry observation; camera visibility, occlusion and sensor noise are absent.

Evaluation runs separately after training releases GPU resources. It renders
four environments with top and two wrist cameras, 640×480 per view, and writes
three-view 1920×480 H.264/yuv420p MP4s at 25 fps. The actor still consumes the
same geometry point clouds; RGB is for evaluation videos.

## Reproduction and artifacts

```bash
python src/mvp_dish/policy/benchmark_alphanist.py --counts 4096
```

Configs, commands, worker logs, GPU memory samples, and JSON results:

```text
/nfs_us/david_chen/rl_ckpt/delivery_single_dish/alphanist_parallel_benchmark/20261019/164933/
```

Original-buffer runs are in the root; retests and larger counts are under
`larger_patch_buffer/`. The 4,096 result is
`larger_patch_buffer/envs_04096/result.json`. Benchmarks save no policy
checkpoints, videos, rollout datasets, or W&B sessions.
