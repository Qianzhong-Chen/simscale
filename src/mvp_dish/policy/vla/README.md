# OpenPI policy in mixed-dish simulation

`scripts/` contains the active policy server, simulation runners, and shared
policy physics code. `test/` contains profiling, benchmarking, and the older
vectorized stress runner. `archive_real2sim/` contains the one-time asset
construction scripts and their generated assets. Evaluation outputs remain at
the VLA root.

## Unified VLA evaluation entry point

Start the batched OpenPI server from `~/openpi`:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_PYTHON_CLIENT_ALLOCATOR=platform uv run --no-sync \
  /home/david_chen/yamlab/src/mvp_dish/policy/vla/scripts/serve_batched_policy.py \
  --port=8111 policy:checkpoint \
  --policy.config=pi05_yam_delivery_variable_dish_full \
  --policy.dir=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
```

The server now selects the model batch size from the incoming environment
count. Eight environments use one batch of eight; sixteen use one batch of
sixteen. `--microbatch-size N` remains an optional cap for memory limits or
benchmark comparisons. When capped, the final batch is padded if needed so
its JAX shape stays the same. The evaluator checks the server's batch plan and saves it in
`summary_result.json` as `policy_batch_plan`. Restart any older server after
updating this script.

Then run the wrapper from the YAMLab root with Isaac Lab's Python:

```bash
OMNI_KIT_ACCEPT_EULA=YES \
  ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy/eval_vla.py \
  --vla-port 8111
```

Run the same wrapper without flags to step through every evaluation and reset
setting in the terminal. Each question shows its current value; Enter keeps it,
`F` keeps the rest of that group and moves to the next group, and `A` starts the
evaluation with all remaining values as shown. Choice settings show numbered
options. Providing any CLI flag skips this interactive setup.

Episode time limits are adaptive by default: each environment gets 20 seconds
per initialized object, so one, two, three, and four objects receive 20, 40, 60, and 80
seconds respectively. Use `--time-limit-per-object 15` to change the multiplier.
Use `--no-adaptive-time-limit --time-limit 30` for a fixed 30 seconds in every
environment. Episodes still stop as soon as the verifier passes. The chosen
per-episode limits are saved in `summary_init.json` and each `result.json`.

Run outputs are saved on NFS under `/nfs_us/david_chen/yamlab_output/mvp_dish/vla/`; every `output/...` path below is
relative to that folder. Each invocation creates `/nfs_us/david_chen/yamlab_output/mvp_dish/vla/YYYYMMDD/HHMMSS/` with
`eval_config.json`, `summary_init.json` (reset settings and object counts),
`summary_result.json` (outcomes and timings), one `episode_XX/` folder per
environment, H.264 videos, and verifier evidence. Dense rendering at 10 fps
is the default; use `--render-mode sparse` to render only at each 50-action
chunk boundary (about 0.6 fps video). The wrapper exposes reset-manager controls such as
`--number-of-objects` (maximum 4 by default), `--no-varying-object-number`,
`--object-type`, `--base-seed`, background selection, catalog paths, and object
mass/friction scales. Each reset option is one value shared across all
environments. The reset manager derives distinct seeds as `base_seed + env_id`.
The evaluation defaults use the round-5 object tuning: mass scale 0.65,
static friction scale 1.60, and dynamic friction scale 1.45. Pass all three
scales as `1.0` to use the assets' authored physics values.
With no object flags, each environment samples 1–4 objects from all available
classes; an individual reset may happen to contain no dish. `--object-type`
restricts classes only when supplied. For example, `--number-of-objects 2
--no-varying-object-number` gives every environment exactly two randomly selected
objects. Run `--help` for all options.

### Adaptive batch retest (2026-10-18)

With no `--microbatch-size`, the OpenPI server ran one full-request model call
through batch 214 on the RTX 5090; batch 215 failed with GPU
`RESOURCE_EXHAUSTED`. This is a server-only probe using three 640×480 RGB
observations per request item. With Isaac and three cameras active, a short
0.1-second, no-video stress test completed 64 environments in one model call;
65 failed during inference. A separate process occupied about 0.5 GiB of GPU
memory. These numbers are observations for that GPU state, not safe operating
limits for longer evaluations.

For eight environments, dense rendering, and a 30-second simulated limit,
the warmed batch-eight run took 206.0 seconds wall time, including 170.8
seconds in simulation and 6.6 seconds in policy round trips. A warmed
batch-four run with the same reset seeds took 211.5 seconds wall time,
including 173.3 seconds in simulation and 7.4 seconds in policy round trips.
Batch eight saved about 2.6% wall time in this comparison; dense rendering
dominated both runs. The policy is stochastic, so verifier early stops differed.
Full measurements are in `output/20261018/234209/batch_benchmark.json`.

`run_openpi_sim.py` connects the served `pi05_yam_delivery_variable_dish_full`
checkpoint to the existing Isaac YAM scene. It sends top, left wrist, and right
wrist RGB plus the measured 14-value joint state. OpenPI returns absolute joint
targets; the adapter maps its normalized gripper value (`1` open) to the
simulator finger joints (`-0.0475` open). Commands run at 30 Hz with four 120 Hz
physics steps each. The policy replans every 25 commands by default.

## Default reset → policy → verifier evaluation

`run_reset_policy_verifier.py` connects the three independent components. It
calls `generate_reset_batch(32)` and `verify_reset_batch()` with 1–4 objects
sampled from a maximum of 4, seed 42 + env ID, a randomized background, and
the round-5 object physics scales,
spawns the selected assets and applies their resolved physics, sends the three
640×480 cameras to the batched OpenPI server, then calls
`verify_episode_batch()` with the verifier's default contract. The runner
records a 640×720 H.264 MP4 for each episode, with both wrist views above the
policy top view. A kinematic bin permits GPU filtered contact sensing for
bin/object support. Final quaternions and the assets' local +Z upright axis
provide the verifier's orientation evidence. Each episode ends early only when
the imported outcome verifier returns `pass`; otherwise it runs for 20 seconds
per initialized object by default.
`summary_result.json` reports reset generation, scene setup, verifier, policy model
inference, policy round trip, simulation, and video writing wall times. H.264
conversion and decode validation happen after the evaluation benchmark.

With the batched server above already running, the underlying runner can also
be called directly:

```bash
OMNI_KIT_ACCEPT_EULA=YES \
  ~/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/policy/vla/scripts/run_reset_policy_verifier.py \
  --num-envs 32 \
  --output-dir /nfs_us/david_chen/yamlab_output/mvp_dish/vla/reset_policy_verifier_32_dense_render
```

The first run in `output/reset_policy_verifier_16` predates the corrected
evidence and varying object counts. The full-render baseline is in
`output/reset_policy_verifier_16_v2`, with per-episode
`episode_XX/{asset,evidence,result}.json` and root `summary.json`.
Those historical baseline runs used all three physics scales at 1.0; current
evaluation defaults use the round-5 values above.
That 16-env run sampled 6 one-object, 4 two-object, and 6 three-object scenes.
Reset preflight passed 16/16. The outcome verifier returned 1 pass
(episode 01, stopped at 9.53 s), 13 fail, and 2 unknown. The remaining
unknowns are inconclusive projected-bounds containment, rather than missing
support or orientation telemetry. All 16 H.264 videos passed decode validation.
The evaluation took 306.27 s wall time, excluding the 9.16 s post-run video
conversion and decode validation. Its measured components were 0.03 s reset
generation, 18.71 s scene setup and settling, 0.36 s verifier, 22.54 s model
inference within 30.35 s policy round trip, 218.24 s simulation including
2.90 s reset settling, 18.11 s frame writing, and 23.36 s other startup and
data preparation. The nested durations should not be added twice.

The earlier sparse-render benchmark rendered only at reset and at the end of
each 25-action chunk. All four 120 Hz physics steps per 30 Hz policy action
still ran. Each chunk-ending render supplied the next policy observation and
one 640×720 video frame, so those MP4s play at 1.2 fps. That matched 16-env,
30 s run is in
`output/reset_policy_verifier_16_sparse_render`: 37 render calls total
(including reset) and 3,623 physics-only steps. Evaluation wall time was
122.38 s; measured simulation time was 36.80 s, versus 306.27 s and
218.24 s in the full-render baseline. All 16 videos passed decode validation
and contain changing frames. The verifier returned 3 pass (episodes 01, 09,
15), 13 fail, and 0 unknown. Policy model inference took 36.11 s in this
run, compared with 22.54 s in the baseline; the overall wall-time gain is
therefore smaller than the simulation-time gain. The resets use the same
seed and assets, but policy outcomes are not expected to reproduce exactly
when the render schedule changes.

Start the policy server in the OpenPI checkout:

```bash
cd ~/openpi
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --no-sync scripts/serve_policy.py \
  --port=8111 policy:checkpoint \
  --policy.config=pi05_yam_delivery_variable_dish_full \
  --policy.dir=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
```

Then, from the YAMLab root:

```bash
OMNI_KIT_ACCEPT_EULA=YES \
  ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy/vla/scripts/run_openpi_sim.py \
  --episodes 10 --skip-episode-index 5 --seconds 30 \
  --host 127.0.0.1 --port 8111 \
  --variants-manifest /nfs_us/david_chen/yamlab_assets/mvp_dish/vla/physics_rounds/round_5/manifest.json \
  --output-dir /nfs_us/david_chen/yamlab_output/mvp_dish/vla/physics_tuning/round_5_full
```

The runner creates up to twenty fixed, distinct single-dish scenes. Each uses the dish's
source episode bin and background and the seed-20261013 object variant. The
variants and their video-derived textures are pinned in
`/nfs_us/david_chen/yamlab_assets/mvp_dish/vla/textured_variants/`; `prepare_textured_variants.py` rebuilds that bundle
from the source manifest and the current object registry. The runner checks that
each USD texture resolves before starting a batch. Reset
positions are estimated from source top-camera pixels; they are approximate,
not a measured camera calibration. An overlap check moves the deep plate's
reset 43 mm away from the bin, leaving 20 mm of outer-bound clearance. For this
single-object test, only the arm
nearest the object receives policy targets; the other arm holds its reset pose.
The source bin registry and USDs are pinned in `/nfs_us/david_chen/yamlab_assets/mvp_dish/vla/source_bin_registry.json`
and `/nfs_us/david_chen/yamlab_assets/mvp_dish/vla/bins/` so the evaluation keeps the same geometry when the shared
real2sim asset directory is reorganized.
Top and wrist intrinsics come from each source episode's `metadata.json`. The
wrist cameras use the optical rotation from the pinned lab42 `yam_crank_4310.yaml`
and `yam_crank_4310_realsense.yaml` station calibration by default. The source
flange frame is rotated 180 degrees about Z relative to the sim link 6. Its
exact camera translation clips into the current sim gripper mesh, so the camera
is mounted at a visually clear position 7 mm farther forward and about 20 mm
closer to the gripper centre. `--wrist-pitch-deg` adds a rotation to this pose;
`--camera-calibration legacy` recovers the earlier setup. Three smooth-gripper ten-episode
sweeps at −15°, −25°, and −35° are saved under `output/runs_camera_tuning/`; they
scored 3/10, 2/10, and 1/10. The newer raised-nub gripper trial at −25° is in
`output/runs_serrated_pitch_25/` and scored 4/10. The prior smooth gripper can be
selected with `--smooth-gripper`.
The first −27.5° raised-nub run with all twenty dishes is in
`output/runs_pitch_27_5_20/` and scored 2/20: white round bowl and blue
ornate saucer. Its variant USDs pointed to missing textures, so those videos
and the 2/20 score are invalid for an appearance-matched policy evaluation.

The texture-corrected, pinned-camera diagnostic is in
`output/runs_extrinsic_grasp_depth_10/`. All ten 30-second episodes completed;
the geometric outcome check scored 3/10: olive translucent cup (03), white
round bowl (04), and blue ornate saucer (07). Its added tooth row was on the
wristward side of the existing pad, so this is **not** a fingertip-depth test.
The corrected tip-depth run is in `output/runs_extrinsic_grasp_depth_corrected_10/`.
All ten episodes completed with 30-second, 1600×720 decodable videos. Its
geometric outcome check scored **4/10**: olive translucent cup (03), white round
bowl (04), cream deep dish (06), and black glaze bowl (08). Compared with the
diagnostic, the cream dish and black bowl became successes while the blue
ornate saucer became a failure. This is a one-run observation, not a calibrated
estimate of the tip geometry's effect. The exact URDF wrist camera translation
still conflicts with the current sim gripper visual and needs a mesh-aligned
camera mount for a true extrinsic match.

## Isolated object-physics tuning

New evaluations can apply the same tuning directly to each spawned object,
without creating a copied `physics_rounds/` asset tree. For example, to use
the round-5 physics values with the original textured variant manifest:

```bash
python src/mvp_dish/policy/vla/scripts/run_openpi_sim.py \
  --variants-manifest /nfs_us/david_chen/yamlab_assets/mvp_dish/vla/textured_variants/manifest.json \
  --object-mass-scale 0.65 \
  --object-static-friction-scale 1.60 \
  --object-dynamic-friction-scale 1.45 \
  --episode-indices 0,1,2,3,4,6,7,8,9 \
  --output-dir /nfs_us/david_chen/yamlab_output/mvp_dish/vla/physics_tuning/round_5_runtime
```

The same three flags work with `run_openpi_vectorized.py`. Each object keeps
its source USD and texture paths; the runner authors mass and material values
on the spawned USD reference before physics starts. Its `asset.json` records
the resulting per-object values and the scale factors. Omit the flags to use
the manifest's original physics. `--variants-manifest` also accepts the raw
`/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim/objects/real2sim/registry.json`: those objects
are loaded from their original USD paths with no copied variant files.
Selecting and placing assets beyond the current twenty evaluation cases still
requires a corresponding case list and bin mapping.

`prepare_physics_round.py` copies the pinned textured USDs and textures into
`/nfs_us/david_chen/yamlab_assets/mvp_dish/vla/physics_rounds/round_N/`. The shared real2sim asset tree and the
pinned appearance bundle are not edited. Candidate mass is constrained to
50–100% of its source prior, with a 30 g floor; static friction is at most 1.2
and dynamic friction at most 1.0. These are simulation fit parameters, not
measured properties. The pad material remains at static/dynamic 1.6/1.3.

| Round | Mass factor | Static factor | Dynamic factor | Evaluated cases | Successes |
| --- | ---: | ---: | ---: | --- | ---: |
| 1 | 0.80 | 1.25 | 1.20 | 00, 01 | 0/2 |
| 2 | 0.65 | 1.45 | 1.35 | 00, 06 | 2/2 |
| 3 | 0.55 | 1.70 | 1.55 | 00, 06 | 2/2 |
| 4 | 0.75 | 1.70 | 1.55 | 00, 01, 06 | 1/3 |
| 5 | 0.65 | 1.60 | 1.45 | 00–04, 06–09 | **5/9** |

Round 5 succeeded on yellow flower bowl (00), olive translucent cup (03), cream
deep dish (06), blue ornate saucer (07), and black glaze bowl (08). Episode 05
was deliberately excluded. Round 5 mass ranges from 34 g for the light cup to
413 g for the largest dish; static friction ranges 0.597–0.939 and dynamic
friction stays below 0.691. It improved episode 00's carry, while episode 01
still failed to grasp reliably. Moving the wrist camera 3 mm forward or back
made episode 01 worse, so the default camera pose remains unchanged.

From evaluation version 13 onward, a rollout stops when the dish has remained
inside the bin, stable within 12 mm, and clear of both grippers for two seconds.
Videos therefore end early on success and run up to 30 seconds on failure. The
composite places left and right wrist views across the top,
with the policy top view below. `output/physics_tuning/round_5_full/` contains
the full nine-case result; its `summary.json` and per-episode `result.json`
record the outcome and grasp-motion diagnostics. This is a one-run comparison:
the new early stop also changes when successful rollouts end, so 5/9 versus the
prior 4/9 is not a controlled estimate of the physics-only effect.

![Demo and simulated wrist views at −15°, −25°, and −35°](/nfs_us/david_chen/yamlab_assets/mvp_dish/vla/wrist_reset_comparison_episode_02.png)

The raised-nub USD is built by `build_serrated_gripper.py` from the source
crankshaft preview: each finger has twelve 1.5 mm collision nubs and matching
visuals. A pad material uses static friction 1.6 and dynamic friction 1.3.
These are unmeasured contact approximations, not calibrated hardware values.
The two new tip nubs extend contact to the visual claw tips at about 147 mm
from link 6, matching the crank_4310 URDF TCP. The source collision nubs ended
around 140 mm despite the longer rendered fingers.
The earlier `output/runs_corrected/` batch scored 1/10 and used previous intrinsics.
Joint targets are limited to 0.08 rad per 30 Hz command. Each episode gets a
fresh Isaac process and at most 30 seconds of simulated policy control. The
rollout stops early if the active wrist crosses into the other arm's workspace
or if the arm link centers approach within 14 cm; these are conservative
collision proxies, not contact sensors.
New runs use one folder per episode, named only `episode_00` through
`episode_19` for the twenty-dish batch. Each folder contains `video.mp4`, `asset.json`, `result.json`,
and `run.log`. `asset.json` records the selected dish, source episode, bin,
variant, and reset positions. The root `summary.json` collects outcomes.
New evaluations render only the three 640×480 policy cameras. `video.mp4` is a
640×720 H.264 composite with both wrist views across the top and the policy
top view below them. It uses a browser-compatible pixel format and fast-start
metadata. Older runs retain their original four-view videos.

## Vectorized episode execution

`run_openpi_vectorized.py` creates one Isaac Lab `InteractiveScene` with
`num_envs=N` and heterogeneous dish/bin/background assets. The robot tensors,
physics step, and three `TiledCamera` render products are shared across the
scene. It sends an N-observation request to `serve_batched_policy.py`, which
normalizes each observation, runs model inference in batches of at most four
by default, then applies the usual OpenPI output transforms per item. The
request size stays fixed as episodes finish, avoiding JAX recompilation. Each
episode still writes to its own
`episode_XX/` folder and stops its recording on success.
Mixed source episodes have different camera focal lengths. Isaac's tiled
render product did not honor per-instance focal changes made after creation;
the first mixed eight-case test showed a roughly 14-pixel vertical framing
error for episodes 06–08. The runner now renders each camera at the widest
needed field of view and crops each environment's RGB to its source focal
length before inference and video encoding. The corrected reset top views for
episodes 06 and 07 differ from their serial reference by only about 2–3 mean
pixel values, including H.264 compression.

The historical batch-four benchmark used this server command:

```bash
cd ~/openpi
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --no-sync \
  /home/david_chen/yamlab/src/mvp_dish/policy/vla/scripts/serve_batched_policy.py \
  --port=8111 --microbatch-size=4 policy:checkpoint \
  --policy.config=pi05_yam_delivery_variable_dish_full \
  --policy.dir=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
```

For batch-eight inference with an allocator that releases unused GPU memory:

```bash
cd ~/openpi
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_PYTHON_CLIENT_ALLOCATOR=platform \
uv run --no-sync /home/david_chen/yamlab/src/mvp_dish/policy/vla/scripts/serve_batched_policy.py \
  --port=8111 --microbatch-size=8 \
  policy:checkpoint \
  --policy.config=pi05_yam_delivery_variable_dish_full \
  --policy.dir=/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000
```

Start with four cases, then raise `--episodes` and `--num-envs` together if
memory and throughput allow:

```bash
cd ~/yamlab
OMNI_KIT_ACCEPT_EULA=YES \
  ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy/vla/test/run_openpi_vectorized.py \
  --episodes 4 --num-envs 4 --seconds 30 \
  --variants-manifest /nfs_us/david_chen/yamlab_assets/mvp_dish/vla/physics_rounds/round_5/manifest.json \
  --output-dir /nfs_us/david_chen/yamlab_output/mvp_dish/vla/vectorized_round_5
```

The old `run_openpi_sim.py --workers` mode remains available for isolated
single-episode comparisons. Its process count is not a useful capacity
estimate for the vectorized scene. This machine has 32,607 MiB GPU memory.
Short live rollouts completed with 2, 4, and **8 vectorized envs**. A direct
eight-item VLA inference made the policy server rise from about 8,846 MiB at
batch four to 16,942 MiB at batch eight. These are `nvidia-smi` process
allocations, not the model's live working set. A compile-only analysis of this
checkpoint's JAX inference graph reports 6.25 GiB of model/input arguments
at either batch size and 0.42 versus 0.92 GiB of temporary buffers. Thus the
8,096 MiB process increase cannot be explained by the compiled graph's buffer
sizes alone. An exclusive-GPU, fresh-process probe confirmed the cause: JAX's
default growing allocator had 6.51 versus 6.52 GiB in use after batch-four
and batch-eight calls, and its peak in-use memory rose only from 6.93 to
7.44 GiB. Its retained pool, however, grew from 8.09 to 16.09 GiB at batch
eight: one additional **8 GiB region**. With
`XLA_PYTHON_CLIENT_ALLOCATOR=platform`, a batch-eight call returned to
6,966 MiB in `nvidia-smi` after inference, confirming that the apparent
doubling is allocator retention. One warmed batch-eight call took about
259 ms with either allocator; this is not a sustained-throughput benchmark.
`TF_GPU_ALLOCATOR=cuda_malloc_async` did not change pool growth in this
OpenPI environment. Isaac itself rose only
from about 6,874 MiB with four envs to 7,700–7,900 MiB with eight. With the
default four-item inference microbatch, eight envs used about 8,800 MiB for
OpenPI and 7,700 MiB for Isaac, or roughly 17,000 MiB total including
background GPU use. This trades two smaller model calls for much lower
observed process memory. Eight is a demonstrated
short-run capacity; longer runs and higher counts remain unmeasured. Tiled
cameras keep the render-product count at three. All eight videos decoded as
640×720 H.264.

To reproduce the allocator measurements, run the memory probe with an
otherwise free GPU. Each batch size needs a fresh process:

```bash
cd ~/openpi
for batch in 4 8; do
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --no-sync \
    /home/david_chen/yamlab/src/mvp_dish/policy/vla/test/profile_openpi_memory.py \
    --batch-size "$batch"
done
```

### Reproduction and capacity checks

The corrected 30-second vectorized replay at
`output/vectorized_round5_repro_8_corrected/` used round 5 cases
00, 01, 02, 03, 04, 06, 07, and 08. Seven of eight outcomes matched the
serial `output/physics_tuning/round_5_full/` run. The sole difference was
episode 04, which succeeded in the vectorized run and failed in the serial
run. Both runs succeeded on 00, 03, 06, 07, and 08 and failed on 01 and 02.
OpenPI samples actions stochastically; the batched request uses different
random draws than the serial requests, so exact trajectories are not expected.

For a memory ceiling, `--stress-envs N --seconds 0.1 --no-video` repeats the
source configurations across N robot scenes. It still renders all three
640×480 cameras and requests actions from the four-item microbatch server;
video encoding is disabled. With the corrected camera code, **100 envs
completed** and **101 failed** with Vulkan `ERROR_OUT_OF_DEVICE_MEMORY` during
camera rendering. At 100, observed GPU use was about 31.7 of 32.6 GiB,
leaving roughly 0.4 GiB free. Earlier probes at 32, 64, 80, and 96 also
completed; 102 and 104 failed. This is the measured limit for a short rollout
on this otherwise free GPU, not a guaranteed limit for 30-second evaluations.
Use fewer envs when other GPU jobs or longer rollouts need headroom.

With inference batch size matched to the environment count, the same short
three-camera stress test completed at **32, 64, 68, and 72 envs** using
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` and a server microbatch limit at least
as large as N. Every completed episode made one N-item policy inference.
The **72/72 run was the largest completed configuration** for this repeated
asset ordering; a 250 ms GPU-memory sampler saw 32,011 of 32,607 MiB used.
Runs at 73, 74, and 76 envs failed during OpenPI inference with GPU
`RESOURCE_EXHAUSTED` errors. Prewarming the 73-item policy shape before
starting Isaac did not make 73 envs fit. These results are under
`output/stress_aligned_{N}_platform/` and
`output/stress_aligned_73_warm_platform/`. The matched-batch ceiling is lower
than the 100-env result with four-item inference microbatches; both are
short-run measurements for this case ordering, not 30-second capacity limits.

### Four-item versus eight-item inference batches

With the `platform` allocator, the same 64-observation request was sent five
times after one compilation warmup to fresh servers with microbatch limits of
four and eight. Each observation had three 640×480 RGB images, the mixed-dish
prompt, and a 14-value state. The request was 168.8 MiB in either run.
After starting each server, reproduce the request timings from `~/openpi` with
`uv run --no-sync /home/david_chen/yamlab/src/mvp_dish/policy/vla/test/benchmark_batched_policy.py --observations 64 --repeats 5`.

| Microbatch | Model inference, median | Server processing, median | Client round trip, median |
| --- | ---: | ---: | ---: |
| 4 (16 model calls) | 2,456 ms | 2,824 ms | 3,265 ms |
| 8 (8 model calls) | 2,118 ms | 2,462 ms | 2,887 ms |

Batch eight reduced model latency by 13.8% and client round-trip latency by
11.6% (about 16% and 13% more requests per second, respectively). The full
per-request measurements are in `output/benchmarks/vla_bs4_64.json` and
`output/benchmarks/vla_bs8_64.json`. A separate 64-env, 0.1-second, no-video
sim stress test with microbatch eight completed all 64 episodes at a sampled
GPU peak of 25,395 MiB; its result is under
`output/stress_64_micro8_platform/`. This benchmark measures inference
efficiency; it does not measure a 30-second sim rollout speedup.

### Eight complete rollouts: microbatch four versus eight

The same eight round-5 cases (00, 01, 02, 03, 04, 06, 07, 08) were run
through the full 30-second evaluation horizon with eight vectorized envs,
three 640×480 policy cameras, and the `platform` allocator. The policy server
was warmed and server startup was excluded; wall time includes Isaac startup,
simulation, policy requests, and (where enabled) MP4 finalization. Every run
completed all eight episodes and made 36 fixed-size, eight-observation policy
requests because at least one episode reached the time limit.

| Video | Server microbatch | Wall time | Early successes | Active policy steps summed over envs |
| --- | ---: | ---: | ---: | ---: |
| On | 4 | 221.99 s | 4 | 5,020 |
| On | 8 | 239.74 s | 2 | 5,990 |
| Off | 4 | 201.64 s | 5 | 4,373 |
| Off | 8 | 204.70 s | 2 | 5,996 |

With video, microbatch eight took 8.0% longer in this pair of runs. It had
two fewer early successes and recorded about 322 more frames (1,998 versus
1,676), so the end-to-end difference does not isolate inference speed. With
MP4 writing disabled but all policy cameras still rendering, it took 1.5%
longer while executing many more active policy steps. Stochastic action
sampling changes both trajectories and early-stop times; a single run per
condition does not establish a stable speed ranking. The previously measured
64-observation server-only result above is the direct inference comparison.
Run artifacts and `/usr/bin/time` measurements are under
`output/benchmarks/rollout_bs{4,8}{,_no_video}/`.

Success requires the dish footprint inside the bin, no gripper close to it, and
less than 12 mm of drift during a two-second settle. This is a provisional
geometric outcome check; the full task verifier's support and orientation checks
remain separate.

The initial batch used a common IK bin position and let both arms
execute policy actions. Its videos show arm collisions and are not valid policy
evaluation evidence. The corrected batch in `output/runs_corrected/` now
uses the same `episode_XX/` folders: `video.mp4` is the four-view composite,
and `wide.mp4` preserves the standalone wide view. Its `asset.json`,
`result.json`, and root `summary.json` describe that completed batch.
