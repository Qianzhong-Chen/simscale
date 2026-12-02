# Delivered YAMLab implementation map

Use this reference for the current repo or when adapting its code to a new task. Resolve paths relative to the YAMLab root. Read active implementations and saved configs before executing: earlier READMEs retain obsolete defaults and paths. This map reflects the delivered method, not an assertion that every component is generic.

## Source and storage

- Method: `src/mvp_dish/method.md`.
- Asset verifier design: `src/mvp_dish/docs/asset_verification_design.md`.
- Data: `/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin`.
- Active catalog: `/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim/objects/real2sim/catalog.json`.
- Generated assets: `/nfs_us/david_chen/yamlab_assets/mvp_dish/`.
- Run artifacts: `/nfs_us/david_chen/yamlab_output/mvp_dish/`.

Keep project changes under `src/mvp_dish/` unless the user authorizes another task root. Do not edit `policy/rsl_rl` or `policy/alphanist` for this workflow. Source videos are read-only. New downloaded datasets belong in named folders under `/nfs_us/david_chen/dataset/`.

## Assets

- Routing/route limits: `real2sim/ab_test/HYBRID_ROUTING.md` under the task root.
- Fitted construction: `real2sim/ab_test/team_b/build.py`.
- SAM mesh compilation: `real2sim/ab_test/team_a/scripts/compile_usd.py`.
- Staged launcher: `real2sim/ab_test/run_asset_transfer.py`.
- Backgrounds: `real2sim/scripts/build_video_backgrounds.py`.
- Catalog organization: `real2sim/scripts/organize_walkaround_assets.py`.

The `ab_test` directory names are historical. Reuse adopted functions; do not rerun old experiments or overwrite their source selections. Read `--help` and source configuration before execution. Old selections/bin polygons and guarded collider repairs are batch-specific. SAM 3D exports mesh candidates; Blender was optional. Scripted route triage is not a calibrated multiview fidelity verifier.

## Verifier and reset APIs

With `PYTHONPATH=src`:

```python
from mvp_dish.real2sim.reset_manager import generate_reset, verify_reset_scene
from mvp_dish.real2sim.verifier import verify_episode

scene = generate_reset(number_of_objects=2, varying_object_number=False, seed=42)
preflight = verify_reset_scene(scene)  # CPU preflight, not Isaac validation
# After actual simulator execution, supply instance-keyed measured evidence:
# outcome = verify_episode(scene, measured_evidence)
```

Inspect these files for concrete interfaces:

- `real2sim/reset_manager/core.py`, `vectorized.py`, `physics.py`.
- `real2sim/reset_manager/reset_loop.py`, `reset_isaac.py`, `reset_station_isaac.py`.
- `real2sim/verifier/task_contract.json`, `outcome.py`, `vectorized.py`.
- `real2sim/verifier/challenges/PROTOCOL.md`.
- Tests: `real2sim/tests/test_reset_manager.py`, `test_outcome_verifier.py`, `test_vectorized_verifier.py`.

The dish contract allows above-rim stacks, 15 mm projected-bound overhang and a functional-axis cosine ≥−0.5. These are dish-specific reviewed semantics. The runtime uses distance-based release, allowed-neighbor upward contact force and position/speed dwell; it does not prove a complete support graph or all predicates throughout the dwell. New tasks must not inherit those limitations silently.

## VLA execution

- Front door: `src/mvp_dish/policy/eval_vla.py`.
- Integrated runner: `src/mvp_dish/policy/vla/scripts/run_reset_policy_verifier.py`.
- Model service: `src/mvp_dish/policy/vla/scripts/serve_batched_policy.py`.
- Input/action and calibration helpers: `src/mvp_dish/policy/vla/scripts/run_openpi_sim.py`.

Use the Isaac Python for simulation and OpenPI's environment for model serving. Existing local examples use `~/miniforge3/envs/yam_lab/bin/python` and `~/openpi`; detect them before use. Check available GPU capacity/services before launching heavy workers; do not stop unrelated jobs.

Example for the delivered task, after selecting and starting the intended checkpoint service:

```bash
~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy/eval_vla.py \
  --vla-port 8111 --num-envs 4 \
  --number-of-objects 2 --no-varying-object-number \
  --no-adaptive-time-limit --time-limit 30 \
  --object-mass-scale 1.0 --object-static-friction-scale 1.0 \
  --object-dynamic-friction-scale 1.0 --render-mode dense
```

This uses authored physical priors; it does not measure them. Supplying CLI flags avoids interactive setup. Confirm simulator prerequisites/EULA status in the current environment; prior user authorization remains valid but is not portable to a different user.

The integrated runner includes CPU preflight and settling but does not call the full standalone reset-validator loop. It pins crankshaft-style grippers on both arms and a kinematic bin. Source-intrinsic image warping and wrist-mount adjustments remain approximations. It deploys a fixed VLA in simulation; no real-robot gap-closure claim follows from a successful run. Set explicit options and retain `eval_config.json` rather than trusting documentation defaults.
