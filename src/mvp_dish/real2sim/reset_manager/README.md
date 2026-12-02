# Reset manager

This package owns reset selection, pose sampling, physics tuning, and initial-scene validation. It has no dependency on the task-outcome verifier. The verifier can consume the resulting scene as an input.

## Reset management

### Public reset interface

Use the package with `PYTHONPATH=src`. A reset `pass` certifies only the
initial arrangement. Task outcome is handled by the separate
[verifier](../verifier/README.md).

```python
from mvp_dish.real2sim.reset_manager import (
    generate_reset, resample_reset, verify_reset_scene,
    generate_reset_batch, pack_reset_batch, verify_reset_batch,
    apply_scene_physics,
)

scene = generate_reset(number_of_objects=2, varying_object_number=False, seed=42,
                       object_mass_scale=0.65,
                       object_static_friction_scale=1.60,
                       object_dynamic_friction_scale=1.45)
assert verify_reset_scene(scene)["status"] == "pass"
# If Isaac rejects the layout, retry poses with identical assets and physics:
retry = resample_reset(scene)

# In an Isaac scene, after spawning the USD references and before sim.reset():
# applied = apply_scene_physics(get_current_stage(), scene,
#                               {"object_0": "/World/ResetObject_object_0", ...})
# The returned mapping records actual prim paths and applied values.

```

The reset scene's `objects[i].physics` contains applied `mass_kg`,
`static_friction`, `dynamic_friction`, the source USD values, and the tuning
scales. The 92 object priors in [`physics_priors.json`](physics_priors.json)
were read from authored USDs; they are provisional physical estimates, not
measured real masses. The scales use the policy runner's bounded rule:
mass 0.5–1.0, static/dynamic friction 1.0–2.5, with caps at 1.2 static and
1.0 dynamic. Default scales of 1 preserve the source values exactly. A
missing asset prior fails generation explicitly. Update the prior snapshot when
adding or modifying catalog USDs with
`/home/david_chen/miniforge3/envs/yam_lab/bin/python
src/mvp_dish/real2sim/reset_manager/refresh_physics_priors.py`. The bin is not
tuned by these object flags.
`apply_scene_physics` discovers either authored physics-material name used by
this catalog and authors per-instance USD overrides without changing source
files. The two Isaac reset validators call it before `sim.reset()` and report
`physics_applied` in their validation JSON.

[`core.py`](core.py) generates physically separated initial scenes. Its result
is a **reset precondition**, separate from whether a policy succeeds.
`generate_reset()`
accepts `number_of_objects=3`, `varying_object_number=True`, optional
`object_type=None`, and `seed=42` by default. It samples a count from 1 through
the maximum, then selects one bin and that many distinct objects. Set
`varying_object_number=False` for an exact count. The sampled count is locked
across pose retries and recorded with the maximum in the scene JSON.
With no type, it draws different object classes before repeating a class;
with a type such as `bowl`, it fills as many slots as possible from that class
and then uses other classes if needed. All objects begin unstacked on the
table. Bin and object XY positions and object yaw are randomized.
It also selects one video-derived tabletop and wall background by default.
`randomize_background=False` uses the YAM station appearance, while
`background_episode=<episode_id>` pins a specific background. Retries retain
the same background, bin, and objects. Background USDs are visual-only; they
do not change station collision geometry.
The bin center is sampled from the range that keeps its actual catalog bounds
inside the reset workspace with 20 mm edge clearance. The workspace now uses
the intersection of YAM's collision tabletop and its visible tan tabletop;
the bin can approach either side without overhanging the real station surface.

The CPU preflight uses local rotated-bounds geometry helpers. It requires every
transformed asset bound to fit the reset
workspace, every object and bin to start above the tabletop, and at least
15 mm between each pair's conservative XY bounds. This is a sufficient
nonpenetration certificate **only when the catalog bounds enclose the USD
geometry**. [`reset_isaac.py`](reset_isaac.py) audits those authored USD bounds,
corrects an undersized bound in the candidate scene, rechecks separation, and
then tests the actual bin and objects for 1.5 s on an Isaac tabletop. Missing
contact telemetry, object/bin or object/object force, upward correction, XY
drift, and failure to settle reject the reset. Table contact after the initial
5 mm drop is expected. [`reset_station_isaac.py`](reset_station_isaac.py)
separately checks the same scene in the full workstation with both arms at
their home pose. It compares asset bounds to the authored collision and visible
tabletop geometry, queries arm colliders conservatively, and checks that the
objects settle. See the [2026-10-18 station test](reports/reset_station_2026_10_18.md).

[`reset_loop.py`](reset_loop.py) draws the **bin and objects once**. Failed
checks resample their poses while preserving every asset ID and USD path.
It records each attempt, the selected assets, a proposed next scene, and an
accepted scene only after validation passes. Reaching the attempt limit yields
`not_validated` for the same selection; it never replaces hard assets with
easier ones. The `wood_white_mug` handle exposed an undersized catalog bound
(`+X` was 0.04 m; the authored USD extends to 0.084 m), which has been corrected
in both catalog and source registry. The ten-scene reset test found the same
handle omission in three more mugs; their catalog and registry bounds were
corrected too.

Generate a candidate without Isaac:

```bash
PYTHONPATH=src/mvp_dish/real2sim python \
  src/mvp_dish/real2sim/reset_manager/core.py \
  --number-of-objects 5 --object-type bowl --seed 42 \
  --fixed-object-number \
  --object-mass-scale 0.65 --object-static-friction-scale 1.60 \
  --object-dynamic-friction-scale 1.45 \
  --output /nfs_us/david_chen/yamlab_output/mvp_dish/real2sim/verifier_reset/candidate.json
```

Use `--no-background-randomization` for the plain station, or
`--background-episode episode_...` for a specific source appearance.

To retry its poses on CPU while keeping the same selected assets and bin, use
`--retry-scene` with that JSON instead of drawing a new seed or catalog sample.

When the GPU is available, run the selection-locked validation loop with the
Isaac Python environment:

```bash
PYTHONPATH=src/mvp_dish/real2sim \
  /home/david_chen/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/real2sim/reset_manager/reset_loop.py \
  --number-of-objects 5 --seed 42 \
  --fixed-object-number \
  --object-mass-scale 0.65 --object-static-friction-scale 1.60 \
  --object-dynamic-friction-scale 1.45 \
  --output-dir /nfs_us/david_chen/yamlab_output/mvp_dish/real2sim/verifier_reset/five_mixed_seed_42_loop
```

For a one-frame sweep of two seeds at each object count from 1 through 5, run
[`batch_resets.py`](batch_resets.py). It writes individual first frames, a
contact sheet, a manifest, and the validation reports. See the
[2026-10-16 reset test](reports/reset_batch_2026_10_16.md) for the first sweep.

To validate an accepted layout against the real workstation and home-pose arms:

```bash
PYTHONPATH=src/mvp_dish/real2sim \
  /home/david_chen/miniforge3/envs/yam_lab/bin/python \
  src/mvp_dish/real2sim/reset_manager/reset_station_isaac.py \
  --scene path/to/accepted_reset_scene.json --output-dir path/to/station_check \
  --headless --enable_cameras --batch-exit
```

This reset code has not yet been integrated into the full YAM episode runner.
The scene JSON provides the poses and USD paths for that integration. The
full-station check exists as a separate runner, but is not yet part of the
selection-locked reset loop or the policy episode reset path.

## Vector-environment adapter

[`vectorized.py`](vectorized.py) provides a Python batch API with stable integer
environment IDs. It derives independent seeds as `base_seed + env_id`, accepts
scalar or per-environment object counts/types/background controls, and isolates
failed slots. `resample_reset_batch()` changes poses only in named slots;
`pack_reset_batch()` produces dense `(N, max_objects, 3)` world-position arrays,
yaws, masks, per-slot asset/background USD references, and object mass/static/
dynamic-friction arrays with `NaN` in masked slots. Supply
`env_origins_m` when IsaacLab places environments at different world origins.

With `PYTHONPATH=src`, import the public package API:

```python
from mvp_dish.real2sim.reset_manager import (generate_reset_batch, pack_reset_batch,
                                            verify_reset_batch)

batch = generate_reset_batch(3, number_of_objects=[1, 2, 3], base_seed=42,
                             varying_object_number=False,
                             object_mass_scale=[0.65, 0.8, 1.0],
                             object_static_friction_scale=1.6,
                             object_dynamic_friction_scale=1.45)
reset_checks = verify_reset_batch(batch.scenes)
poses = pack_reset_batch(batch.scenes, env_origins_m={1: (2, 0, 0)})
# Apply each scene's physics values to its spawned USD prims before sim.reset().
# poses.object_mass_kg / object_static_friction / object_dynamic_friction
# are aligned with poses.object_mask and poses.object_instance_ids.
```

The reset-check result keeps per-environment `pass`, `fail`, or adapter `error`
decisions and an aligned int8 array (`1`, `0`, `-2`). Reset validity is not a
task-success label. The adapter prepares heterogeneous assets for parallel environments,
but does not itself instantiate a multi-env Isaac scene or vectorize physics.

