# Mixed-dish real2sim cumulative transfer

The registry now contains 40 provisional objects from ten delivered RGB episodes,
in two disjoint five-episode batches. Selections are in
[`configs/selection.json`](configs/selection.json) and
[`configs/selection_batch_02.json`](configs/selection_batch_02.json). Every object texture
is cropped from its listed real top-camera frame. Vessel geometry, hidden side
color, metric scale, mass, and contact coefficients are estimates and are marked
as such in the registry; no prebuilt object geometry was imported. The 10
source-specific station overlays use episode metadata and sampled video pixels
for table and wall appearance, while preserving the YAMLab workstation collision.

Run the pipeline from the repository root with the `yam_lab` Python environment:

```bash
python src/mvp_dish/real2sim/scripts/create_reset_selection.py
python src/mvp_dish/real2sim/scripts/build_reset_assets.py
python src/mvp_dish/real2sim/scripts/build_reset_bins.py
python src/mvp_dish/real2sim/scripts/build_xdof_crankshaft_gripper.py
python src/mvp_dish/real2sim/scripts/randomize_asset_variants.py --seed 20261013 --count 1 --out /nfs_us/david_chen/yamlab_output/mvp_dish/real2sim/reset_2026_10_13/variants
python src/mvp_dish/real2sim/scripts/make_reset_demo_recipes.py
python src/mvp_dish/real2sim/scripts/enrich_batch01_background.py
python src/mvp_dish/real2sim/scripts/create_batch02_selection.py
python src/mvp_dish/real2sim/scripts/build_reset_assets.py --selection src/mvp_dish/real2sim/configs/selection_batch_02.json --append
python src/mvp_dish/real2sim/scripts/build_reset_bins.py --selection src/mvp_dish/real2sim/configs/selection_batch_02.json --append
python src/mvp_dish/real2sim/scripts/build_video_backgrounds.py --selection src/mvp_dish/real2sim/configs/selection.json
python src/mvp_dish/real2sim/scripts/build_video_backgrounds.py --selection src/mvp_dish/real2sim/configs/selection_batch_02.json
```

Isaac rendering commands require `OMNI_KIT_ACCEPT_EULA=YES`, `--headless`, and
`--enable_cameras`; NVIDIA's EULA was authorized for this environment earlier.
The object gallery renderer is `scripts/render_real2sim_asset_showcase.py` with
`--group 1` through `--group 4` for each selection. Episode-matched station
previews use `scripts/render_video_background_preview.py`. The IK runner is
`scripts/run_yam_ik_multi_place.py` with a recipe and the seeded variant
manifest. It writes a video and JSON report, including initial layout and
per-object physical checks. The background is resolved from the recipe episode
or its source bin; a missing episode overlay is an error. Historical
`strict_validation_passed` labels describe IK grasp diagnostics, not the task
outcome; the [initial outcome verifier](verifier/README.md) retests the A/B/hybrid
clips with separate containment, release, orientation, support and stability
checks. Both sets of labels remain provisional until their evidence gaps close.
Failed attempts belong in
`/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim/reset_2026_10_13/failed_attempts/`.

The black YAM gripper preview is rebuilt from the existing xdof-sim robot
source, not an object-library asset. Its finger joints remain the source's
sliding approximation; it does not model the hardware crank linkage. The
workstation and articulated arms are the shared YAMLab simulation components.

Review the [first batch](reports/reset_2026_10_13/README.md) and the
[second batch](reports/batch_02_2026_10_14/README.md).
The larger workflow and H1 gate are in
[`real2sim_execution_plan.md`](../docs/real2sim_execution_plan.md).

## Asset storage (NFS)

Generated assets and run outputs live on NFS, not in the repo. Code reads and
writes them there directly:

| Contents | NFS location | Code constant |
|---|---|---|
| real2sim objects, bins, backgrounds, robot | `/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim` | `ASSET_ROOT` / `REAL2SIM_ASSETS` |
| VLA eval bundle (variants, source bins, serrated gripper) | `/nfs_us/david_chen/yamlab_assets/mvp_dish/vla` | `VLA_ASSETS` |
| real2sim run outputs (renders, IK demos, verifier resets) | `/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim` | `OUTPUT_ROOT` |
| VLA eval outputs | `/nfs_us/david_chen/yamlab_output/mvp_dish/vla` | `OUTPUT_ROOT` |

Any machine with `/nfs_us` mounted can run from a fresh clone without copying
anything. Registries (`registry.json`, `catalog.json`, variant manifests) sit on
NFS next to the files they list. Relative paths in a registry are relative to
its asset root (`objects/real2sim/cups/x.usd`). Absolute paths are NFS paths,
never `/home/...` checkout paths. NFS is shared, so regenerating an asset in
place changes it for jobs running on every machine.

## Walkaround asset catalog

The full asset walkaround (`/nfs_us/david_chen/yamlab_output/mvp_dish/real2sim/full_asset_walkaround/all_assets_walkaround.mp4`)
defines the current review set: 92 object asset records from the cumulative
reset, A/B Team A, hybrid batch 02, and the accepted 20-episode batch, plus
nine SAM 3D bins. A/B Team B assets, construction bins, and two superseded
duplicate candidates are excluded.

The catalog (`objects/real2sim/catalog.json` under the NFS asset root) maps every included asset
to its compiled USD, snapshot, source batch, and method. The compiled assets
live directly under `objects/real2sim/{dishes,bowls,cups,mugs,tumblers,bins}/`
as `<id>.usd`. Each class has a `snapshots/` directory with one Isaac-rendered
PNG per asset. The catalog records source batch and method without putting
them in folder names.
External textures live in `objects/real2sim/textures/`.
The [archive index](archive/assets/archive_index.json) lists 87 excluded
compiled USDs under `archive/assets/`. Historical experiment paths retain
compatibility links where needed; the old reset bin registry points directly
to the archive. Raw source
images, reconstruction meshes, reports, robot assets, and background assets
remain in place as provenance or separate scene resources.

`scripts/organize_walkaround_assets.py` records the one-time catalog/archive
migration. `scripts/render_full_asset_walkaround.py --snapshots --headless
--enable_cameras --batch-exit` regenerates the class snapshots in Isaac Sim.
