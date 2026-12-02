# us_mix_dish_real — real jam-station VLA eval reproduced in simulation

Source: real VLA (pi05 10k) evaluation on the **jam** station (`xdof_us_jam`, layout `yam_zed_0_61`,
crank_4310 grippers, three D405 cameras), 2026-11-16:
`/nfs_us_2/david_chen/yam_station_eval/20261116/{solo,success,fail}` — 13 single-object episodes
(all successes), 7 multi-object successes, 7 failures (1–4 objects).

| Output | Location |
|---|---|
| Assets (15 USDs, catalog, textures, metadata, matched reset scenes, background) | `/nfs_us_2/david_chen/yamlab_assets/mvp_dish/us_mix_dish_real/` |
| Run outputs (frames, calibration, measurement, evals) | `/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/` |

## Pipeline (run in this order)

| Step | Script | Env | Output |
|---|---|---|---|
| S0 inventory | `s0_inventory.py` (decodes the MCAP protobufs) | lab42 venv | `metadata/source_manifest.json` |
| Top-camera calibration | `calibrate_top_camera.py` | lab42 venv, `MUJOCO_GL=egl` | `metadata/top_camera.json` |
| Per-episode views + robot masks | `precompute_views.py` | lab42 venv | `views/` |
| Identities + boxes | hand-labelled (LLM review of grid sheets) | – | `metadata/first_frame_labels.json` |
| Metric shape + first-frame poses | `measure_assets.py` (SAM2 + multi-view silhouette fit) | yam_lab | `measure/measurements.json` |
| Asset compile | `build_assets.py` | yam_lab | `catalog.json`, `{dishes,bowls,cups,tumblers,bins}/*.usd` |
| Background | `build_jam_background.py` | yam_lab | `background/jam_station.usd` |
| SAM 3D bins (masks → SAM 3D → shape check → USD) | `sam3d_bins.py masks`, `run_sam3d_batch.py`, `sam3d_bins.py review/verify/compile` | yam_lab + SAM 3D env | `bins/{gray_bin,blue_crate}_sam3d.usd`, catalog entries |
| Matched reset manager | `reset_matched.py` (`--sam3d-bins` → `reset_scenes_sam3d_bins/`) | yam_lab | `reset_scenes/<episode>.json` |
| All-asset walkaround | `walkaround.py --headless --enable_cameras` | yam_lab (Isaac) | `asset_walkaround/all_assets_walkaround.{mp4,jpg,json}` |
| Matched VLA eval | `eval_matched.py` | yam_lab (+ policy server) | `eval/<run>/` |
| Reset-match metric | `reset_match_metrics.py` | yam_lab | `eval/<run>/reset_match_metrics.json` |
| Sim vs real analysis | `analyze_eval.py`, `failure_sheets.py`, `compare_first_frames.py` | yam_lab | `eval/<run>/analysis.json`, sheets |

lab42 venv: `~/lab42/.venv/bin/python` (mcap, mujoco). yam_lab: `~/miniforge3/envs/yam_lab/bin/python`.

## Key decisions and evidence

- **Top camera.** The jam station recorded no calibration. Its frames have square pixels (a round plate
  appears ~0.85 as tall as wide), unlike the 848→640 squeezed desk recordings. Fitting the projected
  i2rt gripper/claw meshes to dark pixels in 49 static frames gives f = 381 px (the D405 native
  640×480 focal), pose within ~2 cm of the nominal i2rt mount; loss 8.7 → 7.9 px.
- **Wrist cameras.** i2rt crank_4310 flange→D405 mount (same rotation as the old sim pin, 1.2 cm
  offset), f = 381. Projected claws and table grid line up with the real wrist frames.
- **Identities.** 13 objects from the 13 solo episodes + gray tub + blue crate. Multi-object episodes
  reuse them, including duplicates (two green bowls in 091841, two green cups in 091648). One
  instance in 091502 (red bowl) is hidden behind the left arm for the whole episode; its identity
  is from colour/shape only.
- **Geometry.** Silhouette-fitted convex hull (rim radius, base ratio, height) shared per identity
  over every episode it appears in; interior wall/floor/well depth, density (1500 kg/m³) and
  friction are explicit priors. Status: provisional (not human-reviewed, not physically measured).
- **SAM 3D bins (replace the box-frustum bins).** Official SAM 3D Objects (`/nfs_us/david_chen/dataset/sam3d_blender_ab_tools`,
  seed 42) on SAM2 masks of three unoccluded wrist views per bin; picked `gray_bin__083559_right` and
  `blue_crate__084806_right` from `candidates_sheet.jpg`. `verify` fits the SAM 3D template's L/W/H to every
  top-camera mask plus the three wrist masks (bin poses fixed at the box fit). Silhouette IoU top/wrist:
  gray 0.97/0.89 (box 0.97/0.81), crate 0.97/0.90 (box 0.98/0.83). The fit moves both bins towards standard
  sizes: gray tub 39.4 × 52.8 × 11.4 cm (box fit 34.5 × 51.2 × 13.7), crate 31.9 × 41.8 × 14.1 cm
  (box fit 36.6 × 43.7 × 11.1). Walls are vertical with a 1.7–2 cm rim lip (cross-sections). Collision:
  CoACD hulls minus those filling the cavity (corner wedges) + 20 mm backing walls/floor behind the SAM 3D
  inner surface; cavity intrusion 0.6% / 1.5%. Vertex colours are converted sRGB → linear for `displayColor`.
  Old bins keep their entries (`superseded_by`); the pre-change catalog is `catalog.before_sam3d_bins.json`.
  Outputs: `.../us_mix_dish_real/sam3d_bins/`. Integration smoke (27 scenes, 3 s, no settle drift):
  `eval/sam3d_bins_smoke/first_frame_compare_sam3d_bins.jpg`. Walkaround: `asset_walkaround/`.
- **Why `unknown` containment happened with the v1 bins** (main run, 33 objects): 20 were objects pushed
  through the 5 mm walls below the rim (mostly flat plates in the gray tub), 7 were plates leaning on the
  blue-crate rim without penetration, 6 had their centre outside the bin.
- **Verifier `inside_bin` revision (2026-11-16, user-approved proposal).** (1) Bug fix: the outer-rectangle
  rule now works in the bin's own frame (bin yaw up to 4.2° was ignored, ≈1.9 cm at the tub corners).
  (2) Scenes whose bin declares `opening` (`reset_scenes_sam3d_bins/`) use the contract's
  `bin_opening_rule` (`reset_manager/geometry.py: bin_opening_containment`): pass = centre inside the inner
  opening, nothing > 10 mm into a wall/floor, centre below the rim or resting on another contained object;
  fail = centre outside the outer rim or > 10 mm wall/floor penetration (`wall_penetration`, a contact
  fault); unknown = centre over the wall itself or above the rim with nothing under it. Plates resting on the
  rim pass with the flag `rim_resting` (agent's default; the user did not choose). Other mvp_dish scenes
  keep the old rule. Tests: `tests/test_bin_opening_containment.py`.
  `rescore_containment.py` re-scores finished runs from their final states → `<run>/rescore_bin_opening.json`.
  Main run: 0 unknown left; solo 0.92 / real-success multi 0.57 / real-fail 0.37, agreement 21/27, AUC 0.75;
  16/135 rollouts are wall-penetration faults (0/81 in the thick-wall ablation). Without those 16:
  0.95 / 0.72 / 0.37, AUC 0.80 (090758 has no valid rollout: the jade plate went through the wall 5/5).
  Re-scored rollouts are judged where the old rule stopped them, so these are estimates.
- **Policy server next to Isaac:** start it with `XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform`,
  otherwise JAX takes ~24 GB of the 32 GB card and Isaac fails with out-of-memory.
- **Resets.** Poses come from the same fit (per-instance table pose; bin pose with yaw). Overrides,
  if any, live in `metadata/reset_overrides.json`.
- **Eval station overrides** (`run_reset_policy_verifier.py` opt-in flags): `--scenes-file`,
  `--camera-config`, `--initial-joints`, `--settle-drift-action warn`, `--save-first-frames`.
  The bin yaw is now applied when spawning. The bin stays kinematic (the real bin was pushed in
  several episodes).
- **Policy server.** `pi05_yam_delivery_variable_dish_full` exists only on openpi `dev/davidchen/pi05`
  (30c9b45). `~/openpi` is on another branch, so the source of 30c9b45 is exported with
  `git archive` and served with `OPENPI_SCRIPTS=<export>/scripts PYTHONPATH=<export>/src:...`
  (see `serve_batched_policy.py`).

## Results (2026-11-16 night run)

| Run | Location |
|---|---|
| Main: 27 matched scenes × 5, default physics (eval_vla tuning, serrated pads 1.6/1.3), v1 bins | `/nfs_us_2/david_chen/yamlab_output/mvp_dish/us_mix_dish_real/eval/jam_matched_10k_r5/` |
| Ablation: × 3, raw object friction, pads 1.0/0.8, v2 bins | `.../eval/jam_matched_10k_lowfric_r3/` |
| SAM 3D bins + bin-opening verifier, × 5 (solo 0.77 / success 0.74 / fail 0.57, agreement 16/27, AUC 0.65; `findings.md`) | `.../eval/jam_matched_10k_sam3d_r5/` |

Inside the main run: `REPORT.md` (findings + tables), `analysis.json`, `reset_match_metrics.json`,
`first_frame_compare_all.jpg` (real vs sim first frames, all cameras), `asset_gallery.jpg` (H1 review
sheet), `failure_sheets/` (every non-pass rollout), `side_by_side/` (real vs sim top-camera videos).
`superseded_square_footprint/` holds the first two 1-object batches scored with the old square-footprint
containment (rerun with the round footprint).

Review status: assets, verifier adapter and resets are **provisional** (agent-checked, not human
reviewed: H1/H2/H3 pending). Real outcomes per object (`metadata/real_outcomes.json`) are read from the
last top-camera frame; two counts are marked uncertain.
