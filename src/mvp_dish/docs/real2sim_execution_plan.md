# Agentic Real2Sim2Real: execution plan for mixed dishes

Status: **H1 cumulative transfer and quality review in progress** (2026-10-14). The first five-episode batch has 20 provisional objects and strict one-, two-, and three-object Isaac/YAM IK demonstrations. A second, disjoint five-episode batch adds 20 objects and five source-specific tabletop and wall appearance overlays. Preserve earlier batches; review the current [batch index](../real2sim/reports/batch_02_2026_10_14/README.md) and the [first batch](../real2sim/reports/reset_2026_10_13/README.md). Historical examples and paths below are planning evidence, not current outputs. The task verifier, policy training and real deployment remain outside this early milestone. Read the [milestone reflection](real2sim_milestone_reflection.md) for the autonomous review workflow. This plan expands M0–M2 and the simulator-repair part of M4–M5 in [the MVP design](mvp_design.md).

## 1. Decisions and deliverable

**Asset fidelity and grouping update (2026-10-14):** follow the [asset generation and verification design](asset_verification_design.md). Give potentially distinct physical objects provisional records; categories do not authorize mesh sharing. Validate shared geometry against complementary views and contact-critical features, preserve reversible split/merge decisions, and explicitly report unresolved geometry. This refines the catalog/asset acceptance stages below without expanding H1 into task-verifier implementation or new physical probes.

Build **one parameterized Isaac Lab task family**, covering plates, bowls, and cups/mugs placed in one plastic bin/tray. Reconstruct reusable asset and scene factors, rather than making 90 independent scene replicas. Keep a small set of matched real scenes for calibration and diagnosis.

**Immediate objective — H1:** transfer recognizable objects, bins, tabletops, and wall appearance from real episodes. Produce Isaac/YAMLab contact-driven IK checks for one object, then two to three objects. Once a middle-difficulty check is physically credible, stop optimizing the IK policy when harder scenes become primarily a policy problem: it is a diagnostic tool, not the target demonstration or objective. Inspect failed runs for asset appearance, collision, mass/contact-prior, and support errors; separately record what they imply for the future task verifier. Present source/sim comparisons, asset videos, accepted IK checks, failure triage, and uncertainty together for one planned human quality review. The exact [H1 deliverables and steps](real2sim_h1_review_contract.md) define readiness for that check. H1 does **not** include the task verifier, policy training or new real-robot probes; later sections describe those subsequent stages.

- **Current H1 asset source:** derive all new object/bin geometry and appearance from the ten cumulatively selected real episodes. Do not copy object meshes or textures from ABC or another asset library. Reuse shared YAMLab workstation/robot components; the xdof-sim robot source may supply the YAM gripper visual. Later reconstruction tools remain optional. **No 3DGS**, including background splats or Gaussian-based runtime rendering.
- **Rendering:** Isaac's mesh renderer; reuse YAMLab workstation geometry, MDL/PBR materials, HDRIs, and lighting randomization. Blender handles mesh/texture authoring and inspection. Mesh-based backgrounds must work from top and moving wrist cameras.
- **Station appearance per episode:** read `metadata.json` for wall and manipulation-surface classes; extract clean color/texture evidence from the episode video. Apply visual-only table and wall overlays to the workstation while preserving its collision geometry. Label observed variations separately from guesses. Do not infer wall-color diversity where metadata and pixels show only white walls. Ignore distractors for this milestone.
- **Cumulative transfer gate:** each new five-episode batch appends source-traced objects, bins, and station appearances to the registry. Audit mesh, texture, mass, collision, and source fields; run an Isaac floor smoke check; render every asset at least once and render episode-matched table/wall previews. Keep failed physical checks as diagnostics, not demonstration successes.
- **IK stopping rule:** obtain credible one-object and two-to-three-object contact/release examples, preferably both arms. If additional complexity fails, inspect a representative failure for an asset or verifier issue. Stop policy tuning when the failure is primarily reachability, timing, or grasp selection; carry it into the later policy work instead of delaying H1.
- **Robot:** retain the YAM arms. Provide `crankshaft` and `linear` gripper variants. **Both arms in a given environment use the same type**, fixed throughout the episode. Different environments can use different types.
- **Confirmed success:** all requested dishes are released and stable, supported by the bin or other contained dishes. Stacks may extend above the rim, but **no dish extends outside the bin's horizontal footprint**. Arbitrary arrangement is valid. Use a proposed two-second dwell and independently validate the geometric/support tests.
- **Coverage:** reproduce observed combinations and important interactions; separately label deliberate extensions beyond the delivery. “Same coverage” means measured factor and interaction coverage, not pixel-identical episodes or an assumed match from two videos.
- **Output:** a versioned asset registry, calibrated robot/camera adapters, a constrained scenario sampler, an Isaac Lab environment, binary verifier, command-replay/system-ID tools, and validation/cost reports. Policy training consumes this package through the interface in the MVP design.

All new code and documentation live under `src/mvp_dish/`. **Download YAMLab data and all future large datasets under `/nfs_us/david_chen/dataset/`**, in named dataset subdirectories. Use `/nfs_us/david_chen/dataset/yamlab_datasets/` for YAMLab downloads. Keep paths, manifests and references in the project; do not duplicate large datasets in the repository. Raw data stays read-only at its existing location. GPU jobs will use the **SZ Pro6000 cluster**; benchmark its actual simulator and model configuration before estimating throughput.

## 2. Evidence from the delivered data

Local delivery:

```text
/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin
```

There are **90 episode directories**, superseding the earlier working assumption of 100 available episodes for this delivery. Metadata from all 90 was inspected; visual inspection was limited to **four times × three cameras × two episodes**, not full-video playback.

| Metadata factor | Observed delivery coverage |
|---|---|
| Gripper | `crank_4310`: 90; labels are marked `backfilled`, so verify visually and against hardware |
| Walls | `white`: 90; other colors are future augmentation, not demonstrated coverage |
| Tabletop | 15 labels: `white` has 20 episodes, each of the other 14 has 5 |
| Background category | laundry 35; no distractor 25; study 20; restaurant 10 |
| Objects/counts | Not explicitly inventoried by these metadata fields; require object discovery |

The tabletop labels are: white; White base with cool-toned spots; Teal-brown marble veining; olive-brown wooden; white base with gray leaf motif; wooden; marble pattern; taupe wooden; light blue; Landscape-patterned white marble; red wooden; Black base with white veins; gray; Qingshan Stone pattern; Champagne jasper vein. These are labels, not verified material identities or friction classes.

| Sample | Evidence and implications |
|---|---|
| `episode_0197f4c2-5c1a-760b-9b82-2dd213e6d2d9` | 2,780 rows; metadata duration 93.509 s. Speckled glossy table, yellow shallow tray, decorated dishes and mugs, pink cloth distractor. [Contact sheet](../real2sim/reports/reference_inspection/episode_1_contact_sheet.jpg). |
| `episode_0199d4f8-e3ca-7cee-a027-04034a580958` | 3,932 rows; metadata duration 132.609 s. Marble-like table, translucent brown tray, plates/bowl/mug, study props, and an apparent tray liner. [Contact sheet](../real2sim/reports/reference_inspection/episode_2_contact_sheet.jpg). |

Both samples contain `action-{left,right}-pos.npy` shaped `(T,7)`, measured `{left,right}-joint_pos.npy` `(T,6)`, measured gripper positions `(T,1)`, `timestamp.npy`, and top/left/right RGB MP4s. The command layout appears consistent with six joint targets plus gripper; validate units, ordering, sign, and command semantics before use.

Three camera intrinsics and distortion coefficients are present. Station metadata gives the right-arm pose relative to the left arm and top-camera extrinsics. **Wrist camera extrinsics are not present in the sampled metadata.** Existing repo mounts are initial estimates, not calibration ground truth. No depth, force, or per-camera timestamp sidecars occur in these two episode folders.

**Timing issue:** the second sample's video duration is 131.067 s, while robot timestamps span 132.537 s. Frame count equals state count, which suggests an index correspondence but does not prove synchronization. Preserve acquisition timestamps; establish frame-to-state correspondence and lag from robot motion. Do not play all data at an assumed 30 Hz or stretch trajectories to MP4 duration. The metadata's camera polling rate of 60 Hz is not the recorded stream rate.

These examples expose thin rims, hollow interiors, gloss, stacking/nesting, occlusion, different bin sizes, and large gripper silhouettes in wrist views. They do not establish the full dish-count range or the number of unique physical assets.

## 3. Environment factors and coverage contract

| Factor | Representation and construction | Validation/coverage requirement |
|---|---|---|
| Target inventory | `target_ids`, category mix, count, physical instance ID, appearance ID | Audit full count range, including initially occluded/nested dishes. Include plates, bowls, cups and handled mugs. Curriculum subsets do not redefine final scope. |
| Dish shape | Dimensions, rim profile/thickness, depth, foot ring, handle opening, grasp surfaces | Match silhouette and metric dimensions; preserve hollow interiors, grasp clearance, nesting and rim contacts. Appearance alone cannot qualify an asset. |
| Dish appearance | Reusable base mesh + color/decal/texture/roughness variants | Retain distinctive decorations, interior/exterior colors, ceramic/plastic appearance and reflections. Separate same-shape decoration changes from new geometry. |
| Bin/tray | Interior floor/walls/rim, outer footprint, size, mass, transparency, optional liner | Model shallow trays as well as deeper bins when present. Verify actual dish accommodation and stable packing; a volume comparison alone is insufficient. Liner changes both appearance and possibly friction. |
| Initial layout | Bin pose, dish poses, spacing, nesting/stacking, access paths, left/right workspace | Sample collision-free placements and intentional supported contacts. Include observed clutter without interpenetration; retain feasible grasps and enough bin capacity. |
| Nearby distractors | Identity, pose, size, physical/visual role | Model reachable props with collision and plausible dynamics. Do not count non-target props as dishes; freeze target IDs at reset. Cloth outside reach may be a static mesh; reachable cloth needs an explicit fidelity decision. |
| Tabletop | Fixed metric support geometry + texture/material selection | Cover 15 observed appearance labels; recover texture scale/orientation without baking objects, shadows, or glare into albedo. Associate friction with measured surface class, not texture filename. |
| Walls/background props | Existing workstation walls + mesh props/materials | Start with observed white walls and four background categories. HDRIs provide illumination, not substitutes for nearby walls, parallax, occluders, or obstacles. |
| Illumination/camera response | Light pose/intensity/color, HDRI, exposure, white balance, distortion | Match all three views and wrist motion. Avoid unconstrained photometric changes that hide calibration errors. |
| Robot/gripper | Shared arm; one gripper variant per environment | Verify pad geometry, TCP, aperture mapping, limits, force/speed, wrist view and contact filters independently for each variant. |
| Physical interaction | Material-pair contacts, bin motion, dish collisions, support transitions | Include failed grasps, slides, rim hits, releases, stacks, cups tipping, and recovery; success videos alone cannot establish these. |

Maintain **three named distributions**: `observed` (measured delivery support), `training_extended` (valid added combinations, including linear grippers), and `heldout` (reserved sessions/assets/combinations/probes). Preserve empirical frequencies for reporting; training may rebalance rare but important factors. Log both requested and accepted distributions, since rejection sampling can silently remove difficult cases.

Use per-factor coverage plus selected interactions: category × size × gripper, count × bin capacity, rim/handle × grasp approach, surface × sliding, clutter × wrist occlusion, transparency × lighting. Do not enumerate the full Cartesian product. Some feasible unobserved combinations belong in training extensions; physically impossible ones belong in sampler rejection tests.

## 4. SimFoundry and existing asset reuse

### 4.1 Integration boundary

**Decision: adopt selectively, with a measured pilot and a fallback.** SimFoundry is useful for missing object geometry, segmentation/pose proposals, and component-level design. Its published reconstruction path produces an OmniGibson scene; our adapter will instead export accepted object meshes, textures, scale/pose evidence, and provenance into our own USD compiler. We will not import its application/policy runtime. [Official repository](https://github.com/NVlabs/SimFoundry).

Inspected reference commit: `9e34ebefcd020583fbb755a8b57268dce78eca26`. At that revision, reconstruction supports stage inclusion/exclusion, and background splatting is opt-in. Inspect and pin the revision before execution; upstream completion markers are not sufficient cache invalidation for our pipeline. [Reconstruction entry point](https://github.com/NVlabs/SimFoundry/blob/9e34ebefcd020583fbb755a8b57268dce78eca26/scripts/pipeline/A_reconstruction/run_reconstruction.py).

| Upstream component | Planned treatment |
|---|---|
| Frame selection/decomposition, stages 1 and 5–6 | Evaluate on representative object views. Our metadata/event sampling determines which clips deserve processing. Robot hands, repeated views, and hidden targets need task-specific handling. |
| Depth/world alignment, stages 2–4 | Optional estimates where calibrated multiview/known dimensions are insufficient. Verify metric scale; reflective dishes can defeat monocular depth. |
| Object mesh generation and pose, stages 7–8 | Optional gap-filling route. Compare against retrieval and procedural modeling on a plate, bowl, mug, and tray. Inspect contact-critical surfaces. |
| Scene assembly/sim-ready conversion, stages 10–13 | Reuse algorithms only where portable; our compiler owns Isaac Lab USD, collision, mass, frames and material conventions. |
| Articulation, stage 9 | Skip for dishware. Robot mechanisms use measured/CAD models. |
| Stage 2c and `auto_bg_reconstruction` | Excluded. No splat training/import, nerfstudio or 3dgrut requirement. |
| OmniGibson application and automatic task proposals | Excluded from MVP runtime. Task semantics and verifier are explicitly authored. |

**Pilot acceptance:** four representative asset cases, measured per-method active operator minutes, GPU time, model/token costs, dimension/silhouette errors, collision defects, and successful import. Adopt generation only when it reduces effort or fills a real asset gap. Failure to install or obtain usable geometry must not block the procedural/retrieval path. No blanket full-stack installer before checking the required dependencies.

### 4.2 Asset route, cheapest acceptable method first

1. **Inventory and retrieve:** scan local YAMLab USDs, available YAMLab object bundles, and existing xdof-sim plate/bowl/cup assets. Generate cached multiview thumbnails and metric descriptors. Retrieve by category, dimensions, rim/handle shape and appearance. Reuse only after collision and license/provenance checks.
2. **Adapt:** resize with metric measurements, correct rim/interior collision, and retexture. Keep a shared geometry ID for decoration-only variants. Never infer physical size from image pixels alone.
3. **Procedural Blender:** lathed profiles for circular plates/bowls/cups; swept handles; rounded rectangles and hollow bins. This is often the most controllable route for thin dishware. Fit profile parameters from selected views and operator measurements.
4. **SimFoundry mesh reconstruction:** use clear multi-view evidence for irregular missing assets. Reject filled-in cups, fused handles, thickened rims, inconsistent scale or baked highlights. Rebuild collision separately.
5. **Targeted capture:** ask once per unresolved physical asset for dimensions, mass, clear underside/interior/handle views, and a short rotation clip with scale reference. This is more informative than another ordinary successful task episode.

Runtime assets use **USD** with OBJ/GLB/STL source meshes and textures as appropriate. Preserve imported XML/CAD sources for provenance; XML alone is not the Isaac runtime format. Separate visual mesh from collision. Bin collisions must not cap the opening; bowl/cup collision decomposition must preserve cavities; handled mugs must preserve graspable openings. Use compound convex components or validated supported collision representations, then test actual placement, nesting and grasping.

### 4.3 Repositories/data to obtain

| Dependency | Action and scope |
|---|---|
| Existing YAMLab checkout | Reuse `yamlab/envs`, `yamlab/robot`, `yamlab/domain_randomization`, and asset helpers through local adapters. Do not clone another runtime. |
| [NVlabs/SimFoundry](https://github.com/NVlabs/SimFoundry) | Clone once into `real2sim/vendor/SimFoundry`, pin the inspected revision or a reviewed update. Isolated reconstruction environment. Install only modules selected by the pilot. |
| [YAMLab dataset assets](https://huggingface.co/datasets/yamlab/yamlab_datasets) | Use existing `scripts/download_data.py` with `--local-dir /nfs_us/david_chen/dataset/yamlab_datasets`. First reuse local files; otherwise download materials/HDRIs and relevant object-only bundles, not training videos. |
| Existing `/home/david_chen/xdof-sim` | Use only the YAM gripper robot source (`xdof_sim/models/assets/i2rt_yam/yam.xml` and its robot meshes) for the black gripper preview. Do not copy its plate/bowl/cup object assets into this H1 run. |
| Blender, trimesh, CoACD, USD tooling | Pin versions in a preprocessing environment. Reuse available installs; no Blender source clone. Isaac environment owns final import/collision validation. |
| Optional segmentation/embedding/mesh weights | Use one backend initially, preferably an already available model. Resolve exact repositories/weights from the pinned SimFoundry module configuration; record licenses and hashes independently from the wrapper license. No bulk model download before pilot selection. |

Planned preparation commands, **not executed** in this design pass (run from repo root):

```bash
git clone https://github.com/NVlabs/SimFoundry.git src/mvp_dish/real2sim/vendor/SimFoundry
git -C src/mvp_dish/real2sim/vendor/SimFoundry checkout 9e34ebefcd020583fbb755a8b57268dce78eca26
python scripts/download_data.py --domain_randomization --local-dir /nfs_us/david_chen/dataset/yamlab_datasets
python scripts/download_data.py --task HangMugOnTree --parts objects --local-dir /nfs_us/david_chen/dataset/yamlab_datasets
```

Use a wrapper-owned stage allowlist and dry-run report before any SimFoundry execution; inspect `--help` at the pinned revision. Do not assume there is an upstream “Isaac Lab/no-3DGS” one-click mode. Keep reconstruction dependencies outside Isaac's Python environment. Commercial packaging requires a recorded decision for code, weights, source assets and generated outputs separately.

## 5. Coverage extraction without watching every video

The agent should reason over **a compact catalog and exception queue**, while deterministic jobs and vision models inspect the data in batches.

1. **Metadata pass over all 90:** list files, shapes, timestamps, camera properties, station IDs, attributes, duration/count anomalies. No video tokens. Establish collection-session/setup groups before selecting fit/holdout splits; use metadata/time/visual similarity when explicit session IDs are missing. Do not mechanically apply the old 80/20 episode counts.
2. **Cheap discovery pass:** initially extract three top-camera frames per episode (start/early-clear, middle, end), plus one clear frame from each wrist: about **450 thumbnails**, decoded once. Preserve frame index, presentation timestamp and robot timestamp mapping. This is machine discovery input, not 450 mandatory agent image calls.
3. **Event proposals from telemetry:** gripper transitions, low joint velocity, transport and release candidates. Inspect extra frames around candidate events when a dish is occluded at reset, revealed later, or missing from the inventory. Do not equate a gripper close with a successful grasp.
4. **Batch object/scene catalog:** segmentation/detection and cached crop embeddings group likely repeated instances and appearances across episodes. Metadata drives tabletop/background clusters. Distinguish instance identity from class and color; nested dishes and handles need multiple views. Persist uncertainty, not invented counts.
5. **Representative selection:** greedy weighted set cover selects episodes/crops covering observed factors and the high-priority interactions in section 3. Start with **8–12 representative episodes**, then add only uncovered or uncertain cases. This is an initial review allocation, not a promise that 12 covers everything.
6. **Agent review:** use labeled contact sheets, best object crops and short exception clips. Typically 4–6 event views per selected episode; review geometry families once. Request a short 2–5 s clip only when temporal evidence matters. Do not send repeated full videos to a reasoning model.
7. **Coverage closure:** every known asset family, tabletop label, background category and audited count stratum maps to a simulation recipe, or a documented missing-evidence item. Compare observed/generated marginals and selected joint distributions, plus visual-nearest-neighbor outliers. Full-playback inspection is reserved for unresolved cases.

**Leakage control:** development data builds assets/distributions. Held-out sessions evaluate reconstruction/interaction predictions. Separately designate known-asset and genuinely unseen-asset evaluations; using a held-out object's images to reconstruct it invalidates an unseen-asset claim. New final real tests stay outside adaptive fitting.

**Cost scaling:** cache keys include input content, crop/frame IDs, model/weights, prompt version, configuration and upstream artifact hashes. Recompute only descendants of changed inputs. Encode one asset once, author one reusable material once, then generate many scene seeds without an LLM call per reset. Batch GPU perception on Pro6000; parallelize independent preprocessing jobs, not uncontrolled duplicate model loads. Log input/output/cached tokens when providers expose them, GPU seconds, wall time, retries, disk bytes and operator minutes; unavailable token counts remain unknown. Report cost per episode indexed, unique asset accepted and valid scenario generated. Tune budgets using the pilot, not claimed universal runtimes.

## 6. Robot, grippers, cameras and timing

The user-supplied `~/xdof_sim/...` path is not present on this machine. The verified source is:

```text
/home/david_chen/xdof-sim/xdof_sim/models/assets/i2rt_yam/yam.xml
```

It contains `link_left_finger`/`link_right_finger`, meshes `model2__14`–`model2__17`, mirrored finger coordinates and a joint equality constraint. The source approximates finger motion with slide joints; **the name `crankshaft` is a hardware identity, not evidence that the simulator models its actual linkage**. Accept this approximation only after comparing real pad poses and aperture over the opening range. If pad rotation/arc motion is material, obtain CAD/linkage measurements and replace the kinematics rather than compensating with friction.

The current YAMLab asset is `yamlab/robot/yam/arm/yam.usd`, with specifications in `yamlab/configs/robot/yam.yaml`. Inspection with Isaac's `pxr` confirms `left_finger` and `right_finger` are `PhysicsPrismaticJoint`s with limits `-0.0475..0` in the stock USD. The xdof-sim source uses mirrored slide-joint ranges of approximately `-0.00205..0.0475` and `-0.0475..0.00205` with an equality constraint. A separate preview USD now transfers xdof-sim meshes `model2__12`–`model2__17` and 29 source collision primitives into the YAMLab articulation. Its geometry, contacts, joint-command signs, aperture and pad pose still need hardware calibration; matching joint names do not establish an equivalent physical gripper.

Implement a `GripperSpec` for each type: geometry source, visual/collision meshes, joint definitions, command-to-aperture map, TCP/pad frames, force/speed limits, contact filters and camera mount. Define a common 14-component arm/gripper interface, but calibrate each gripper's normalization independently. Preserve raw demonstration commands. A crankshaft joint command is not automatically an equivalent linear-gripper command.

**Per-environment variation:** begin with two homogeneous vectorized worker pools, one per gripper type, feeding a common rollout interface. Allocate environment instances by a seeded mixture (initial engineering default 50/50); keep each instance's topology fixed. Both types then appear in the training population without risky articulation swapping during reset. If heterogeneous assets are supported efficiently by the installed Isaac version, benchmark a single mixed pool later. Do not hide one unused colliding gripper inside each robot. Report results separately per type; current real data validates only crankshaft. Add short calibration/probe data and later real policy tests for linear before claiming transfer to it.

**Calibration sequence:** resolve coordinate/quaternion conventions and joint offsets → table/arm placement → top-camera pose → wrist hand–eye transforms → intrinsics/distortion → command/time alignment → free-space actuation → gripper response. Dataset world frame is `left_arm`; YAMLab uses a workstation world frame, so store an explicit transform. Known right-arm separation of 0.61 m is useful evidence, not permission to bypass calibration. Verify image overlays at several arm poses, including close wrist views.

Keep two separate tools: `render_state_overlay.py` may set recorded joints for geometric checks; `replay_commands.py` initializes once and lets physics evolve under commands. Never overwrite object states or robot trajectories frame-by-frame in a dynamics comparison. Existing repo `scripts/replay_data.py` is useful as a rendering reference, not evidence of dynamic fidelity.

## 7. Parameters: what to measure, fit, randomize and freeze

Tune in the order below. Do not jointly optimize every parameter against task success: many parameter combinations can compensate for the wrong model.

| Priority / group | Parameters | Identification evidence | Treatment |
|---|---|---|---|
| P0: coordinate/time contract | Joint order/sign/units/zeros; camera frames; command hold/interpolation; state/video lag, control period | Calibration poses, timestamp audit, free-space motion and reprojection | Calibrate first; freeze interface. Model residual uncertainty separately. |
| P0: contact geometry | Dish diameter/height/rim/foot/handle; bin opening/depth; tabletop; gripper pads/TCP | Calipers/ruler, clear multiview, reach and rim-contact tests | Measure/model; do not “fit away” geometry using friction. |
| P1: arm actuation | PD gains, effort/velocity limits, friction, response lag, gravity compensation | Small free-space joint/EEF sweeps at several speeds, unloaded/loaded | Fit small identifiable groups with held-out speeds/poses. Audit YAMLab high-PD and gravity settings. |
| P1: gripper | Aperture curve, closing speed, force limit, deadband/backlash, pad pose/compliance | Open/close sweep, thickness spacers, grasp/lift/slip tests per gripper | Separate calibration per type; slide approximation gets an explicit error report. |
| P1: mass/inertia | Dish/bin mass, center of mass, inertia from geometry | Weigh each physical family; controlled tipping/rotation | Measure mass; compute plausible inertia; fit only where evidence is informative. |
| P1: contact materials | Static/dynamic friction for pad–dish, table–dish, dish–dish, bin/liner–dish; restitution | Short push/slide, lift/slip, gentle release, rim/stack interactions | Use material-pair groups and simulator combine rules. Do not copy MuJoCo friction coefficients directly into PhysX. |
| P2: contact numerics | Collision approximation, rest/contact offsets, time step/substeps, solver iterations, CCD, depenetration limits | Thin-rim drop/grasp/stack regression plus convergence tests | Engineering validation, not arbitrary domain randomization. Measure quality vs throughput. |
| P2: photometry | Texture scale, base color, roughness/specular/transmission; light/exposure/white balance | Calibrated matched views, object and background crops, fixed-policy observation sensitivity | Fix cameras first. Preserve texture/lighting separation; validate clear/translucent bin behavior. |
| P2: distribution | Count/category mix, sizes, poses, nesting, clutter, bin positions, appearance/gripper mixture | Full catalog and valid-reset statistics | Fit empirical observed distribution; explicitly broaden training distribution. |
| Verifier contract | Containment tolerance, velocity/stability thresholds, dwell, contact/support evidence | Independent labels and targeted borderline physical cases | Set from measurement resolution/task meaning; version separately from physics and reward. |

Do not invent measured numeric ranges now. Store `nominal`, `fit_bounds`, `randomization_bounds`, units, source, uncertainty and calibration version. Broad physical search bounds must still be plausible; posterior uncertainty and actual instance variability define later randomization. Keep observation augmentation separate from physical variation.

**System-ID protocol:** short 2–5 s isolated probes, typically three repeats per condition. Fit on two settings and withhold a third speed/offset/load. Begin with aperture/free-space response, then sliding and grip/slip, then release/stack/rim contacts. Compare trajectories and event outcomes, not just success. Use sensitivity sweeps to choose the next informative probe. Report errors relative to real repeatability; retain multiple plausible parameter sets if unidentifiable. Keep policy/checker fixed during physics repair. Passive videos alone will not identify grip force or all contact coefficients.

**First-deployment closed-loop video ID (defer real probes until deployment):** record synchronized top and wrist RGB, commanded/measured joints and gripper aperture, and any available torque/current/force signal. Calibrate cameras to the table/bin frame and verify video-to-state timing. For each naturally occurring slip, release, or impact, track the object and its support surface over multiple frames with pose uncertainty; explicitly label hand separation, contact pair, occlusion, wall/rim hits, and whether a liner is present. Reject an event if the object is hidden during the decisive motion or the contact mode is ambiguous. Replay the measured support motion with frozen geometry/control, sweep pairwise static/dynamic friction and restitution, compare trajectories and event times, and validate the retained parameter interval on a different interaction. If the fit changes drastically with plausible geometry or camera perturbations, repair those first and retain the prior. Weigh physical objects during the first deployment measurement session, or use a separately calibrated load/torque signal; RGB free fall or simple sliding cannot determine absolute mass. Preserve measurements, uncertainty, source clip/time, contact pair, and held-out error in the asset catalog. The current five-episode [interaction audit](../real2sim/reports/system_id/interaction_identifiability_audit.json) contains no accepted real object fit.

## 8. Directory and data contracts

`real2sim/` is the construction/validation package. The tree below describes the intended organization; some directories and scripts already exist, while others are specifications rather than runnable commands. The current output index is [here](../real2sim/output/README.md).

```text
src/mvp_dish/
├── docs/
│   ├── mvp_design.md
│   ├── discussion.md
│   └── real2sim_execution_plan.md
└── real2sim/
    ├── README.md
    ├── configs/                 # paths, task contract, coverage, grippers, fitting, rendering
    ├── manifests/               # episodes, splits, asset registry, versions, dependency lock
    ├── assets/
    │   ├── external/            # source references; bulk datasets remain on NFS
    │   ├── objects/             # plate/, bowl/, cup/, bin/, distractor/ instances
    │   ├── robots/              # crankshaft/, linear/ USDs/specifications
    │   ├── materials/           # tabletop, dish decoration, bin, wall; train/heldout IDs
    │   └── scenes/              # reusable background templates and calibrated anchors
    ├── adapters/               # ABC data, SimFoundry, existing assets, action/robot bridges
    ├── envs/                   # task registration/config, reset sampler, observations, verifier
    ├── scripts/                # thin CLI entry points for stages R0–R8
    ├── tests/                  # asset/contact, reset, replay, verifier, isolation regressions
    ├── cache/                  # frame crops, masks, embeddings, reconstruction intermediates
    ├── runs/                   # immutable per-run outputs and timing/token records
    ├── reports/                # catalogs, inspection sheets, coverage and validation results
    └── vendor/                 # pinned external checkouts, not copied into runtime package
```

Each `assets/objects/<category>/<id>/` holds source references, visual mesh/textures, collision components, `<id>.usd`, dimensions/mass/material metadata, and validation results. Use meters, kilograms, seconds and declared axis conventions; convert source units once. No episode-specific duplicated meshes. Store downloaded and future large datasets under `/nfs_us/david_chen/dataset/` with project manifest paths/content hashes; do not commit raw videos, downloaded repositories, model weights, caches or rollout files. Small curated reports and reference sheets can be versioned.

Minimum machine-readable records:

- `EpisodeRecord`: source path/ID/hash, session/split, streams and timing map, attributes, cataloged targets/distractors, evidence frames and uncertainty.
- `AssetRecord`: physical/geometry/appearance IDs, source/license/hash, dimensions, collision recipe, materials/mass, reconstruction method, validation status and evidence.
- `SceneRecipe`: gripper type, target IDs/count, bin/liner/background/material IDs, poses/support relations, calibrated camera/controller version, seed, distribution class and constraints.
- `ProbeRecord`: hypothesis, real setup, command sequence, measured response, repetitions, fit/holdout allocation, uncertainty and operator time.
- `RunRecord`: input artifact hashes, code/model/config versions, outputs, costs, gate results and parent run. Changed inputs invalidate dependent outputs.

## 9. Implementation sequence and script specifications

Implement a thin vertical slice before scaling asset generation. Each stage emits a report and has a concrete gate; initial numeric gates below are **proposed engineering targets**, not achieved results.

| Stage / dependencies | Scripts/modules to write | Input → output | Completion gate |
|---|---|---|---|
| **R0: contracts + inventory** | `scripts/index_delivery.py`, `scripts/audit_timing.py`; `adapters/abc_delivery.py` | Raw files → `episodes.jsonl`, timing anomalies/maps, setup groups, split manifest, confirmed task contract | All 90 indexed; missing/invalid fields explicit; sampled command semantics and timing mapping checked; holdouts fixed before fitting. |
| **R1: compact coverage catalog** (R0) | `scripts/extract_evidence.py`, `scripts/build_catalog.py`, `scripts/select_representatives.py` | Indexed development episodes → cached frames/crops/events, object/appearance clusters, representative set, unresolved queue, `coverage.json` | Every observed metadata stratum represented; dish-count/category audit completed or flagged; no unsupported claim of full object coverage. |
| **R2: reusable assets** (R1) | `scripts/index_existing_assets.py`, `scripts/pilot_reconstruction.py`, `scripts/build_dish_assets.py`, `scripts/compile_assets.py`, `scripts/validate_assets.py`; SimFoundry adapter | Catalog + source libraries/measurements → geometry/material registry, USDs and four-case pilot comparison | A representative real plate, bowl, cup and bin pass source-view silhouette/material review and contact-critical geometry tests before scaling. All requested catalog assets receive basic machine checks; asset count alone is not acceptance. |
| **R3: embodiment/calibration** (R0; alongside R1/R2) | `scripts/build_grippers.py`, `scripts/calibrate_rig.py`, `scripts/render_state_overlay.py`; robot/action adapters | Existing arm + finger sources + real evidence → GripperSpecs, USD variants, transforms and timing/control contract | Both YAM arms with the observed black crankshaft-labeled gripper first; opening/closing/pad/TCP tests and top/wrist overlays. Mark the slide-joint approximation and linear gripper as unvalidated where evidence is absent. |
| **R4: sampler + visuals + demonstration ladder** (R2/R3) | `scripts/build_scene_templates.py`, `scripts/sample_scenarios.py`, `scripts/render_preview_grid.py`, contact-only IK episode runner; `envs/scenario_sampler.py` | Registry/coverage/rig → seeded recipes, source/sim comparison views, and one-, two-, then source-complexity episode videos | Analytic and settled-scene checks, true joint-driven grasp/carry/release, all-view visual review, both-arm use where observed, and no unresolved critical contact flags. H1 human review follows this gate. |
| **R5: dynamics + identification** (R3/R4; real probes deferred to deployment) | `scripts/replay_commands.py`, `scripts/run_contact_suite.py`, `scripts/fit_parameters.py`, `scripts/compare_real_sim.py` | Existing command/state traces and eligible video events now; later short real probes + frozen scene/control setup → trajectories, fit candidates, held-out error and regression reports | No state forcing after initialization; label unidentifiable parameters as priors. A later real fit must improve withheld response beyond repeat noise without regressions and reject compensation for wrong geometry. |
| **R6: task + verifier** (start contract at R0; integrate R4/R5) | `envs/dish_bin_env_cfg.py`, `envs/dish_bin_env.py`, `envs/verifier.py`, `scripts/audit_verifier.py` | Scene/control interface + task contract → registered task, 0–1 reward, outcome traces, adversarial cases | Independent labels for valid stacks and false successes; missing/off-table/gripper-supported dishes fail; fresh unseen attacks evaluated. |
| **R7: scale + release v0** (R4–R6) | `scripts/benchmark_env.py`, `scripts/evaluate_coverage.py`, `scripts/package_release.py` | Validated task family → immutable package + performance/coverage report | Reset/contact/verifier/isolation tests per gripper; real RGB-policy throughput measured; reproduce release from manifests. |
| **R8: diagnosis/repair loop** (R7 + policy checkpoints) | `scripts/plan_probes.py`, `scripts/compare_versions.py` | Frozen `pi-x`, discrepancy reports → targeted replay/teleop request, candidate repair and promotion decision | Held-out simulator predictions, independently labeled verifier quality and real policy outcomes reported separately; same controller before/after repair. |

For R2, use the [hybrid construction/SAM 3D routing contract](../real2sim/ab_test/HYBRID_ROUTING.md): preserve physical instances, test possible cross-episode geometry reuse, fit a cheap construction, and escalate to reconstruction only for observed failures or unexpressible features. Both routes remain candidates until independent-view geometry, appearance, and compiled-contact checks pass. The [five-episode pilot](../real2sim/ab_test/hybrid_batch_02/REVIEW.md) shows why routing and rendered interaction must be reviewed separately.

### H1: Asset and Demo Quality Review

H1 is the **mandatory human check once per task adaptation**, after agent-led construction and self-review and before treating an early simulator as ready for broad data generation. It covers representative assets and complete IK demonstration quality, both appearance and physical interaction. It is deliberately **before the task verifier**. H1 checks below are diagnostic quality gates, not reward code or a substitute for the independently audited R6 verifier. Initial masses and contact coefficients may remain explicit engineering priors; no new real-robot probes are required before first deployment.

| Step | Agent-produced evidence and exit condition |
| --- | --- |
| **H1.0 Reference brief** | Inventory the ten selected episodes and choose source segments illustrating one-, two-, and three-object placement plus representative harder interactions for diagnosis. Audit object count/classes, bin and background, initial support/occlusion, action order, arm use, contacts and camera evidence. Record where source behavior is too complex for the bounded IK diagnostic and what is unknown; reproducing a full complex source episode is deferred to policy work. |
| **H1.1 First complete asset/scene slice** | Transfer representative real plate, bowl, cup and bin examples with geometry class, material cues, texture, metric scale/uncertainty, hollow interiors, rim/handle/foot where present, collision and provenance. Render in the real YAM workstation with walls, table, lighting, all relevant top/wrist cameras and the visually correct black grippers. Place source and sim crops/contact sheets side by side. Repair obvious silhouette, scale, depth, color, translucency and camera mismatch before multiplying assets. |
| **H1.2 Physics and variants** | Record provisional mass/inertia/contact priors and their sources separately from fitted values. For each observed appearance, sample bounded diameter, height and physical variants conditioned on class/material; preserve valid thickness and grasp clearance. Every variant's visual and collision dimensions agree. Run drop, rim, cavity, support and initial-scene checks on the current 40-object review set; review each unique shape class and visual outliers before H1 handoff. Later batches append to the same registry after this quality gate. |
| **H1.3 One object** | A joint-command IK policy grasps, lifts, carries, releases and settles one transferred object in the correct bin, with no object pose writes/attachments after initialization. Confirm pad/object geometry, lift caused by contact, held carry, hand separation, bin support and a proposed two-second stability dwell. Check video and measurements from all relevant views. |
| **H1.4 Two objects** | Pass the same gates for two objects, including placement order, collision-free initial layout, interaction with an already placed object and a clean arm return/transition. Do not promote a single-object clip by concatenating independent scenes. |
| **H1.5 Bounded three-object check and failure triage** | Review at most one credible continuous three-object sequence with both arms and representative shapes, including intermediate grasps, bin-rim clearance, released-object support and no disturbed prior placements. A final frame with everything inside the bin is insufficient. If harder source-like episodes fail, inspect representative clips for asset, physics, scene, policy, or diagnostic-proxy issues; stop IK tuning once the failure is mainly policy complexity. |
| **H1.6 Autonomous review, then human check** | For each candidate, write an immutable recipe/seed/asset manifest, full top and wrist videos, source/sim comparisons, geometric/contact diagnostics, failure reasons and status. The agent examines the full clips, fixes critical failures and reruns without user correction. Only a clean review bundle goes to the user for the one planned asset-and-demo quality judgment. If evidence is missing or a bounded repair loop cannot pass, report H1 as **not ready**, with the exact blocker; do not relax a threshold merely to pass. |

The H1 review bundle is a short index with source episode links and selected frames, an asset gallery including shape/material/provenance and uncertainty, the one→two/three-object IK checks and representative failed-run diagnostics, per-episode contact and visual pass/fail tables, configuration hashes and remaining risks. Automated gates should catch intersections, unsupported lift, early drops, missed releases and unstable end states. Internal visual review compares matched top/wrist views for object silhouette and relative size, interior/depth, decoration, material response, bin shape/translucency, walls, gripper silhouette and motion continuity. A numerical diagnostic that contradicts a plausible video must be investigated and either fixed or justified with recorded evidence; it is not silently ignored. The human should be able to judge both “does this look like the delivered scene?” and “does this interaction look physically credible?” without searching output folders. A rejection returns to H1 repair and requires a new review of the changed bundle. No piecemeal permission or status request is part of ordinary H1 iteration.

**Verifier lesson from the three-object black-bowl attempt:** a brief, contact-driven nudge before finger closure is not itself a task failure. The old diagnostic rejected a successful placement because the bowl rose 16 mm during approach; video and later checkpoints showed a blocked grasp, sustained lift/carry, release, hand separation and settled bin containment. Keep pre-closure motion as an explicit review warning. The future R6 verifier should judge support and final task state with trajectory evidence, and its labeled positive set should include successful pickups with harmless approach motion. Do not use a fixed no-motion-before-closure threshold as the task reward.

### Revised first implementation batch

1. R0/R1: index the delivery, audit timing and build a compact catalog; extract the H1 reference brief from selected full events, not sparse frames alone. Keep the larger 90-episode coverage/holdout plan for later scaling.
2. R2/R3: build the first real-derived plate, bowl, cup and bin slice with the observed YAM crankshaft-labeled embodiment, both arms and top/wrist alignment as far as the delivery supports. Record calibration uncertainty. Complete visual and contact checks on that slice before broad asset generation.
3. R4/H1: run and repair one-object, then two-object, then at most one representative three-object IK episode. Preserve harder failures as diagnostics; accept only contact-driven demonstrations with no critical flags and source/sim visual comparisons. Stop IK tuning once the middle level is credible.
4. Present the H1 bundle for the planned human asset-and-demo quality check. Record approval or specific defects. Do not label current provisional videos as H1 passed.
5. After H1, broaden from the selected reference episodes toward full observed asset/scene coverage and constrained resets. R5 can refine dynamics using identifiable evidence. R6 verifier implementation and audit occur later as a separate milestone; package environment v0 only after R5/R6 gates.

### Acceptance details

- **Geometry/calibration:** propose ≤5 mm coarse dimension error and ≤2 mm at grasp-critical rims/pads where measurement supports it; representative landmarks ≤3 pixels median at 640×480. Report tails and all camera poses. Revise targets from measurement uncertainty before fitting, not after seeing results.
- **Reset robustness:** test at least 1,000 seeded resets across count/category/bin strata for each gripper, recording acceptance/retry rate. No accepted reset with deep penetration, missing targets or unsupported objects. Stable object contact is allowed; zero contact everywhere is not a valid requirement for stacks. Fail loudly after bounded attempts.
- **Dynamics:** test at least rim grasp/lift/release, cup side/handle contact, bowl/plate nesting, sliding, bin collision/motion, off-center release, slip and recovery. Compare predicted trajectories/events against repeated real probes. Include deliberately failed interactions.
- **Verifier:** above-rim stacks are valid when supported inside the bin footprint. Use full dish geometry, including handles, and bin-frame geometry/support relationships. A dish center inside is insufficient. Reject gripper-held stacks, table-supported bridge states, missing/teleported targets and transient passage. Adjudicate ambiguous contact/support evidence; do not silently label it success. Emit reward 1 once after completion dwell; otherwise 0.
- **Vectorization:** verify collisions, resets and sensors do not leak across environment origins; observe both gripper variants correctly. Benchmark at increasing pool sizes with three cameras, then with the intended frozen VLA feature extractor. Measure step latency, VRAM, contact overflows, rendering and policy costs; report stable capacity rather than a physics-only FPS figure.
- **Promotion:** distinguish `asset_candidate`, `geometry_passed`, `sim_contacts_passed`, `H1_human_reviewed`, `real_probes_passed`, and `policy_transfer_tested`. Record H1 rejection and unresolved flags explicitly. A rendered gallery or successful scripted grasp does not imply the later labels.

### Reusing H1 for another task

Keep the workflow and report schema, but supply a task-specific adapter: target/receptacle classes, observed material and shape axes, robot/gripper and camera frames, contact primitives, permitted supports, source demonstration structure, and where a bounded one→two/three-object diagnostic should stop. The asset compiler, seeded parameter sampler, scene preflight, IK runner, source/sim comparison sheets, failure taxonomy and human review format are reusable. Do not copy this dish task's geometry thresholds, bin-containment checks or object-count target into another task without revising that adapter.

## 10. Deferred measurements and unresolved evidence

Do not require a new real-robot probe to complete H1. Use the delivered episodes, existing assets and explicit uncertainty; if a measurement cannot be inferred, leave it provisional. At the **first deployment**, plan a compact asset/rig measurement session rather than 90 replacement demonstrations:

1. Inventory all dish and tray physical instances; dimensions/mass; interior/underside/handle views with a scale reference. Confirm which apparent liners and decorations are separate objects.
2. Record each gripper at several apertures with pad landmarks and spacers; obtain available CAD. Check whether the crankshaft slide approximation preserves pad pose over usable openings. Measure wrist mounts and robot joint/camera timing.
3. Run short isolated probes per representative physical material/geometry family: free-space motion, close/open response, push/slide, grasp/lift/slip, gentle placement and stacking. Add cases only when a competing model hypothesis requires them.
4. Independently label verifier boundaries: valid above-rim stack, handle protrusion, dish resting on rim/table, gripper support and partial release. Include valid alternatives as well as failures.

The confirmed success/gripper choices above are resolved. Exact count range, unique asset inventory, wrist calibration, gripper transmission fidelity, source-model/asset rights, and fitted parameter ranges remain **measurement tasks**, not reasons to invent defaults. First complete the source-episode inventory and visual calibration possible from the delivery; defer new physical measurements to deployment. Linear-gripper real validation needs additional evidence because all delivered metadata indicates crankshaft. Future mixed sim/real rounds retain the MVP's initial operator-time allocation (40% short replay, 30% guided teleop, 30% policy tests), adjusted transparently by diagnostic value.

## 11. References and local reuse points

- [MVP design and policy/diagnosis loop](mvp_design.md); [broader discussion](discussion.md); [H1 milestone reflection](real2sim_milestone_reflection.md).
- [SimFoundry paper](https://arxiv.org/abs/2606.28276); [official repository](https://github.com/NVlabs/SimFoundry); [pipeline documentation](https://github.com/NVlabs/SimFoundry/blob/9e34ebefcd020583fbb755a8b57268dce78eca26/scripts/pipeline/README.md). Component availability was inspected; no local reproduction claimed.
- [YAMLab asset/download instructions](../../../README.md); [download helper](../../../scripts/download_data.py); [asset helpers](../../../yamlab/utils/assets.py).
- [Robot specification](../../../yamlab/configs/robot/yam.yaml); [YAM articulation configuration](../../../yamlab/robot/yam/yam.py); [scene construction](../../../yamlab/envs/yam_bimanual_scene.py); [material/lighting configuration](../../../yamlab/domain_randomization/configs.py).
