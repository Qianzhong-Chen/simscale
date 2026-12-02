# Real-to-sim method: mixed-dish MVP and reuse across tasks

**Reflection on the delivered implementation, inspected 2026-10-27.** This document records the adopted method, its automation boundaries, and the human review gates needed to apply it to another task with real demonstrations. It covers assets, task-outcome verification, reset management, and VLA deployment/sim–real discrepancy mitigation. RL training and `policy/rsl_rl` / `policy/alphanist` are outside scope and were not reviewed.

The delivered method is **a source-traced asset catalog feeding a seeded reset manager, a fixed VLA observation/action interface, and an independent outcome verifier**. Asset generation combines fitted construction with SAM 3D mesh reconstruction. Geometry, collision, appearance, reset validity, and task success have separate checks. Human review resolves identity, shape fidelity and task meaning; scripts handle repeatable generation, compilation, sampling, rollout and reporting.

The inspected NFS catalog contains **92 manipulated-object records: 63 fitted-construction and 29 SAM 3D**, plus **nine SAM 3D bins**. These are catalog records, not a claim of 92 independently measured physical instances or complete coverage of the original videos. The final runtime uses meshes/USD and Isaac Lab, with shared YAM station/robot components. Blender is an optional repair tool, not a required stage in the delivered reconstruction path. No 3DGS runtime is used.

## Workflow and human checkpoints

```mermaid
flowchart LR
    D["Demos + task intent"] --> A["Assets\nHuman H1"]
    D --> V["Outcome contract\nHuman H0 / H2"]
    A --> R["Reset manager\nHuman H3"]
    R --> P["VLA deployment\nHuman H4"]
    V --> P
    P --> F["Diagnose + repair\nHuman H5 release"]
    F --> A
    F --> V
    F --> R
```

Build the outcome contract alongside assets; do not wait for a successful policy to define success. Each human checkpoint receives one compact evidence bundle after the agent has completed its own checks. Ordinary repeated runs need no human intervention. Reopen the relevant checkpoint when the task meaning, embodiment, geometry family, verifier, or supported distribution changes.

| Gate | Agent prepares automatically where supported | Human checks and decision |
|---|---|---|
| **H0 — task and evidence contract** | Dataset inventory, camera/action schema, representative start/end states, coverage gaps and proposed valid outcomes | Confirm targets versus distractors, acceptable final arrangements, supported task scope and missing measurements. Freeze semantics before scoring policies. |
| **H1 — asset release** | Source/mask/render comparisons, geometry and collider views, structural audits, contact checks and unresolved list | Confirm physical-instance separation, shape/appearance fidelity, metric plausibility and contact-critical features. Inspect every new asset visually; reuse prior review for unchanged geometry. Reject or retain uncertainty where footage is insufficient. |
| **H2 — verifier release** | Predicate-level results, valid alternatives, hard negatives, simulator-backed adversarial cases and regression results | Independently label the boundary cases. Confirm tolerances reflect task meaning rather than policy convenience. Resolve contradictions; missing evidence remains unknown. |
| **H3 — reset distribution** | Seeded first-frame contact sheets, count/type/background coverage, CPU and Isaac validation reports, failed selections and retries | Check scene plausibility, workspace/accessibility, clutter and omissions. Approve a distribution, not one attractive reset. |
| **H4 — VLA interface alignment** | Real/sim camera pairs, joint/gripper mappings, timing settings, short policy clips and full verifier evidence | Check the policy receives the intended views/state and executes the intended commands. Review camera/gripper discrepancies before interpreting policy failure as an asset problem. |
| **H5 — delivery / repair promotion** | Fixed-policy comparisons, representative successes/failures/unknowns, versioned settings, supported coverage and limitations | Decide whether the environment is useful for the declared scope. Require physical evidence before claiming real prediction accuracy or closing the sim–real gap. |

## 1. Asset generation

### Adopted method

**Input:** real RGB demonstrations and metadata, selected source observations/masks, known robot/station geometry, and explicitly marked dimensional/physical priors. The MVP delivery has 90 episodes with command/state arrays and multiple cameras. The unit of reconstruction is an object observation or geometry hypothesis, not an entire episode replica.

1. **Select and separate source instances.** Review sparse frames and useful interaction moments, retaining episode/camera/frame provenance. Give potentially distinct objects separate IDs. A visible stack must not become one reconstructed object. Deduplicate only when the observed shape supports sharing; an unresolved match is not permission to merge. New episodes can contribute evidence or appearance variation without requiring new geometry.
2. **Choose a reconstruction route.** Use fitted construction when its representation can explain the observed shape; use SAM 3D for geometry that requires a free-form candidate. Final choice follows source/render and collision review. The route is not determined solely by “plate,” “bowl,” or “cup.”
3. **Compile a simulator asset.** Normalize axes and scale, preserve appearance, build collision, assign physical priors, and export USD. Store the source, method, bounds and uncertainties with the asset.
4. **Review geometry and interaction separately.** Render every candidate and compare to its source. Inspect cavities, rims, bottom profiles, handles and thin surfaces. Run structural/contact checks and short interactions as diagnostics. A successful grasp cannot override an incorrect shape; a failed grasp does not by itself prove bad geometry.
5. **Publish accepted assets in one catalog.** Runtime consumers use stable asset IDs, USD paths, local bounds and source metadata. Keep rejected/uncertain candidates out of the active catalog while retaining their provenance separately.

**Fitted construction actually used:** source foreground/top-outline fitting, superellipse outlines, swept inner/outer vessel profiles, source-cropped textures and explicit shape parameters. Heights, underside geometry, wall thickness and some metric dimensions still rely on priors or reviewed corrections. This is an evidence-guided construction backend, not a general automatic 3-D shape estimator.

**SAM 3D path actually used:** reviewed source image/mask → official mesh candidate → axis/metric normalization → USD visual mesh and appearance binding. A decimated copy feeds CoACD compound-convex collision. Structural audits, local visual-versus-collider ray checks and selected opening checks expose gross defects. Collision repairs need their own review; a cavity can be incorrectly sealed even when the visual mesh looks correct. Mass from mesh volume/material density and friction from material classes remain estimates.

**Scene and embodiment:** source-video tabletop/wall appearance becomes visual-only station overlays, retaining workstation collision geometry. The delivered VLA path uses the crankshaft-style YAM gripper visual with a sliding-joint approximation and raised pad/tip collision geometry. Do not describe the earlier proposed two-gripper randomization as part of this delivered VLA path; it installs one pinned gripper USD on both arms.

### Automation and transfer to another task

Generation, batched model inference, selective recompilation, USD auditing and gallery production are scriptable today. Source selection, masks, reconstruction routing and fidelity acceptance still contain reviewed annotations and task-specific logic. The general multiview similarity/automatic merge-split verifier described in the design documents is **not a delivered autonomous capability**.

For another task, keep the manifest → candidate → compiled asset → evidence → catalog interfaces. Replace the source selection, relevant geometry representation, scale evidence, collision strategy and task-contact checks. Do not transplant vessel assumptions to tools, articulated objects or deformables. Ask for a targeted view/measurement when an important hidden surface cannot be established from demonstrations.

**H1 review bundle:** source crop and mask; source/sim views at comparable scale; collider overlay; relevant local features; source versus inferred dimensions/materials; one contact diagnostic per new geometry family and an interaction record for each manipulated asset when commissioning the catalog. Human attention should focus on new geometry, uncertain identity and failed checks. Large inference batches do not eliminate this review requirement.

**Reflection:** the hard work is deciding what the footage supports and validating the compiled object, not merely producing a mesh. Preserve narrow bases, shallow profiles and openings at the instance level. Reusing an accepted geometry is the scalable optimization; reducing everything to a few category templates loses the evidence that matters.

Implementation references: [hybrid routing contract](real2sim/ab_test/HYBRID_ROUTING.md), [construction backend](real2sim/ab_test/team_b/build.py), [SAM USD compiler](real2sim/ab_test/team_a/scripts/compile_usd.py), [catalog organization](real2sim/scripts/organize_walkaround_assets.py), [background construction](real2sim/scripts/build_video_backgrounds.py). These paths retain their historical folder names; they are cited for the adopted components, not as a trial chronology.

## 2. Task-outcome verifier

### Adopted method

The verifier is independent of asset generation, reset sampling and the policy. It consumes **requested instance IDs plus measured episode evidence**, returning predicate-level decisions and an aggregate **pass / fail / unknown**. The batch adapter separately reports malformed-input errors. Missing evidence must not become a positive label or silently disappear from the denominator.

The delivered dish contract checks:

| Predicate | Current contract / measurement |
|---|---|
| Inventory | Every requested physical instance has a distinct final state. Repeated asset types must not share one state. Unrequested telemetry does not define task inventory. |
| Containment | Center inside the nominal bin rectangle; conservative projected local bounds may overhang by at most **15 mm**. Stacks may rise above the rim. |
| Release | No object remains held/supported by a gripper. The current VLA runner approximates this with distance from both wrist/link-6 positions to the object. |
| Stability | A two-second position/speed history; current runner checks less than **12 mm** positional spread and speed below **0.10 m/s**. |
| Support | Current runner measures upward contact force from the bin or other requested objects, excluding the table and robot from the sensor filters. Threshold is **0.05 N**. |
| Functional orientation | Declared local opening/food-facing axis may tilt up to **120°** from world up, i.e. cosine ≥ **−0.5**. Fully inverted dishware fails. |

These are task-specific operational choices, not universal robotics thresholds. Either arm, different grasp styles, placement orders and valid stacks are allowed. Grasp execution diagnostics—such as whether finger closure was blocked—are not task-success predicates.

### Verification and human review

Build independent positive and negative cases from the contract. Include valid alternative placements and boundary cases, not only obviously failed episodes. A challenge should save the simulator setup, measured telemetry, exact verifier input/output, image/video and independently expected outcome. Final-state tests suffice for static predicates; temporal claims such as later gripper re-contact need a transition. Reproduce questionable states in a fresh simulator process to rule out initialization/contact-cache artifacts.

Use the frozen verifier to establish a defect, then repair and add regressions. **H2** adjudicates semantic disagreements and confirms thresholds; subsequent automated runs replay the accepted cases. Invalid physics belongs to simulator/asset repair, missing telemetry to evidence collection, and an incorrect decision on valid evidence to verifier repair.

### Boundaries to preserve when scaling

The implemented evidence is stronger than a center-in-bin flag, but still approximate:

- Conservative bounding boxes and nominal bin rectangles are not exact mesh/interior containment.
- Wrist-distance clearance is not an episode-final finger/object contact measurement.
- Positive upward force from allowed neighbors is not a complete support graph proving a load path to the bin.
- The current stability window checks translation/speed. It does not enforce release, containment, support and orientation throughout the whole dwell, nor angular stability.

Keep these limits visible in release evidence and challenge them when a new task makes them decisive. The task contract and legacy report readers contain provisional labels; do not present them as a certified real-world oracle. For a new task, replace the outcome predicates and evidence adapter while preserving tri-state decisions, instance identity, independent adjudication and regression testing.

Implementation references: [task contract](real2sim/verifier/task_contract.json), [decision logic](real2sim/verifier/outcome.py), [episode/batch API](real2sim/verifier/vectorized.py), [challenge protocol](real2sim/verifier/challenges/PROTOCOL.md), [verifier tests](real2sim/tests/test_outcome_verifier.py).

## 3. Reset manager

### Adopted method

The reset manager certifies **initial-scene validity**, not task success. It selects one bin, a fixed or sampled object count, distinct object assets, and an optional source-derived background. Objects start unstacked with randomized XY/yaw. Sampling favors different classes before repeating one; a requested class can fall back to other classes when insufficient assets exist, so consumers must inspect the realized inventory.

1. **Select assets and physics once.** Record seed, count, instance IDs, USDs, background, bounds and per-object physics.
2. **Sample poses under explicit constraints.** Use the intersection of visible and collision tabletop workspaces; retain bin-edge clearance and conservative pairwise gaps. The current task uses 20 mm bin-edge clearance and 15 mm XY pair separation.
3. **Run CPU preflight.** Transform local bounds by pose; check workspace, support height, unique identities and separation. Bounds must enclose the authored mesh, including handles.
4. **Validate in Isaac.** Standalone validators inspect authored bounds, settling, contact, drift and full-station/home-arm compatibility. Reject missing contact evidence and invalid physical scenes rather than assuming geometric sampling is sufficient.
5. **Retry poses, not asset selection.** Retain the chosen bin, objects, count, background and physics across retries. Bounded failure returns an unresolved selection instead of quietly swapping in easier assets.

Per-instance physics overrides are authored on spawned USD references, leaving source assets intact. Source mass/friction values and tuning scales are recorded together. Priors are cached from catalog USDs and must be refreshed when those assets change. Batch packing adds environment origins and produces aligned poses, masks, asset references and physics arrays with stable environment IDs.

### Integration boundary and review

The delivered VLA runner **does integrate reset generation**, CPU preflight, spawning and settling. Some older README statements saying integration is absent are stale. However, the runner currently uses a lighter settling displacement check; it does not automatically invoke the full standalone contact/bounds/station validation loop on every evaluation reset.

**H3** reviews count/type/background coverage and a seeded montage of initial scenes, including the largest objects, handles and edge placements. Confirm access to the objects and bin: non-overlap alone does not establish reachability, packing capacity or task solvability. Report rejected selections and retry rates by asset/count; otherwise rejection can silently bias the generated distribution.

For a new task, preserve selection-locked retries, deterministic seeds and separate validity reporting. Replace workspace/support geometry and initial-state constraints. Articulated starts, stacking, tool placement or clutter require task-specific predicates; the dish reset's unstacked-table assumption must not become a universal default.

Implementation references: [sampling and CPU validation](real2sim/reset_manager/core.py), [batch adapter](real2sim/reset_manager/vectorized.py), [physics overrides](real2sim/reset_manager/physics.py), [selection-locked loop](real2sim/reset_manager/reset_loop.py), [Isaac validator](real2sim/reset_manager/reset_isaac.py), [station validator](real2sim/reset_manager/reset_station_isaac.py).

## 4. VLA deployment and sim–real gap mitigation

### Adopted deployment

The delivered entry point is [policy/eval_vla.py](policy/eval_vla.py), backed by [run_reset_policy_verifier.py](policy/vla/scripts/run_reset_policy_verifier.py). It connects heterogeneous reset scenes to a served OpenPI VLA and the common verifier. The inspected configuration uses a task-specific π0.5 checkpoint; checkpoint training is not part of this method.

- **Observations:** three 640×480 RGB views, 14-value bimanual proprioception and the task prompt, processed through the checkpoint's normal input transforms. Privileged object states feed verification, not policy observations.
- **Actions:** 14 joint/gripper targets, executed at 30 Hz with four physics steps per command. Joint limits and per-command motion clamps are applied. Action chunks are configurable up to 50 steps.
- **Parallel execution:** one Isaac Lab scene with environment origins, heterogeneous assets and tiled cameras. The server batches observations, optionally caps model batch size, and pads its final microbatch to keep the compiled shape stable. Completed environments remain in a fixed-size request while their policy execution/recording stops.
- **Evaluation:** per-environment time limits can scale with object count; verifier pass ends an episode early. Save initialization, applied physics, verifier evidence, result, video and timing reports per environment.
- **Rendering:** dense capture is appropriate for interaction review. Sparse rendering reduces overhead but is not sufficient evidence for transient contact or release behavior.

Use explicit command-line options and the saved `eval_config.json` as the run contract. Current wrapper defaults differ from older README prose: the inspected wrapper defaults to maximum one object, 40 seconds per object, and mass/static/dynamic factors **0.65 / 1.20 / 1.20**. These are mutable settings, not universal recommendations or measured physical properties.

### Adopted gap-mitigation method

**Align the interface before adjusting physical parameters.** The final implementation carries source-camera intrinsics, pinned camera mounts, source-derived appearances, gripper visual/contact corrections and bounded per-object mass/friction overrides. All are part of the environment configuration and must be recorded alongside a fixed policy checkpoint.

| Discrepancy | First check / repair | Evidence for review |
|---|---|---|
| Wrong target/view or wrist occlusion | Camera frames, intrinsics, mount versus gripper mesh, observation ordering and preprocessing | Matched real/sim top and wrist views at known arm poses |
| Commands yield different motion | Joint order/sign, gripper normalization, action rate/chunk length, target clamps and controller settings | Command/state traces and short motion segments |
| Early contact, missed rim, slip or carry failure | Visual versus collision geometry, fingertip extent, aperture, then bounded physical parameters | Contact traces and short interactions; do not tune friction to hide wrong geometry |
| Changed outcome score | Contract/evidence version and predicate results | Independently reviewed final state and dwell, not a success-count change alone |
| Serial/vectorized disagreement | Observation parity, camera rendering/cropping, seeds and stochastic action sampling | Same scene/config through both execution paths |

The delivered gripper uses pad/tip collision approximations and fixed pad friction; these are not measured hardware calibration. Wrist-camera placement also includes a visual-clearance adjustment. Tiled rendering uses a common wide field of view with per-environment image warping to approximate different focal lengths; this does not establish full distortion/principal-point calibration. The bin is kinematic in the integrated runner to permit filtered support measurements, so bin motion is outside that runner's modeled behavior.

**H4** reviews these observation, embodiment and timing assumptions before accepting a policy evaluation. **H5** reviews simulator changes using the same policy and scene distribution, with verifier semantics held fixed. Keep camera, geometry/contact, physical-parameter and verifier changes separately attributable. A higher simulated success rate alone is not evidence of a more accurate simulator.

The inspected implementation supports deployment **of the VLA in simulation** and practical gap mitigation. It does not, by itself, establish a completed physical-robot deployment or quantified sim-to-real gap closure. For future tasks, extend the same loop with matched physical policy tests and short targeted command probes; validate repaired predictions on cases withheld from fitting. These are release requirements for a real-transfer claim, not results already established by this code review.

## 5. Scaling the adopted method

Retain four stable interfaces: **asset catalog → reset scene → policy observation/action adapter → instance-keyed verifier evidence**. A new task should change task data and the necessary geometry/semantics, not fork the entire pipeline.

| Reusable component | Task-specific input to replace |
|---|---|
| Source manifests, staged candidate jobs, USD compilation, galleries | Instance selection/masks, scale evidence, reconstruction representations and critical-feature checks |
| Tri-state verifier and batch API | Outcome contract, functional frames, measurement adapters and independently labeled boundary cases |
| Seeded selection, bounded retries, packing and reports | Valid-state constraints, workspace, distributions, object/support relationships |
| Batched VLA transport and rollout recording | Checkpoint, observation/action conventions, embodiment, cameras, control timing and supported scope |

Automate repeated work and expose exceptions in compact review bundles. Cache approved source observations, reconstruction outputs and compiled assets; rebuild affected derivatives when inputs change. Use manifests and selective IDs to avoid reprocessing an entire dataset. The existing scripts support portions of this workflow, but many source selections, polygons, repairs, paths and routing decisions remain task-specific. Generalizing those into configurable jobs is the next engineering step—not a capability to assume already exists.

For each release preserve source IDs, catalog/version, geometry and physics provenance, reset settings/seeds, camera/control configuration, checkpoint, task contract, verifier tests, outputs and unresolved limits. Prefer immutable versioned asset locations: a shared NFS path edited in place can silently change another machine's evaluation. Human approvals should identify the exact artifact versions and supported scope.

Storage conventions:

- Source/downloaded datasets: `/nfs_us/david_chen/dataset/`.
- Generated asset bundles: `/nfs_us/david_chen/yamlab_assets/mvp_dish/`.
- Rollout/review artifacts: `/nfs_us/david_chen/yamlab_output/mvp_dish/`.
- Code, contracts and documentation: `src/mvp_dish/`.

The main reusable lesson is **separation of evidence and decisions**: a plausible mesh is not validated geometry; a valid reset is not a solvable episode; a grasp diagnostic is not task success; a simulator success gain is not real-transfer evidence. The practical scalable workflow is automated production and regression checking, with explicit human review at source semantics, asset fidelity, verifier boundaries, reset coverage and deployment acceptance.


## Executable agent skill

Use [real2sim-task](skills/real2sim-task/SKILL.md) to execute this method. Its stage procedures, review requirements and implementation map are bundled with the skill. The run-record helper initializes evidence and gate tracking; reconstruction/simulation execute through the stage-specific tools and adapters.

Example invocation:

> Use $real2sim-task to build a simulator task from demonstrations at `<dataset path>`. Use `<task root>` for code. Start with the source audit and assets, prepare the H0/H1 review bundles, and continue independent preparation while awaiting review. Exclude RL.

The skill is registered locally through a link in the Codex skills directory; the maintained source stays under `src/mvp_dish/skills/real2sim-task`.
