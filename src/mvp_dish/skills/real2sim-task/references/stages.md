# Stage execution procedures

These are operational requirements for the applicable stage. Implement missing adapters; do not assume all generalized automation exists in the dish prototype.

## S0 — source evidence and task contract

- Inventory episode IDs, camera streams, robot commands/state, timestamps, calibration, setup metadata and missing fields. Check frame count versus acquisition time; video playback time is not necessarily robot time.
- Select complementary observations using metadata variation, motion/gripper events and visibility. A close command is not proof of grasping. Track source frame/time/camera for every crop and mask.
- Establish fit/review/holdout groups before tuning, respecting sessions and shared assets. Separate known-asset evaluation from genuinely unseen-asset claims.
- Draft target inventory, valid alternatives, final-state semantics, timing requirements and unknowns from task instruction plus demonstrations. Successful demos alone do not enumerate failures.
- Output source manifest and contract. H0 reviews semantics; known decisions need no reconfirmation.

## S1 — assets and scene

1. Assign provisional physical-instance IDs before grouping geometry. Inspect overlaps/stacks using motion or separated views. Preserve masks/crops and uncertain links across episodes.
2. Gather top/interior, side/oblique and lifted/underside evidence where available. Mark unseen regions. Request a targeted capture only when collection is in scope; otherwise preserve a blocked feature or provisional model.
3. Reuse a known geometry only when new views support it. For new geometry, choose fitted construction when expressive enough; otherwise use a reconstruction backend such as SAM 3D. Honor user-mandated methods or paired comparisons. Category names and top-view IoU alone cannot choose acceptance.
4. Batch inference and cache by source/mask, backend, weights and configuration. Retain source separation, seed, model and scale provenance. Keep reconstruction dependencies separate from simulator dependencies.
5. Compile in metric units with declared axes and functional frames. Preserve visual mesh/materials; build collision separately. CoACD is a useful compound-convex route, not a guarantee of open cavities or handles. Assign estimated mass/inertia/contact values with units and provenance.
6. Audit USD references/textures, bounds, physical schema, cavity/opening/contact regions and visual/collision discrepancy. Compare sources and simulator renders in complementary views; withhold views from fitting where possible. Report unknown geometry separately from passing observed features.
7. Run gross support/contact smoke checks and bounded diagnostic interactions. Do not spend asset-review time perfecting a scripted policy. Record success or failure, telemetry and likely cause; never teleport objects during a claimed contact-driven interaction.
8. Publish only the reviewed set in an active catalog. New appearance may share accepted geometry. Keep rejected candidates separate. H1 inspects every new asset's gallery and the risky geometry/contact cases.

For generalization, change the representation and probes as needed: thin vessels, articulated mechanisms and deformables are not interchangeable. Background appearance can be visual-only only where physical contact is irrelevant. Preserve the robot/workstation setup and verify gripper/contact/camera compatibility.

## S2 — outcome verifier

- Define independent predicates from the confirmed contract. Require requested instance IDs, evidence provenance, and a per-predicate pass/fail/unknown. Give malformed input a separate error status. Aggregate failure before unknown before pass; do not silently count unknown as a measured failure or success.
- Keep reward emission separate from outcome evidence. Grasp style, IK convenience checks and asset verification are not task predicates unless explicitly required by the task.
- Implement an evidence adapter from actual simulator measurements. Document proxies, contact filters, sampling rate, dwell history and local functional frames. Read measurements at the relevant final time; stale release flags cannot certify later states.
- Build positive alternatives and negative/boundary cases. Freeze the checker, realize the claimed state in simulation, save raw telemetry separately from checker inputs, and record expected outcome independently. For history-dependent failures use a short transition. Replay suspect states in a fresh process.
- Route disagreement: wrong semantics → human adjudication; wrong measurements → adapter repair; impossible contact → simulator repair; wrong decision on valid evidence → verifier repair.
- Rerun regressions and fresh cases after repair. H2 confirms semantics/tolerances and hard cases. Do not reuse mixed-dish containment/orientation/stability constants as defaults for another task.

## S3 — reset manager

- Sample identities/count/background and physical configuration once. Derive reproducible per-environment seeds. Record realized counts/classes and any requested-class fallback.
- Sample poses within actual support/workspace constraints, using bounds that include handles and protrusions. Allow intended support contact; disallow initial interpenetration. Add task-specific reachability/capacity checks or explicitly state when they are not established.
- CPU checks are preflight. Reopen authored geometry and validate simulator settling, contact, drift and robot/station compatibility. Missing decisive telemetry is not a valid reset.
- On failure retry poses for the same selection, up to a declared bound. Report unresolved selections instead of redrawing easier objects. Record requested versus accepted distributions and rejection rates.
- Batch adapters must retain environment IDs, offsets and isolation. Reset validity remains independent from task outcome.
- H3 receives seeded montages covering rare/large assets, count extremes, boundaries and backgrounds, plus failure statistics. Require re-review when the supported distribution materially changes.

## S4 — fixed VLA deployment in simulation

- Record checkpoint/config/normalization, prompt, camera ordering, resolution, color/preprocessing, proprioception and action semantics. Verify joint order/sign/units, gripper mapping, limits, controller rate and action chunk timing.
- Match camera mounts to the actual gripper and render the same views the model consumes. Review source/sim pairs before tuning physical response. A convenient camera offset or focal warp is an approximation to record.
- Run short instrumented rollouts first. Preserve command/state traces and verifier evidence; final-state geometry should not be inferred from a filename or policy report.
- Use a persistent model service and batched simulator cameras where supported. Validate server batch plans/shapes and keep request shapes stable. Distinguish model inference latency from end-to-end camera/physics/encoding time.
- Capture contact-rich review episodes densely even if production runs use sparse rendering. Save seeds, reset scene, applied physics, camera/control settings, policy identity, video, evidence, stop reason and outcome.
- H4 reviews interface alignment. A checkpoint or GPU service unavailable at runtime is a scoped blocker; do not substitute a scripted controller and call it VLA evaluation.

## S5 — diagnosis and delivery

- Classify discrepancies before editing: source evidence, identity/geometry, collider, camera/control, physical parameters, reset, verifier, or policy behavior. Use short informative probes rather than full policy retries where possible.
- Freeze checkpoint and task contract for simulator comparisons. Version candidate changes separately; use matched seeds/cases and repeated runs for stochastic policies. Check held-out predictions and regressions, not only success-rate gains.
- Real data is required to establish physical calibration or real-transfer improvement. Simulator-only parameter fitting remains a hypothesis. When authorized physical experiments are needed, prepare exact setup, commands, repetitions, measures and stopping criteria for the operator; this skill alone does not authorize operating hardware.
- H5 receives a reproducible release manifest, supported coverage, verifier limitations, representative successes/failures/unknowns and remaining evidence gaps. Scope the release as simulation construction, simulator validation or real-transfer validation according to actual evidence.
