# Evidence-driven asset generation and verification

Status: design recorded from the 2026-10-14 discussion; this document does not claim the proposed checks are implemented or passed. Applies across tasks, starting with the mixed-dish MVP. See [execution plan](real2sim_execution_plan.md) and [H1 review contract](real2sim_h1_review_contract.md).

This is the **asset verifier**: it assesses reconstruction fidelity, geometry sharing and coverage. It is distinct from the **task-success verifier**, which decides whether a policy completed the task. Asset verification supplies evidence to the task verifier but cannot replace it.

## 1. Requirement and correction to the earlier pipeline

The pipeline must discover geometry variation from videos without the user enumerating object types or repeatedly identifying missing details. Category coverage is insufficient: a narrow-base bowl and a wide-base bowl can have different stability and grasp behavior; a nearly flat, thin plate must not become a generic plate with a raised wall.

**Each potentially distinct physical object gets its own provisional record. Category labels help retrieval, but do not authorize sharing a mesh.** Shared geometry requires supporting evidence. Unknown or hidden geometry remains uncertain, rather than being silently replaced with a category default.

The earlier category/embedding-driven clustering and representative review can merge distinct shapes too early. Replace that acceptance logic with:

**Discover instances → collect complementary views → propose geometry → validate against evidence → permit sharing → check coverage and interactions.**

Efficiency comes from reusing accepted geometry, not from discarding shape variation. Shape diversity should first reproduce observed distinctions. Arbitrary parameter randomization is an augmentation, not evidence that the delivery's geometry was recovered.

## 2. Records and reversible hypotheses

Maintain separate identifiers and links:

| Record | Meaning |
|---|---|
| Observation | One object occurrence: episode, camera, frame/time, mask/crop, visibility, calibration and uncertainty. Preserve original evidence. |
| Physical-instance hypothesis | Observations believed to depict the same actual object. Within-episode tracking is stronger evidence than cross-episode appearance similarity. Links carry confidence and can be reversed. |
| Geometry hypothesis | A shape and metric scale, with source evidence, parameterization or mesh, unresolved regions, and validation results. Multiple physical instances may share it. |
| Appearance | Decoration, color, texture and material hypotheses. Similar decoration does not prove identical geometry; different decoration does not prove different geometry. |
| Compiled simulator asset | Visual mesh, collision representation, frames, mass/inertia priors, materials, and import version. Validate independently of the reconstruction source. |

Never erase observations when merging hypotheses. A split or merge records its evidence, prior membership, affected assets and downstream checks. Distinguish physical identity from geometric equivalence: these are separate decisions.

## 3. Evidence selection and bottom-up discovery

Initial sparse frames support scene discovery, not complete shape reconstruction. For each provisional instance, search existing footage for complementary geometric evidence:

- Top/interior: opening, cavity, rim and planform.
- Side/oblique: height, wall slope, curvature and thinness.
- Lifted/tilted: bottom radius, underside, foot ring and thickness.
- Interaction: handle clearance, grasp surfaces, rim contacts and support transitions.

Use tracking and motion/gripper events to propose views; do not assume each close event is a grasp. Combine views across cameras and episodes only when identity is sufficiently supported. Jointly check pose and geometry; camera error, occlusion and segmentation error can mimic shape differences.

Generic comparisons of observed/rendered contours, surfaces, openings and contact regions should reveal unexplained differences **before** a human supplies a name such as “bottom radius.” A repeated residual near the base is a discrepancy to investigate. The agent interprets it and chooses a richer representation, new candidate, or more evidence.

Attribute schemas help explain and organize findings, but must not limit what can be detected. Dish-specific measurements include base/opening ratio, height/width, rim thickness, wall profile, handle opening and foot ring. Future tasks can introduce new local features, free-form shapes, articulated mechanisms or deformable representations.

## 4. Reconstruction backend selection

Expose a common candidate-generation interface rather than tying the catalog to one tool:

| Route | Use and acceptance condition |
|---|---|
| Existing-asset retrieval | A candidate explains the observed geometry within declared tolerances. Category similarity alone is insufficient. Respect current milestone restrictions on asset sources. |
| Procedural fitting | The representation can express the observed shape. Fit evidence, not a generic class template. |
| SAM 3D or another reconstruction backend | Generate candidates for general/irregular geometry; validate inferred surfaces and scale independently. |
| Additional capture, scanning or CAD | Resolve hidden/contact-critical geometry when existing evidence is insufficient and collection is in scope. |

For dishware, fit inner and outer profiles, including curvature, bottom radius, rim and foot. Permit almost-zero plate wall height. If the representation cannot explain the evidence, change representation rather than forcing the observations into it.

SAM 3D Objects predicts shape, texture and layout from a masked object in a single image. It is a candidate generator, not an asset-verification authority. The official quick-start exports splats; any adoption here must verify a mesh-only output path consistent with the project's **no-3DGS** requirement. No local SAM 3D benchmark is claimed. [Official repository](https://github.com/facebookresearch/sam-3d-objects).

Pilot reconstruction methods on difficult observed examples: narrow-base bowls, nearly flat plates, handles, and translucent trays. Compare geometric fidelity, contact defects and total effort. A tool change cannot fix incorrect identity grouping or weak acceptance criteria.

## 5. Shared-geometry verification: too coarse or too detailed?

For a proposed group, compare two hypotheses:

- **Shared:** one geometry explains the observations, allowing independently justified poses and appearance differences.
- **Separate:** separate geometries are needed to explain them.

Fit on one set of views and compare predictions on additional views withheld from fitting. Preserve metric-scale evidence; unconstrained scaling or pose adjustments must not hide genuine geometric differences.

| Evidence | Action |
|---|---|
| Shared geometry explains the available complementary views within measurement uncertainty | Permit geometry sharing; retain physical-instance records. Acceptance applies only to supported features. |
| Separate geometries consistently improve held-out shape agreement beyond uncertainty | Split the geometry group. |
| Apparent differences disappear after correcting pose, lighting or masks | Retain shared geometry; record the corrected nuisance factor. |
| Available evidence cannot distinguish the hypotheses | Mark unresolved. Retrieve more informative evidence; do not treat lack of contradiction as proof of equivalence. |

Example: matching top views of two bowls cannot establish matching bases. Different side profiles can reject the shared model. Similarly, many separately reconstructed bowls with different textures may be redundant if the same geometry explains their complementary views.

Prefer the simplest asset library that satisfies fidelity requirements. Extra models should earn their complexity through supported differences. **Cost savings must never override a contact-critical discrepancy.** There is no fixed correct number of categories or universal embedding-similarity threshold.

Thresholds must reflect camera/mask uncertainty, measurement resolution and interaction requirements. Calibrate decisions on independently audited examples, including same-shape/different-appearance and different-shape/similar-appearance pairs. Do not choose thresholds merely to reach a desired asset count.

## 6. Verification layers

1. **Evidence/identity:** source traceability, masks, tracking consistency, visibility and unresolved identity conflicts.
2. **Global geometry:** multiview silhouettes, shape boundaries, dimensions, openings and depth when reliable. Reserve views for evaluation; report per-view tails rather than only an average score.
3. **Local geometry:** contact-relevant rims, bases, handles, cavities, clearances and support regions. Small features can be physically decisive despite contributing little image area.
4. **Compiled collision geometry:** check the actual simulator representation for filled cavities, sealed handles, over-thick rims, lost concavity, penetration and unsupported contact surfaces. Visual-mesh fidelity does not guarantee collider fidelity.
5. **Interaction plausibility:** relevant grasp/contact, tipping, stacking, nesting, insertion or mechanism probes. Simulation-only checks establish plausibility, not measured real fidelity; retain that distinction.
6. **Coverage:** each observed instance and supported geometric variation maps to a validated hypothesis or an explicit gap. Report extremes, rare shapes and uncertainties, not only counts of categories.

An independent review process should actively search for false acceptance: a candidate looks good from above but has the wrong base; a visual mesh is faithful but its collider fills the cup; a shared model fits most members but fails a rare thin plate. Also search for false rejection and false splits. The reconstruction output cannot serve as its own ground-truth label.

For unfamiliar tasks, infer candidate critical features from observed interaction and task requirements, then test them. Automatic feature discovery is not guaranteed; unresolved mechanisms remain explicit and may require independent inspection.

## 7. Uncertainty resolution and efficiency

Choose the cheapest evidence that can distinguish competing hypotheses:

1. Retrieve another recorded frame or wrist view.
2. Inspect a short lift/rotation/contact clip.
3. Run another reconstruction or fit a more expressive shape model.
4. When collection is in scope, request a specific measurement/capture, e.g. underside views of two bowls with a ruler.

Additional ordinary success demonstrations may not expose the missing feature. If no informative evidence is available, preserve separate hypotheses or uncertainty ranges. Do not mark the ambiguous region validated.

Batch tracking, view selection and perception; cache observations, embeddings, candidates and validation results. Reconstruct unique candidates once, then reuse accepted geometry. Route ambiguous comparisons and failed tests to the agent. Re-run only checks affected by evidence, geometry, collider or calibration changes. Record tokens, GPU time and operator effort alongside fidelity and coverage gains.

Current H1 restrictions still apply: use the selected source videos, preserve earlier batches, and defer new physical captures/probes to the authorized later stage. Record operator requests as future evidence needs rather than treating them as an automatic expansion of H1. Large datasets remain under `/nfs_us/david_chen/dataset/`; code/manifests/docs remain under `src/mvp_dish/`.

## 8. Outputs and evaluation

Each decision should emit: member observation/instance IDs, candidate versions, views used for fitting/evaluation, geometric and local errors, uncertainty, merge/split rationale, unresolved regions, collision checks and affected downstream artifacts.

Use feature-level status (`supported`, `inferred`, `unresolved`, `failed`) alongside the asset's overall readiness. Candidate states can be `provisional`, `needs_evidence`, `needs_reconstruction`, `accepted_for_declared_scope`, or `rejected`. Acceptance is versioned and scoped, never a claim that unseen geometry was measured.

Report:

- False merges: shared models fail some members or critical features.
- False splits: separate models can share geometry without harming held-out fidelity.
- Unresolved instance/feature rate and reasons.
- Geometric coverage, including rare instances and distribution extremes.
- Visual-to-collision discrepancies and relevant interaction failures.
- Cost per accepted geometry and per resolved uncertainty.

False-merge/split rates need independently adjudicated examples; unreviewed automatic scores are proxies. Revisit accepted groups when new evidence contradicts them. Track reconstruction and verifier versions so a changed threshold cannot masquerade as improved assets.

**Operating principle:** the scalable unit is a validated reusable geometry hypothesis with supporting observations and reversible membership. Video-only data cannot reveal every hidden distinction. Autonomous operation means recognizing that limitation and selecting informative evidence, rather than silently substituting a generic shape.
