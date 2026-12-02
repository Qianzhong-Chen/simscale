---
name: real2sim-task
description: Build or extend robotics simulator tasks from real demonstrations, including source-traced assets, outcome verifiers, valid resets, and fixed-VLA evaluation. Use for executing a real-to-sim pipeline or repairing a delivered environment; excludes RL training and does not authorize physical robot execution.
---

# Real2Sim task builder

Execute the requested construction or repair stage, not just a plan. Produce versioned code/assets and inspectable evidence. Use the delivered mixed-dish workflow as a reference implementation; do not import dish-specific assumptions into other tasks.

## Start or resume

1. Locate the task root, dataset, simulator/robot setup, latest accepted catalog, task contract, run state and user review decisions. Read applicable repository instructions. Existing user decisions take precedence; do not ask for them again.
2. Identify requested scope: assets, verifier, reset, VLA evaluation, repair, or full pipeline. Run only applicable stages. RL and physical deployment are not implicitly authorized by this skill.
3. Inspect active code and saved run configurations before trusting older README defaults. For YAMLab, read [the implementation map](references/yamlab.md). The source method is `src/mvp_dish/method.md`; this skill remains usable without that file through its bundled references.
4. Initialize a new run record with `scripts/init_run.py`, or resume an existing record. Record commands, artifact versions, evidence and errors as work proceeds. Never overwrite an accepted run or shared source asset in place.
5. Ask only for information that blocks the current stage. Continue independent preparation while awaiting it. Unknown dimensions, hidden surfaces and physical parameters must stay explicitly uncertain.

## Execution stages

Read [stage procedures](references/stages.md) for the stage being executed. Keep the following interfaces separate:

`source observations → asset catalog → reset scene → policy observation/action adapter → instance-keyed outcome evidence`

| Stage | Execute | Required output / review |
|---|---|---|
| S0: evidence and task contract | Audit metadata/streams/timing; sample views; infer targets and propose valid outcomes | Source manifest, uncertainty list, contract; **H0** confirms semantics and scope |
| S1: assets | Separate physical instances; fit geometry or reconstruct SAM 3D candidates; compile USD and collision; inspect source/render and contacts | Catalog, provenance, every-asset gallery, contact diagnostics; **H1** reviews fidelity |
| S2: verifier | Implement task predicates and telemetry adapter; test positives, negatives and simulator-backed challenges | Tri-state verifier, independently labeled cases, regression report; **H2** reviews boundaries |
| S3: resets | Seed asset selection; sample valid poses; check CPU bounds and actual simulator/station behavior; retry poses with selection locked | Reset interface, coverage/rejection report and montage; **H3** reviews distribution |
| S4: VLA deployment | Align cameras/state/actions/timing; serve a fixed checkpoint; run instrumented, batched rollouts | Config, per-episode video/evidence/outcome and timings; **H4** reviews interface alignment |
| S5: diagnose and deliver | Route failures to evidence, geometry, physics, reset, policy interface or verifier; compare versioned repairs | Release manifest, supported scope, regressions and limits; **H5** accepts delivery |

S1 and S2 can progress independently after evidence/semantics are established. Diagnostic candidate runs may precede human acceptance, but label them provisional. Do not claim release acceptance or promote unreviewed artifacts as accepted inputs.

## Human checkpoints

Read [review and run records](references/review.md). Complete and self-check the concrete evidence bundle before requesting review. Human checkpoints are judgments on task meaning/fidelity, not permission prompts for routine commands.

- Reuse an existing human decision if its scope and relevant artifacts remain unchanged; record the decision reference.
- At a new required gate, present one index, the precise decision requested, unresolved items and the artifact version. Independent reversible work may continue; dependent acceptance remains pending.
- If no answer arrives, preserve `awaiting_review`; elapsed time is not approval. If the user explicitly changes or waives a gate, record that instruction and the resulting evidence limitation.
- When a gate requires stopping or review, name this skill and link the exact H0–H5 requirement in the review reference. Do not imply a policy restriction where the reason is this workflow.

## Invariants

- Category labels help retrieval; they do not authorize mesh sharing. Preserve per-instance evidence and reversible identity/geometry hypotheses.
- Fit construction only when it expresses observed critical features. SAM 3D also produces candidates, not ground truth. Use mesh output; no 3DGS for this project.
- Validate compiled collision separately from visual geometry. A grasp pass cannot establish shape fidelity; a failed policy cannot establish a bad asset.
- Reset retries retain assets/count/background/physics. Do not hide hard cases by substituting easy assets.
- Outcome verification uses requested physical-instance IDs and measured evidence. Return `unknown` for missing decisive evidence; distinguish adapter errors from physical failures. Do not conflate execution style with success.
- Preserve the same policy and contract when attributing simulator repairs. Do not improve success scores by silently relaxing semantics or report sim success as real gap closure.
- Construction candidates, smoke-tested assets, human-reviewed assets and physically validated models are different statuses.
- Do not spawn review agents merely because a challenge workflow benefits from independence; use delegation only when separately authorized. Otherwise separate frozen-checker testing and independent human labels.

## Efficiency and completion

Audit all episode metadata cheaply; use cached sparse/event views for discovery and targeted clips for unresolved geometry. Process unique geometry hypotheses rather than one reconstruction per episode. Batch model loading/inference, reuse compiled assets and rerun affected checks only. Missing dependencies trigger a precise blocker or an explicitly labeled alternative method, never a silent substitution of a requested backend.

For this workspace keep new code/docs under `src/mvp_dish/`; source/downloaded datasets under `/nfs_us/david_chen/dataset/`; generated assets under `/nfs_us/david_chen/yamlab_assets/`; runs under `/nfs_us/david_chen/yamlab_output/`. Use task-specific/versioned subdirectories. Outside this workspace use the user's supplied storage conventions.

Finish with the evidence index, actual delivered artifacts, checks performed, human review status, remaining limits and next actionable step. Do not mark a stage passed from file existence, a gallery alone, or a successful policy clip. A missing checkpoint need not block asset/reset/verifier work; it does block claiming VLA evaluation.
