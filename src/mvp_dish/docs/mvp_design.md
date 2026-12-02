# Agentic Real2Sim2Real

Status: implementation plan; no experiments in this document have been run. Task: `place_the_mixed_dishes_into_the_plastic_bin`. Background and broader questions: [real2sim discussion](real2sim_discussion.md).

Task data comes from the ABC dataset: `s3://xdof-bair-abc/abc_release/train/place_the_mixed_dishes_into_the_plastic_bin/`. The local delivery contains **90 episodes** at `/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin`. Detailed construction steps: [real2sim execution plan](real2sim_execution_plan.md).

## 1. Proposal

**Problem definition:** Turn real demonstrations into **reusable robotics RL environments**. Validate their value through **real policy improvement**. Start with mixed dishes into a plastic bin. All requested dishes must be released and stable, supported by the bin or other contained dishes, without extending outside its horizontal footprint. Stacks may extend above the rim. Arrangement is unrestricted.

**Current gaps**

The MVP targets these gaps in real2sim2real. Existing work addresses parts of each.

- **Exploration coverage:** reproducing successful demonstrations does not validate misses, collisions, partial completion, or recovery. RL needs plausible responses beyond the recorded trajectories.
- **Policy learning:** a strong VLA prior does not guarantee effective RL exploration. We need a practical path from demonstration competence to independent improvement.
- **Trustworthy verification:** scripted success checks can accept physical failures or reject valid alternatives. They need real outcome evidence and adversarial testing.
- **Diagnosis and delivery:** a sim/real success-rate gap does not identify the faulty component. We need **targeted experiments**, traceable repairs, and reusable environment packages with tested coverage and training value.

**Inputs**

- **Data:** **90 delivered episodes**. RGB, actions, proprioception, timestamps, and calibration. Audit coverage and collect missing evidence.
- **Physical access:** the robot, workspace, task objects, and **experienced operators**.
- **Infrastructure:** YAMLab/Isaac Lab and a pretrained VLA. GPU compute will use the **SZ Pro6000 cluster**. Define the operating scope and success criteria.

**Output deliverables**

- **Environment product:** aim for the product structure of **commercial LLM agent RL environments** (e.g., [Scale AI AgentEnv](https://github.com/scaleapi/agentenv-framework/tree/main)). Deliver an executable world, task variations, interfaces, **verifiers**, and training support. Package these as a **reusable pipeline and a versioned environment family**. Include asset provenance, regression tests, and measured coverage and throughput.
- **Policy:** a trained checkpoint and **reproducible RL recipe**. Report real task success, recovery, and robustness within the supported scope.
- **Research:** diagnostic datasets, experiments, and a **technical report/paper submission**. Separate evidence for environment, policy, verifier, and harness improvements.

**Why our resources matter**

- Existing data supplies assets, variation, and initial policy behavior.
- Operators supply **targeted evidence**. **Replay** tests competing physical explanations. **Teleoperation** exposes recoveries and ambiguous outcomes.

**Research contributions to test**

- **Environment:** repair geometry, rendering, and dynamics using **targeted physical evidence**. Validate **failures and recoveries beyond demonstrations**. Measure prediction on unseen interactions with fixed controllers.
- **Policy:** fine-tune a VLA and **freeze its observation backbone**. Initialize an **MLP action head** by imitation, then **train it with RL**. (Inspired by [JSRL](https://proceedings.mlr.press/v202/uchendu23a.html), targeting **VLA-guided visual policies for complex, multi-object manipulation**.) Use **VLA curriculum references** and **anneal tracking rewards**. Test independent recovery and final **sparse-only performance**.
- **Verifier:** let an **adversarial agent** find **false successes and rejected valid solutions**. Use physical checks to adjudicate cases. **Repair the verifier and test fresh attacks** without excluding valid alternatives.
- **Agent pipeline/harness:** connect hypotheses, assets, code, experiments, and results through **versioned dependencies**. Select **informative operator requests**. Route repairs to the responsible component. Test whether this improves repair reliability and operator efficiency.

These are **proposed contributions**. Use **held-out tests and matched-budget baselines**, repeated seeds, and uncertainty. Broader claims require additional tasks.

### Related work

Supporting detail for the executive brief above. These comparisons identify starting points and questions to test; they do not establish novelty.

| Work | Relevant contribution | Role in this project |
|---|---|---|
| [SimEX](https://arxiv.org/abs/2609.38982) | Coding agents develop robot tools in simulation. Real trials guide simulator and controller adaptation. | A baseline for the physical feedback loop. Isolate simulator prediction gains from controller changes. Test the resulting environments with learned RL policies. |
| [JSRL](https://jumpstart-rl.github.io/) | A guide policy creates a starting-state curriculum for an exploration policy. Includes vision-based grasping experiments. | Grounds our VLA-guided curriculum. Our target is complex, multi-object manipulation with a frozen VLA backbone, MLP actor, and annealed tracking reward. These choices need separate ablations; visual input alone is not the distinction. |
| [SimFoundry](https://arxiv.org/abs/2606.28276) | Reconstructs simulation scenes from video. Generates object, scene, and task variations. Evaluates policy transfer and sim/real performance agreement. | A reconstruction and variation-generation starting point. Test contact fidelity and exploration coverage under active physical diagnosis. Reconstruction quality alone is insufficient for our RL acceptance criteria. |
| [RPG / ZeroRepo](https://arxiv.org/abs/2509.16198) | Represents capabilities, files, functions, and data flows in a planning graph. Uses graph-guided code generation and test validation. | A design reference for the agent harness. Explore linking code dependencies to physical hypotheses, experiment evidence, and affected regression tests. Compare against a simpler SOP-based agent. This extension is our proposal, not an RPG result. |

The policy and verifier work also need focused prior-art comparisons. In particular, test guidance schedules and adversarial auditing separately before attributing gains to the combined pipeline.

### Product design and comparison with LLM agent RL environments

Reproduced from the [discussion document](real2sim_discussion.md#product-design-and-comparison-with-llm-agent-rl-environments). The analogy concerns the product package and its lifecycle. Robot commands still require learned manipulation competence; they are not assumed to be reliable task-solving primitives.

| Component | Role in an LLM agent RL environment | Requirement for the robotics product |
|---|---|---|
| Executable world | Applications, files, databases, browsers, or services that respond to actions | Physics, robot control, object mechanisms, and rendering that respond plausibly to interaction |
| Task specification | Instructions, permitted operations, completion conditions | Task goals, valid alternatives, failure conditions, and functional completion criteria |
| Initial-state distribution | Different workspaces, records, documents, or user requests | Valid asset, pose, scene, mechanism, and difficulty distributions |
| Observation and action interface | Tool APIs, terminal commands, GUI actions, and returned observations | RGB, proprioception, calibration, robot commands, and explicit timing/controller semantics |
| Verifier and reward | Tests, checks, or rubrics that evaluate outcomes and provide learning signals | Task evaluation with meaningful real counterparts; training rewards distinguished from final acceptance |
| Episode management | Isolation, reset, execution limits, and traces | Reproducible initialization, termination, complete recordings, and preserved failures |
| Training integration | Parallel rollouts and adapters to learning systems | Efficient simulation, supported observation/action formats, and evaluated training recipes |
| Quality and maintenance | Versioning, regression tests, difficulty coverage, and exploit checks | Physical validation, simulator regression, coverage tracking, and held-out real training benefit |

## 2. Step-by-step MVP design

Each unchecked milestone is pending. Complete its gate and link evidence before advancing. The pipeline agent owns implementation and records; the operator executes physical experiments and checks outcomes; the project owner resolves scope decisions.

Notation: `pi-vla` is the fine-tuned, frozen VLA reference. `pi-x` is the learned policy checkpoint at round `x`. `pi-(x-1)` is the previous accepted checkpoint. After the initial bootstrap, repeat M3 → M4 → M5 to train, diagnose, and repair.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 25, "rankSpacing": 35, "curve": "stepAfter", "padding": 12}, "themeVariables": {"fontSize": "16px"}}}%%
flowchart LR
    START["M0-M2: Initialize from 90 demos<br/>Build sim v0 and fine-tune pi-vla"]
    SIM["M5: Improve simulation<br/>Physics, rendering, verifier"]
    POLICY["M3: Improve policy<br/>Train pi-x; fade VLA guidance"]
    REAL["M4: Real evaluation<br/>Short replay, teleop, policy tests"]
    DONE["M6: Deliver<br/>Environment family, policy, report"]

    START --> POLICY
    SIM -->|"Updated environment"| POLICY
    POLICY --> REAL
    REAL -->|"New evidence"| SIM
    REAL -->|"Final acceptance passed"| DONE

    classDef main fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    class SIM,POLICY,REAL main
```

The main loop is **improve simulation → improve policy → real evaluation → new evidence**. Detailed protocols and repair gates are below. Release requires separate held-out acceptance tests.

### M0 — Freeze task, data, and evaluation contracts

- [ ] Audit the 90 delivered episodes: assets, dish counts, durations, occlusions, actions, proprioception, timestamps, and calibration. Select the VLA checkpoint and control interface. Missing telemetry triggers targeted collection.

Success means every requested dish is released and stable for a proposed two-second dwell, supported by the bin or other contained dishes, with no part extending outside the bin's horizontal footprint. Stacks may extend above the rim; arrangement and order are unrestricted. Check full dish geometry and support relationships, not dish centers alone. Choose the initial dish-count and variation range from observed data; use fewer dishes as curriculum without shrinking final evaluation scope.

Reserve disjoint collection sessions/configurations before fitting; target roughly 80% development and 20% validation, adjusted for session grouping and asset coverage; record actual counts for this 90-episode delivery. Keep final physical evaluation cases sealed separately. Gate: recorded task contract, split manifest, and measurable success procedure.

### M1 — Build environment v0 and the initial VLA in parallel

- [ ] Reconstruct metric assets, collisions, bin interior, cameras, controller response, and observed appearance variation. Generate physically valid, reachable initial scenes. Fine-tune `pi-vla` on the development split; evaluate and freeze it.

Reuse YAMLab's parallel environments, randomization, and recording. Use reconstruction/modeling tools such as Blender and request inspection captures for missing surfaces. Vary assets, counts, poses, materials, and lighting within supported ranges. Add training integration and command replay: existing [replay_data.py](../../../scripts/replay_data.py) restores states every frame and cannot establish dynamics fidelity. Audit task-dependent physics conveniences before reuse.

Gate: stable resets and contact tests, synchronized real/sim action adapters, repeatable recording, and measured `pi-vla` performance. If it cannot complete useful segments, repair the baseline or collect missing examples before depending on it as a guide.

### M2 — Build and attack the verifier; establish initial diagnosis

- [ ] Deliver verifier v0, independently labeled cases, an adversarial test suite, and an initial sim/real diagnosis report.

1. **Build:** implement containment of every requested dish, release, and stability checks. Emit task reward 1 once after verified completion; otherwise 0. Allow arbitrary valid arrangements.
2. **Attack:** a separate testing agent searches for false successes and rejected valid solutions. Include rim balancing, gripper support, a missing dish, transient containment, and unusual valid stacking. Distinguish constructed test states from exploits reachable through allowed actions.
3. **Adjudicate:** use independent outcome labels. Request targeted operator placement, release, or inspection when evidence is ambiguous. Keep unknown outcomes unresolved. Route failures to the verifier or simulator according to their cause.
4. **Repair and validate:** fix confirmed defects. Retain counterexamples and valid alternatives. Measure false acceptance and rejection on reserved cases and fresh attacks.

Also compare `pi-vla` in real and sim. Use short command probes to distinguish calibration, actuation, physics, and rendering errors. Gate: verifier error targets from M0 and held-out response tests pass. A higher simulated success rate alone is insufficient.

### M3 — Learn the RL policy with fading VLA guidance

- [ ] Freeze `pi-vla`'s observation backbone. Feed its visual/language features, proprioception, and short history to a stochastic MLP action head. Train `pi-x` with PPO and a separate value head. Keep actor observations available on the real robot; record any privileged critic inputs separately.

Bootstrap the head once through imitation of real demonstrations and verified guide rollouts. `pi-vla` supplies valid simulated prefixes and references; `pi-x` gradually takes over earlier. Benchmark feature extraction, rendering, and control latency together. Gate before scaling: useful guide behavior and short completions. Revisit representation or head capacity if this fails.

Optimize `r_train = r_task + lambda * r_reference`. Bound and log the reward terms separately. Match references to task progress and object interaction, allowing different dish orders and timing. Start from physically reached near-completion states, then expand horizon, dish count, variation, and recovery cases. Retain ordinary-start episodes. Exclude guide actions from learner on-policy samples.

Reduce guide execution and `lambda` as validation competence holds. Continue M4/M5 diagnosis during learning. Before delivery, both must reach zero, followed by sparse-only training. Gate: independent full-episode success and recovery beyond the guide. If learning collapses, diagnose curriculum, observability, verification, and physics.

### M4 — Run repeated physical diagnosis rounds

- [ ] Freeze the current `pi-x` after the M3 bootstrap, then every one million aggregate learner transitions. Diagnose earlier on a new contact strategy, suspected exploit, or regression. Calibrate cadence after measuring throughput; count guide steps separately.

Allocate operator time initially as follows; these are starting allocations, not established optima:

| Share | Activity | Purpose |
|---|---|---|
| 40% | Short targeted command-replay episodes | System identification for simulator physics and control parameters. Isolate simple interactions and compare measured responses. |
| 30% | Guided teleoperation | Expose mechanisms, difficult states, recovery, and verifier boundaries. |
| 30% | Closed-loop policy tests | Run current `pi-x` in real and sim. Compare with `pi-(x-1)` on matched development cases. |

Replay episodes contain short, simple interactions: a controlled dish push, grasp-and-lift, or free-space arm motion. Vary speed, offset, or grip command to constrain friction, damping, grip response, or action delay. Full-task performance is measured in the policy-test allocation.

Use the teleoperation allocation to adjudicate verifier counterexamples from M2/M5. Request borderline failures and valid alternatives, not only successful demonstrations.

Start with two `pi-x` trials per `pi-(x-1)` trial; use `pi-vla` when no previous learned checkpoint exists. Reserve final evaluation outside this adaptive budget. For each probe, start with three repetitions per condition and withhold one of three nearby settings from fitting. Record allocation changes and all setup, reset, and failed-attempt time.

### M5 — Repair, validate, and resume learning

- [ ] Freeze `pi-x` and snapshot simulator, verifier, and data versions. Evaluate separately versioned repairs using the new physical evidence. Change independently testable components separately.

Accept repairs only on improved held-out measurements plus regression checks. Run the same frozen `pi-x` before and after each repair; independently adjudicate verifier changes. Rendering changes must improve matched-view evidence and policy-relevant observations. Promote the repaired environment, then resume M3 from `pi-x` to produce `pi-(x+1)`. Collect fresh rollouts and recalibrate value estimates when needed. Keep `pi-vla` as the reference; version any later VLA update separately.

Repeat the M2 attack–adjudicate–repair cycle for new policy strategies and every verifier revision. Compare old/new verifiers on the same independently labeled episodes, plus fresh held-out attacks. Log reward-version changes; changed scores must not count as policy improvement. Promote only after verifier and simulator regression gates pass.

### M6 — Deliver the task package and research evidence

- [ ] Release assets, valid scenario distributions, interfaces, verifier tests, training recipe, policy, supported coverage, and reproducible reports. Require acceptable invalid-reset/crash rates, actual visual-policy throughput, and held-out real success; lock numerical targets at M0 after defining the operating scope.

Compare: frozen VLA; VLA updated with additional teleop; identical RL recipes in initial versus repaired simulation; active diagnosis versus fixed probes/passive collection at matched operator budgets. Match policy observations, usable training data, compute, and scenario coverage; use at least three RL seeds for the main comparison. Report predictive errors, verifier errors, full-task/recovery success with uncertainty, and costs. Add replay-only/teleop-only ablations for the paper. Do not claim robustness or generality beyond tested coverage.

Include the verifier contract, labeled cases, exploit regressions, and false-acceptance/rejection results. Compare ordinary verifier development against the adversarial improvement loop.

## 3. Agent SOP

### A. Start and maintain the record

Read this plan, the task contract, and the latest accepted experiment manifest. For each M0–M6 checkbox, maintain status (`pending`, `running`, `blocked`, `passed`), owner, evidence links, and next action in this document. Record each M3–M5 cycle by round `x` and checkpoint `pi-x`. Never mark a gate passed from a successful video alone. Do not change a stated requirement to make a test pass.

Create an immutable run directory before execution. Record task/split IDs, code and asset versions, simulator/controller settings, observation and action definitions, policy/backbone checkpoints, reward/verifier versions, random seeds, and intended claim. Save commands, measured robot state, synchronized RGB, outcomes, interventions, failures, and available compute/operator costs. Unknown fields stay unknown.

### B. Issue a concrete experiment request

Before asking the operator to act, produce a request containing:

1. **Question:** observed discrepancy, at least two plausible explanations when available, and what result would distinguish them.
2. **Setup:** dish/bin IDs, placement/orientation tolerances, camera settings, initial robot state, and evidence confirming achieved placement.
3. **Execution:** exact timestamped commands or a bounded teleoperation instruction; repetitions and varied conditions; existing operating limits and abort conditions.
4. **Evidence:** required streams, event/outcome measurements, expected response under each explanation, and uncertainty.
5. **Use:** fitting, adaptive validation, or sealed evaluation. Label this before collection; never silently recycle evaluation cases into fitting.

Use short, simple replay episodes for system identification. Name the simulator parameters being tested and the response measurements that constrain them. Use teleoperation when operator skill is needed to reach or explore the state. Teleop commands can subsequently be replayed in candidate simulators. Do not prescribe replay merely to satisfy a quota.

### C. Preserve replay and measurement semantics

For dynamics diagnosis, initialize once and let controller/physics evolve under commands. Log requested and actually executed commands, latency, achieved initial conditions, and interventions. State-forced playback is a separate visualization/isolation tool. Closed-loop policy deployment is a separate test because observations can change actions. Compare short interaction segments when long replay diverges irreversibly.

Use object motion, robot response, contact/release events, containment and stability, and their measurement uncertainty. Evaluation instrumentation may exceed actor inputs; label and isolate it. An operator correcting a failed motion is an intervention, not autonomous policy success. Inconclusive physical outcomes require adjudication or another measurement; they must not become positive labels.

### D. Attack and repair without changing the claim

Use a separate testing agent for an adversarial pass against each verifier candidate and newly discovered strategy. Search near containment/dwell thresholds, edge balancing, lingering gripper support, occluded dishes, partial completion, and valid arbitrary arrangements. Its accusations require independent evidence, not automatic acceptance. Distinguish constructed unit-test states from exploits reached through allowed actions. Retain counterexamples and valid alternatives as regressions; reserve fresh cases for validation.

Route confirmed discrepancies to scene/calibration, action interface, physical representation/parameters, rendering/observation, verifier, or policy. Fit observed behavior, including failure. Do not increase friction, alter geometry, or relax success criteria merely to make a rollout succeed. Proposed repairs must include a competing explanation or justification, before/after evidence, withheld tests, and rollback version.

### E. Promote a version and continue

Keep one simulator/reward/verifier version fixed per training block. Promote only after the M2/M5 gates. Freeze `pi-x` for repair comparisons, then resume training toward `pi-(x+1)`. Discard stale on-policy rollout batches after changes. Record reference-weight schedules, handover points, learner versus guide steps, and separate task/reference returns. Maintain a runnable sparse-only evaluation path with no guide takeover.

If a gate fails, report the failed assumption and the smallest informative next experiment; preserve the failed run. Escalate changes to task scope, actor sensing, final success requirements, or acceptance thresholds to the project owner. Checkpoint selection uses development validation only. Final evaluation uses independently checked physical outcomes and reports every attempted trial, including failures and aborts.

### F. Close a milestone

Update its checkbox only with an evidence-backed result: artifact, metric against the gate, remaining uncertainty, cost, and next milestone. Keep the three claims separate: better simulator predictions, better verification, and better real policy performance. The product release needs all applicable gates; a research conclusion must match the comparisons actually completed.
