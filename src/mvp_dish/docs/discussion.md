# Real2sim pipeline design

Status: product design, discussion agenda, and proposed research direction;
detailed design and experimental validation remain open.

## Purpose and assumptions

Design a reusable pipeline that turns real demonstrations into a family of
simulators useful for policy training across tasks. The scope includes rigid
manipulation, assembly, articulated mechanisms, and eventually other interaction
types; it is not specific to plug insertion.

This is a product effort supported by research and a technical report. The intended
product is a repeatable way to turn teleoperation data into versioned robotics RL
environments with evidence of training value.

Assumptions:

- The design scenario assumes 100+ episodes with broad coverage of assets,
  backgrounds, tabletops, and lighting. Audit the actual coverage and telemetry
  for each task; this assumption is not a verified inventory of every dataset.
- An experienced operator can collect targeted demonstrations and diagnostic
  captures when the pipeline identifies missing evidence.
- The broader program has teleoperation data across many tasks, hardware, and
  experienced operators. Scaling collection is not the main resource constraint;
  converting that capacity into validated task coverage and training benefit is.
- We can use reconstruction, modeling, rendering, and simulation tools, including
  Blender. The design is not limited to the previous procedural asset workflow.
- Task demonstrations and reconstruction captures can serve different needs.
  Request dedicated inspection or camera-motion captures when existing task
  videos do not expose the geometry or viewpoints required by the chosen tools.
- Availability of synchronized action commands, robot proprioception, timestamps,
  and calibration must be established. RGB video alone does not provide all the
  information needed for dynamics and controller identification.
- For vision-based policies, inputs remain RGB, robot proprioception, and declared
  calibration. Simulator object poses, depth, segmentation IDs, and contact state
  must not enter the policy. Full-state reference controllers and independent
  evaluation remain explicitly separate.

The objective is to reproduce the observations and action responses that matter
for learning transferable behavior. Visual similarity, successful scripted
rollouts, and useful training data each require their own validation.

Cross-topic discussions are recorded separately from the numbered roadmap:

- [SimFoundry review against the roadmap](#simfoundry-review-against-the-roadmap).
- [Product design and comparison with LLM agent RL environments](#product-design-and-comparison-with-llm-agent-rl-environments).
- [Policy choice and exploration](#policy-choice-and-exploration).
- [Verifier design and adversarial testing](#verifier-design-and-adversarial-testing).
- [Active simulator diagnosis and repair](#active-simulator-diagnosis-and-repair),
  using targeted physical experiments to improve simulator predictions
  independently of controller improvements.

## Discussion roadmap

Discuss one numbered topic at a time. For each topic, agree on the required
fidelity, available evidence, additional collection requests, proposed method,
and acceptance tests before treating it as resolved.

The original three real2sim categories become four by separating physical model
selection from physical parameter identification. Mechanism discovery, previously
listed as an additional challenge, belongs in topic 3.

Topics 1–4 are core real2sim challenges; topics 5–13 are additional pipeline
challenges. All topics remain open pending concrete methods and acceptance tests.
Initial discussions cover verifier design, exploration, and real validation; the
[discussion record](#discussion-record) distinguishes these from methods still
awaiting selection or validation.

| ID | Topic | Why it matters for a general pipeline | Can additional demonstrations resolve it? |
|---|---|---|---|
| 1 | Asset geometry and appearance | Objects need correct appearance, scale, contact surfaces, and collision geometry. A visually convincing mesh may still interact incorrectly. | **Strongly for visible shape and appearance.** Rotations, close-ups, and metric references help. Hidden geometry and fine clearances may still need measurements or CAD. |
| 2 | Environment rendering and visual coverage | Lighting, materials, camera effects, and viewpoint changes shape what the policy sees. A scene must remain realistic during interaction. | **Strongly for appearance coverage.** Controlled lighting and viewpoint captures provide references. Building editable scenes and an efficient renderer remains engineering work. |
| 3 | Physical representation and mechanisms | Latches, springs, articulation, cloth, and cables require different models. Parameter tuning cannot compensate for a missing mechanism. | **Targeted interaction helps strongly.** Operate each mechanism, pause, and release it. More demos cannot fix a simulator that cannot represent the behavior. |
| 4 | Physical parameter identification and uncertainty | Different masses, friction values, or stiffness settings can explain the same successful motion but behave differently during failure. | **Partly.** Controlled speed, load, and grip variations with telemetry constrain parameters. Some quantities need additional measurements or must remain uncertain. |
| 5 | Robot and action-interface fidelity | The same EEF or joint command must produce comparable real and simulated motion, including limits, gripper response, and latency. | **Yes, with synchronized commands and proprioception.** Repeat controlled motions across speeds and loads. Video alone does not establish what was commanded. |
| 6 | Metric calibration and synchronization | Camera–robot alignment, scale, table height, and timing errors can be mistaken for asset or physics errors. | **Dedicated calibration captures help most.** Use known dimensions, targets, and timestamped motions. Additional ordinary task demos may not expose systematic errors. |
| 7 | Task semantics and success evaluation | Looking finished can differ from being latched, fully seated, supported, or stable after release. Wrong success checks create wrong training labels. | **Positive, negative, and borderline examples help strongly.** Show almost-success and valid alternatives. Explicit definitions or functional tests may still be necessary. |
| 8 | Alternative manipulation strategies | Different poses or assets can require another grasp, arm, operation order, bracing, or regrasping. One transformed trajectory cannot cover every case. | **Yes, targeted expert demos are valuable.** Record alternatives and their conditions. The environment must support them; policy learning or demonstration generation must discover or select them. |
| 9 | Failures, recovery, and behavior outside expert trajectories | Policies will miss, slip, collide, and partially complete tasks. Matching expert successes does not establish correct behavior in these states. | **Failure and recovery demos help strongly.** Collect controlled misses, partial engagement, interruptions, and recovery. More clean successes may add little. |
| 10 | Valid scenario generation and combined coverage | Asset, pose, and environment combinations must respect compatibility, free space, occlusion, and robot access. Independent randomization can create invalid tasks. | **Partly.** Demos reveal valid combinations and dependencies. New combinations still need explicit constraints and validation. |
| 11 | Policy observability and information limits | A full-state teacher may use hidden alignment or mechanism state that an RGB policy cannot observe, making its behavior difficult to learn. | **Targeted demos can reveal sensing strategies.** Expose features, change viewpoint, probe, or use history. More examples cannot resolve states that remain indistinguishable under the available inputs. |
| 12 | Stable, efficient simulation and asset compilation | Dense meshes, thin surfaces, small gaps, and stiff contacts can cause numerical instability or make training too slow. | **Mostly an engineering problem.** Demos provide reference behavior; collision processing, solver choices, physical tests, and performance optimization remain necessary. |
| 13 | Real-world validation and training benefit | Good renders and successful scripted rollouts do not show that simulator-trained policies transfer or avoid exploiting simulation artifacts. | **Operator demos alone are insufficient.** Use held-out real policy evaluations and controlled comparisons of training with and without simulator-generated experience. |

## 1. Asset geometry and appearance

**Challenge.** Recover the actual objects, including metric dimensions, shape,
surface appearance, and task-relevant features. An asset needs a visual surface,
collision geometry, functional annotations, and, where applicable, moving parts.

**How demos help.** Demonstrations substantially resolve which objects and
appearances to reproduce. Dedicated inspection captures can expose undersides,
contact surfaces, cavities, and articulated configurations. Known dimensions or
a metric reference help recover scale. This reduces the need to invent assets or
search for substitutes.

**What remains.** Ordinary task views may omit internal clearances, fine mating
geometry, or hidden surfaces. These may need close inspection, measurements, CAD,
or explicit uncertainty. Good visual reconstruction does not itself establish a
usable collision model.

**Discussion question.** Which parts require measured reconstruction, and where
is a functionally equivalent approximation sufficient?

## 2. Environment rendering and visual coverage

**Challenge.** Reproduce relevant image formation: scene layout, materials,
lighting, shadows, reflections, robot appearance, camera settings, and sensor
effects. Preserve appearance as objects move and viewpoints change.

**How demos help.** The existing coverage provides real references and variation
ranges. Controlled captures of the same object under different lighting and
viewpoints help separate surface appearance from illumination.

**What remains.** The pipeline must build editable scenes and decide which
variations matter for the intended policy. Blender or other tools can support
reconstruction, materials, and reference rendering; the training renderer still
needs adequate fidelity and throughput. More backgrounds alone do not establish
coverage of difficult interactions.

**Discussion question.** Which visual discrepancies measurably affect the policy,
and what rendering approach can reproduce them at training scale?

## 3. Physical representation and mechanisms

**Challenge.** Identify what can move, deform, connect, detach, or change state.
A lid may lift, slide, twist, or require a latch. Drawers may have springs or
detents. Cloth, cables, fluids, and rigid objects require different physical
representations. These choices precede parameter tuning.

**How demos help.** Ask the operator to isolate mechanisms, move them through
their ranges, pause and release at intermediate states, and demonstrate the
conditions that enable or block motion.

**What remains.** More examples cannot repair a simulator representation that
cannot express the relevant behavior. A general pipeline needs support for
different task families and a way to identify unsupported interactions.

**Discussion question.** Which mechanism families should the initial pipeline
support, and what evidence determines the representation for a new task?

## 4. Physical parameter identification and uncertainty

**Challenge.** Estimate mass, inertia, friction, damping, stiffness, compliance,
restitution, and other parameters of the selected model. Multiple settings can
explain the same successful demonstrations.

**How demos help.** Collect controlled comparisons that vary speed, acceleration,
grip command, loading, or surface. Record synchronized commands and proprioception;
additional force or motor-current measurements can help when available. Such
identification measurements do not automatically become policy inputs.

**What remains.** A grasp that never slips may establish only that friction is
sufficient for those motions. It does not identify an exact coefficient. Retain
plausible parameter ranges or distributions when evidence is ambiguous, then
request experiments that distinguish competing explanations.
[BayesSim](https://arxiv.org/abs/1906.01728) is an example of inferring distributions
over simulator parameters.

**Discussion question.** Which parameters affect task outcomes enough to identify
carefully, and which should remain uncertain and be randomized?

## 5. Robot and action-interface fidelity

**Challenge.** The same command should cause comparable real and simulated
motion. Coordinate conventions, EEF versus joint commands, controller behavior,
speed and force limits, gripper response, clipping, and latency all matter.

**How demos help.** Use timestamped commands and measured robot responses during
controlled motions at different speeds, directions, and payloads. Ordinary RGB
video cannot establish precisely what command reached the robot controller.

**What remains.** A successful custom simulator controller does not validate the
deployment controller. Build a shared calibrated robot/action interface and reuse
it across tasks. Control disparities are also a central concern in
[SIMPLER](https://arxiv.org/abs/2405.05941).

**Discussion question.** What exact action API and low-level controller should
training and deployment share?

## 6. Metric calibration and synchronization

**Challenge.** Camera intrinsics and extrinsics, robot calibration, object scale,
table height, and image/action timing must agree. Errors here can be mistaken for
geometry or physics errors and lead to tuning the wrong component.

**How demos help.** Dedicated calibration captures with known dimensions, targets,
and timestamped motions are more informative than additional ordinary task
episodes. Reuse calibration across tasks where the physical setup is unchanged.

**What remains.** Maintain explicit coordinate frames, units, calibration versions,
and synchronization checks. Detect when the setup has changed.

**Discussion question.** What calibration and timing evidence must every dataset
provide before reconstruction or parameter fitting begins?

## 7. Task semantics and success evaluation

**Challenge.** Define what counts as completion, valid alternatives, failure, and
stable completion after release. An object can look correctly placed while being
unlatched, unsupported, incorrectly assembled, or only partially engaged.

**How demos help.** Collect positive, negative, and borderline outcomes. Ask the
operator to show almost-success, premature release, incorrect assembly, and how
they verify a valid result.

**What remains.** An operational task definition and independent evaluator are
needed. Some outcomes require a functional check that is not visible in RGB.
Incorrect evaluation contaminates generated training labels and policy metrics.

**Discussion question.** What observable or independently measurable conditions
define success, and which plausible-looking outcomes must be rejected?

The initial discussion and proposed development loop are recorded in
[Verifier design and adversarial testing](#verifier-design-and-adversarial-testing).

## 8. Alternative manipulation strategies

**Challenge.** New poses or geometries can require different grasps, arms,
operation orders, bracing, or regrasping. Transforming one EEF trajectory does not
cover every strategy change.

**How demos help.** Request demonstrations with awkward orientations, limited
clearance, blocked access, alternate grasps, bimanual stabilization, and regrasping.
Capture the conditions that make one strategy preferable or necessary.

**What remains.** Represent valid outcomes, physical constraints, and conditions
that make different strategies feasible. Strategy selection belongs to the learner
or reference controller; an environment package does not imply a reliable skill
library. A task simulator and a demonstration generator are separate deliverables.
For example,
[MimicGen](https://github.com/NVlabs/mimicgen/blob/main/docs/tutorials/getting_started.md)
requires task interfaces, object information, and subtask annotations in addition
to the simulation scene.

**Discussion question.** How should the pipeline discover, represent, and select
between valid manipulation strategies?

## 9. Failures, recovery, and behavior outside expert trajectories

**Challenge.** Training policies will miss grasps, slip, collide, approach at
incorrect angles, and partially complete tasks. A simulator can reproduce expert
successes while responding incorrectly to these states and actions.

**How demos help.** Collect controlled misses, partial engagement, interrupted
motions, and recovery. Concentrate on transitions between success and failure,
varying one factor at a time where possible.

**What remains.** Include these states in simulation validation and training
coverage. Additional clean successes may leave the important uncertainty intact.

**Discussion question.** Which failure boundaries and recovery behaviors are
essential for the first supported task families?

## 10. Valid scenario generation and combined coverage

**Challenge.** Individual coverage of assets, poses, and environments does not
establish coverage of their combinations. Compatibility, free space, occlusion,
and robot access create dependencies. Independent randomization can create
physically invalid, impossible, or misleading tasks.

**How demos help.** Demonstrations reveal valid combinations and constraints.
Targeted cases can expose interactions between factors that ordinary collection
does not cover.

**What remains.** Build compatibility and placement rules, preserve relevant
correlations, validate new combinations, and choose a training distribution or
curriculum. Failure of one reference controller should not by itself label an
otherwise feasible task impossible.

**Discussion question.** How should we sample realistic, difficult, and novel
scenarios while distinguishing invalid scenes from valid hard tasks?

## 11. Policy observability and information limits

**Challenge.** A full-state teacher may use information unavailable to an RGB
policy, such as occluded alignment or a hidden mechanism state. Its behavior can
be physically valid but difficult to learn from the permitted observations.

**How demos help.** Record strategies that expose features, change viewpoint,
probe an uncertain state, or use observation history. Use the views available to
the deployed policy when assessing learnability.

**What remains.** Additional examples cannot distinguish states that remain
indistinguishable under the same available inputs. Keep RGB-policy observations,
full-state references, and evaluation telemetry separate. Privileged simulation
information used during reconstruction or auditing must not leak into the actor.

**Discussion question.** What observations and history are necessary for the
intended policy to make each task-relevant decision?

## 12. Stable, efficient simulation and asset compilation

**Challenge.** Turn reconstructed objects into usable collision shapes, joints,
inertias, and contact models. Thin surfaces, small gaps, dense meshes, and stiff
contacts can cause instability or make training too slow.

**How demos help.** They provide reference behavior and reveal which interactions
deserve close fidelity. They do not directly solve numerical stability or
performance problems.

**What remains.** Maintain separate visual and collision representations, suitable
solver settings, automated physical checks, and performance tests. Validate
grasping, support, articulation, clearance, and release before scaling training.

**Discussion question.** What fidelity, stability, and throughput requirements
must an automatically generated asset or environment satisfy?

## 13. Real-world validation and training benefit

**Challenge.** Attractive renders and successful scripted rollouts do not show
that a simulator teaches transferable behavior. Policies may exploit simulation
artifacts or learn actions that fail under real observations and control.

**How demos help.** Held-out demonstrations and diagnostic interactions support
behavioral validation. More operator demonstrations alone do not establish policy
transfer or the benefit of synthetic training data.

**What remains.** Use two complementary checks:

1. **Behavioral agreement:** compare relevant action responses, contact
   transitions, failures, and recoveries under comparable conditions. Compare
   several policies in simulation and reality; paired policy evaluation is
   exemplified by [SIMPLER](https://arxiv.org/abs/2405.05941).
2. **Training benefit:** with real-data and training budgets controlled, measure
   whether adding simulator-generated experience improves held-out real policy
   performance across assets, settings, and initial states.

Reserve real evaluation cases before tuning. Use appropriate asset and setting
holdouts so reconstruction and parameter fitting do not consume the test set.

**Discussion question.** What real evaluation protocol and minimum training
benefit would justify accepting a generated simulator?

## SimFoundry review against the roadmap

Our provisional mapping of [SimFoundry v4](https://arxiv.org/html/2606.28276v4)
(5 August 2026) follows. These are our ratings, not completeness claims or
reproduction results.

| Assessment | Count | Roadmap topics |
|---|---|---|
| Developed workflows within the demonstrated tabletop scope | 5 | 1 assets; 2 rendering; 10 scenario generation; 12 asset compilation/initialization; 13 real validation |
| Partially addressed | 5 | 3 mechanisms; 5 action interface; 6 calibration; 7 task semantics; 8 strategies |
| Largely open for our requirements | 3 | 4 parameter identification; 9 failure/recovery exploration; 11 policy observability |

Thus roughly 10 topics are meaningfully addressed, with 5 more developed;
this does not mean 10 are resolved for general robotics RL. Qualification matters:

- Physical parameters include VLM estimates, rather than measured identification.
- Depenetration and stable initialization do not establish dynamic fidelity.
- Reconstruction F1 uses a 1 cm threshold; it does not establish fine assembly fit.
- Training uses approximately 10–15 seed demonstrations per task, augmented with MimicGen.
- Real evaluation spans 7 tasks and 5 policy architectures, with mean Pearson
  correlation 0.911 and MMRV 0.018.

Our interpretation: useful reconstruction and imitation-learning transfer evidence
does not establish reliable off-demonstration RL exploration.

**Implementation status, checked 12 October 2026.** The
[repository README](https://github.com/NVlabs/SimFoundry) lists robotics data
generation, training, and evaluation as unreleased, while the
[application pipeline documentation](https://github.com/NVlabs/SimFoundry/blob/main/scripts/pipeline/README.md)
and [demo-generation code](https://github.com/NVlabs/SimFoundry/blob/main/scripts/pipeline/C_application/stages/5_generate_demos.py)
are present on `main`. Treat release status as inconsistent; inspect and reproduce
a pinned checkout before planning reuse. The capture instructions also call for
one support plane, oblique views, camera translation, and visible objects; arbitrary
fixed-camera task videos do not automatically meet those requirements.

## Product design and comparison with LLM agent RL environments

### What the comparison helps define

The useful comparison is the environment package and its lifecycle: an executable
world, tasks, interfaces, evaluation, reproducible episodes, and maintenance.
Digital agent environments provide examples of this packaging. For instance,
[Harbor](https://docs.harborframework.com/tasks/overview) separates instructions,
environment construction, reference solutions, and verifier tests;
[OpenEnv](https://github.com/huggingface/OpenEnv) provides environment interfaces
and training integration; and [Scale](https://scale.com/rlenvironments) describes
products combining interactive environments, tasks, and evaluation. These examples
illustrate product structure, not evidence that every framework or verifier is
mature or reliable.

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

Robotics already has substantial environment infrastructure. For example,
[Isaac Lab](https://isaac-sim.github.io/IsaacLab/develop/source/api/lab/isaaclab.managers.html)
provides action, observation, reward, termination, event, and curriculum managers.
The unresolved product requirement is a scalable route from real task evidence to
environments whose success criteria and learned behaviors remain meaningful on
hardware. Existing reward functions alone do not establish that correspondence.

### Tool use has different meanings at different layers

The comparison does not imply that a robot policy has reliable task-solving tools.
A digital API can provide a defined operation under stated preconditions, although
GUI interaction and other digital tools can also fail. An EEF command only requests
motion: grasping, maintaining contact, and completing an assembly still require
competence that the robot must acquire.

For the intended range of tasks and assets, assume no general library of dependable
`grasp()`, `insert()`, or `fold()` primitives. Reliability must be established over
a declared operating distribution.

| Layer | Examples | What can be expected |
|---|---|---|
| Computational tools | FK, IK, motion planning | Calculations or candidate motions subject to assumptions and constraints; no guarantee of physical task completion |
| Execution interface | Joint targets, EEF commands, gripper commands | Defined command semantics and measured response within an operating range |
| Training tools | Fine-tune a VLA, train a diffusion policy, launch RL | Reproducible training procedures that produce candidate policies and records; competence requires evaluation |
| Learned skills | Grasp, insert, fold, recover | Capabilities with measured reliability and explicit coverage limits |

For example, an [Isaac Lab differential IK controller](https://isaac-sim.github.io/IsaacLab/develop/source/api/lab/isaaclab.controllers.html)
maps pose errors to joint targets. [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
learns observation-conditioned actions. Neither invoking IK nor completing a
training run establishes insertion competence.

The environment-building agent can use reconstruction, Blender, calibration,
trajectory inspection, scenario generation, training launchers, and physical
experiment requests. The robot learner can act through its ordinary command
interface without semantic tools. Evaluators can use separate measurements and
privileged simulation information without exposing them to the visual actor.

If a supplied `open_drawer()` tool already executes the manipulation, part of the
task has been solved by that controller. Training a policy to select such skills
is a different capability from learning their physical execution; packages must
state which capability they evaluate.

### Product deliverable and use of available resources

The proposed core workflow is to load a versioned task family, select a scenario
distribution, attach a learner, and obtain reproducible rollouts and evaluations.
One-click code-as-policy generation can support reference execution and diagnosis.
One-click training can automate experiments. Neither establishes that the resulting
environment teaches transferable skills.

Training completion, simulated task success, and improvement on hardware are
separate outcomes. A training workflow should return a candidate checkpoint and
measured results, preserving unsuccessful runs. Supported recipes and validated
coverage are useful product commitments; arbitrary-learner convergence is not an
established guarantee.

| Resource | Where it can contribute |
|---|---|
| Existing teleoperation data | Task and asset distributions, strategies, seed policies, and reference interactions |
| Access to physical assets and hardware | Dimensions, mechanism inspection, calibration, paired action-response measurements, and real policy evaluation |
| Experienced operators | Diagnostic interactions, alternative strategies, recovery, borderline outcomes, and evaluation adjudication |
| Collection capacity across many tasks | Broader validated coverage, repeated regression checks, and maintenance as assets, setups, or policies change |

The environment must support interaction beyond recorded demonstrations. An RL
learner may miss, collide, partially complete a task, and recover. Incorrect
responses in those states can make apparently successful simulation training
unhelpful or harmful to real performance. Matching successful reference rollouts
does not establish this capability.

Product acceptance should track task-family authoring effort, invalid resets,
simulation failures, false success, throughput, held-out physical prediction, and
real training benefit. Compare simulation investment with additional real
teleoperation as an alternative use of resources. Abundant collection capacity
makes coverage and useful evidence more central than minimizing operator requests.

The initial [verifier discussion](#verifier-design-and-adversarial-testing) keeps
task completion, simulator validity, and downstream training benefit distinct.
Concrete methods and acceptance thresholds remain [pending](#discussion-todos).

## Policy choice and exploration

### Motivation and unresolved assumptions

The user reports that their real-robot VLA RL experiments mostly refined existing
actions, with little useful exploration, and required substantial constraints to
train reliably. This motivates selecting the learning setup alongside the
environment. It is an experience-based concern, not a universal result that
diffusion or flow policies cannot explore.

For example, [DPPO](https://diffusion-ppo.github.io/) reports recovery behaviors
absent from its demonstrations, and [Flow Policy Gradients](https://hongsukchoi.github.io/fpo-control/)
studies reward-based training and fine-tuning of flow policies. Those results do
not establish reliable exploration for this project's pretrained VLAs, tasks,
or real-robot budgets. Direct fine-tuning remains a comparison to test.

| Candidate | Useful starting point | Main difficulty |
|---|---|---|
| Small task-specific actor, such as an MLP with a Gaussian action distribution | Conventional RL updates and relatively cheap simulation rollouts | BC initialization may be weak; sparse rewards, partial observability, and multimodal demonstrations can still make learning difficult |
| Pretrained VLA or diffusion/flow policy | Demonstrations can provide a useful initial policy and a controller for diagnosis | RL optimization, action-chunk credit assignment, inference cost, and useful exploration require validation |
| Hybrid guide and RL actor | Use the demonstration prior to help a smaller actor reach useful behavior | Handover, reference dependence, loss of teacher competence, and eventual deployment remain engineering and learning problems |

Network size, action distribution, observation representation, and training method
are separate choices. An MLP can make conventional optimization more convenient
without solving exploration. A pretrained VLA also does not guarantee an adequate
initial success rate; measure that before relying on it as a guide.

### How the reference can help

The proposed hybrid uses a VLA to bootstrap a smaller actor, then trains that actor
through simulation interaction. This is a working design to test, not an adopted
or validated training recipe.

[BeyondMimic](https://arxiv.org/html/2508.08241#S4) provides relevant reference-based
RL ideas, but its ordering differs: it first trains motion-tracking controllers
from reference motions, then builds a latent diffusion model to compose behavior.
Its tracking formulation and sampling of difficult motion segments suggest ways
to make an initial RL problem learnable. The paper does not directly demonstrate
VLA-to-MLP transfer followed by independent manipulation exploration.

| Combination | Role of the guide | Exploration implication |
|---|---|---|
| Residual RL | A frozen policy proposes actions; the RL actor adds corrections | Can learn corrections and recovery, but tightly bounded residuals constrain departure from the guide |
| Reference tracking | RL rewards following successful trajectories | Helps acquire behavior, but strong time-aligned tracking can penalize useful retries or alternative strategies |
| Guided initialization and curriculum | Guide supplies examples and reaches useful starting states; a separate actor learns the task | Offers a route to independent behavior, with harder handover and competence-retention problems |

[ResiP](https://residual-assembly.github.io/) is a close manipulation precedent for
residual RL over a frozen diffusion policy, including retries and recovery.
[Jump-Start Reinforcement Learning](https://arxiv.org/abs/2204.02372) is especially
relevant to the third option: a guide policy creates a curriculum of starting
states for a separate exploration policy. Combining a guide and RL is established
prior work; any research contribution here requires more specific evidence.

The current proposal favors guided initialization and a curriculum, with temporary
reference guidance, when independent exploration is the objective. Residual RL
remains a useful comparison and may be sufficient for some task families.

### Proposed hybrid training process

1. **Establish the guide.** Fine-tune the VLA on seed demonstrations, evaluate it
   in simulation and reality, and retain a frozen checkpoint for diagnosis. Keep
   failed rollouts. Treat successful-looking references as candidates until task
   evaluation confirms their outcomes.
2. **Bootstrap the task actor.** Use imitation initialization where effective,
   temporary reference-based shaping, and intermediate states reached through
   valid simulated execution. Begin with short remaining task horizons and move
   the starting point earlier as competence develops. Raw reconstructed real
   states require physical validity checks before use as reset states.
3. **Expand independent control.** Introduce missed grasps, displaced objects,
   interrupted contact, and partial completion. Reduce dependence on reference
   tracking or guide execution based on measured competence while retaining
   coverage of mastered behavior. Keep the task outcome objective and permit
   different timing, grasps, retries, and valid strategies.
4. **Evaluate and transfer.** Test the actor from ordinary initial states and
   held-out recovery states. If it is a simulation expert, use verified rollouts,
   including recovery sequences, to train a deployable visual policy. Evaluate
   that policy separately; successful expert behavior is not automatically
   preserved by distillation.

Robot trajectory tracking alone is insufficient for manipulation: the arm can
follow its reference while an object slips or remains untouched. Reference
guidance must be checked against task-relevant object outcomes. After a missed
grasp, reopening and retrying can be correct even though the original demonstration
has already progressed to insertion. Persistent strict tracking would discourage
that recovery.

If the actor consumes future VLA commands at inference, the VLA remains part of
the controller. For an independent actor, prefer references as training
supervision and curriculum sources. Removing a required reference input afterward
creates an additional learning problem. Guide actions also need to remain
distinguishable from learner actions in training logs and algorithm updates.

### Full-state expert versus deployable visual policy

A full-state MLP is useful as an explicitly separate simulation expert for testing
physics, rewards, and task learnability. A visual actor may instead use an image
encoder, proprioception, and history with a small action head. These policies solve
different information problems.

Full-state success does not establish RGB-policy feasibility. Hidden alignment,
contact, or mechanism state may be essential to the expert's strategy. Distilling
its rollouts must address that observability gap and preserve recovery coverage.
Deployment evaluations use RGB, proprioception, and declared calibration; any
privileged expert or evaluation signals remain separate.

### Exploration and simulator diagnosis must develop together

As the learner departs from demonstrations, it generates interactions for which
the simulator has less real evidence. Apparent discoveries may be useful strategies
or simulator exploits. Select informative new behaviors for physical validation:

1. Identify a new recovery or contact strategy and the simulator assumptions on
   which its predicted success depends.
2. Request a matched physical setup and executable replay or targeted teleoperation.
3. Compare action responses and outcomes, repair the simulator when evidence
   warrants it, and rerun fixed policy checkpoints.
4. Resume training in a separately versioned environment and evaluate on reserved
   cases. Keep environment versions fixed within each training comparison.

This connects policy exploration to [active diagnosis](#active-simulator-diagnosis-and-repair).
Constraining the learner indefinitely to demonstrated behavior would reduce the
opportunity to discover both useful recovery and important simulator errors.
Allowing exploration without checking new physical interactions risks training
against incorrect dynamics. The supported interaction coverage must grow with
the learner; reconstruction of demonstrations alone cannot establish it.

### Initial comparison and decision criteria

Compare a frozen VLA as the starting baseline, direct VLA RL, residual RL, and the
guided independent actor. Where feasible, include the small actor without guide
assistance to isolate the value of the proposed curriculum. Control real data,
task distributions, reward definitions, and observation access; label full-state
experiments separately. Report both environment steps and compute because policy
inference costs differ, and use multiple training seeds.

Measure ordinary task success, recovery from held-out failure states, valid
successful behavior beyond reference trajectories, and real execution of the new
behaviors. More action noise or greater trajectory deviation alone is not useful
exploration. Full-episode success should be reported separately from performance
on intermediate-state curricula.

Decisions still pending include the first actor and RL algorithm, whether the
actor is a simulation expert or a deployment target, reference-guidance schedules,
curriculum generation, and real validation thresholds. The experiment should test
whether the hybrid acquires transferable competence beyond the initial guide.

## Verifier design and adversarial testing

Status: initial discussion recorded; the attack-and-repair loop is a proposed
development process. Implementations, thresholds, and experimental validation
remain open. This section connects roadmap topics 7, 9, 11, and 13.

### Reward function and verifier have overlapping roles

A **reward function** supplies the numerical objective optimized by the learner.
It may reward task completion, intermediate progress, speed, or other preferences.
A **verifier** evaluates whether stated requirements have been met using available
evidence. Its output can be success/failure, partial credit, or an explicit
insufficient-evidence result.

The distinction concerns purpose, not whether the implementation is scripted or
learned. A good scripted success check is already a verifier. If the reward is
one when verification passes and zero otherwise, the verifier directly defines
the sparse reward. [Harbor](https://docs.harborframework.com/tasks/overview) uses
verifier scripts to produce numerical rewards;
[ManiSkill](https://github.com/mani-skill/ManiSkill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md)
similarly derives sparse rewards from success/failure checks and separately
supports dense reward functions.

Separating the roles is useful when adding training assistance. For closing a
latched box, shaping can encourage reaching the lid and reducing its opening angle.
Verification checks the agreed outcome: closed, latched, and stable after release.
The completion requirement must explicitly include the latch if that is intended.
Calling a function a verifier does not establish that its criteria or measurements
are correct.

### Failure modes of simple scripted checks and rewards

Simple scripts are useful when the required conditions are measurable. Problems
arise from incomplete definitions, inappropriate incentives, missing evidence,
or invalid simulator assumptions; learned checkers can have these problems too.

| Failure mode | Example | Consequence or repair direction |
|---|---|---|
| Incomplete success definition | Check lid angle but omit required latch engagement | Accepts almost-success; add the missing outcome condition |
| Poor training incentives | Reward holding an object near its destination at every timestep | Lingering can outperform completion depending on weights and termination; revise shaping or reward accumulation |
| Missing temporal conditions | Accept an object as soon as it enters a container | Counts an object that immediately bounces out; check persistence and release where required |
| Overly restrictive definition | Require the demonstrated grasp or exact orientation when alternatives are valid | Rejects successful exploration; allow equivalent outcomes and strategies |
| Fragile asset assumptions | Reuse a fixed distance threshold across differently sized objects | Misclassifies new assets; establish appropriate geometry and tolerances |
| Incorrect simulated physics | An object passes through a wall and reaches the goal region | A valid simulated predicate can describe an impossible real outcome; investigate geometry or dynamics |

A task checker cannot compensate for an incorrect physical model. Diagnose
whether the problem lies in the task definition, its measurement, reward shaping,
or simulation. Keep task completion, simulator validity, and real training benefit
as separate claims.

Optimization adds a further requirement: a checker that agrees with ordinary
demonstrations may fail on behavior discovered by RL. Specification gaming
includes both exploiting incomplete outcome definitions and accumulating shaping
reward without completing the intended task.
[DeepMind's analysis](https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)
illustrates these distinctions. An unexpected strategy that satisfies the agreed
requirements remains a valid solution.

### How data and operators establish the success boundary

1. **Propose the definition from existing evidence.** Review successful outcomes,
   intermediate states, failed attempts, and valid strategies. Ask operators what
   they check before calling the task complete. Demonstrations inform the intended
   requirement but do not uniquely define it.
2. **Collect confusing positive/negative pairs.** Request latched and unlatched
   closures, supported objects and objects still held by the gripper, full and
   partial insertion, and visually similar correct and incorrect folds. Also
   collect valid alternatives that differ from reference demonstrations.
3. **Establish labels through physical checks.** Release, inspect, or perform an
   agreed functional test when appearance is insufficient. Record the procedure,
   timing, and result alongside RGB. Two outcomes indistinguishable in the
   available video require additional evidence; more similar RGB examples cannot
   resolve that ambiguity by themselves.
4. **Reserve independent cases.** Use some evidence to author scripts, select
   tolerances, or fit a detector. Withhold other cases across assets, scenes, and
   policy behaviors for evaluation. Keep confirmed new failure modes for future
   regression testing without consuming all evidence for tuning.

This process can justify a short scripted verifier; it does not require training
a reward model. Simulation checks can use privileged state, while real checks use
available observations, inspection, or functional tests. Both implement the same
task requirements, but need not use identical measurements. Extra evaluation
measurements remain separate from the deployed policy's RGB and proprioceptive
inputs. Insufficient evidence must not be silently counted as success; its
treatment during training remains a design decision.

Learned visual verifiers are another option, with the same need for validation.
[RoboReward](https://arxiv.org/abs/2601.00675) addresses the shortage of failure
examples in success-heavy robot datasets.
[Demo2Reward](https://demo2reward.github.io/) studies reducing false-positive VLM
rewards using demonstrations. These results motivate testing data-driven methods;
they do not establish a generic visual judge as ground truth for this product.

### Bootstrap a verifier for a new task, then iterate

For a new task, the agent should draft an initial outcome contract from the task
instruction, demonstrations, object identities and affordances, and observed end
states. It should propose required objects, target relations, functional
orientation or state, release, support, and persistence. Common-sense inferences
are useful proposals, but must retain their evidence and uncertainty; a set of
successful demonstrations does not uniquely specify every valid alternative.
The agent should not wait for the user to enumerate ordinary failure cases.

Separate three outputs: **task outcome** (did the final state meet the contract?),
**execution validity** (was the simulated interaction physically credible?), and
**asset fidelity** (does the simulated object represent the observed one?). A
particular grasp style or IK checkpoint is an execution diagnostic, not a task
outcome requirement unless the task explicitly requires that method. Use
object-centric predicates and simulator state for measurable outcomes; use video
review and independent evidence to challenge those measurements. Return
`unknown` when decisive evidence is unavailable rather than forcing a label.

After the first contract draft, repeat the following cycle across multiple
verifier versions; a single pass through it is insufficient:

1. **Represent the outcome:** compile the current contract into per-object and
   scene predicates, with explicit applicable object types, evidence sources,
   tolerances, and an `unknown` path.
2. **Challenge it:** generate near-success failures and valid alternatives by
   perturbing demonstrated end states, varying assets and strategies, reviewing
   disputed clips, and searching for reward exploits. Include missing objects,
   wrong functional orientation, boundary placement, gripper support, transient
   containment, unstable stacks, and alternative grasps or placement orders when
   relevant. Do not assume all such cases apply to every task.
3. **Adjudicate independently:** compare verifier outputs with video, simulator
   state and, when collection is in scope, physical or functional tests. Keep
   constructed states distinct from action-reachable episodes; classify each
   disagreement as contract ambiguity, measurement error, implementation error,
   simulator/asset defect, or insufficient evidence.
4. **Revise and retest:** version the contract and verifier, add confirmed cases
   and valid alternatives to regressions, evaluate on held-out cases, and launch
   fresh attacks. Repeat steps 1–4 until the declared coverage and error targets
   pass under a stated test budget; report remaining unknowns rather than
   treating exhaustion of attacks as proof of correctness.

**Staging decision (2026-10-14):** the first implementation uses a basic outcome
verifier and retests all existing simulation interactions. Defer the separate
agent that reads and attacks a frozen verifier until this baseline and its
disagreements are understood. The later iterative challenge process remains the
development plan; it is not a claim about the first-pass verifier.

**Update (2026-10-15):** after the 55-report baseline and visual review, the
user authorized the separate-agent challenge. Two capped rounds are recorded in
[round 01](../real2sim/verifier/challenges/round_01/findings.md) and
[round 02](../real2sim/verifier/challenges/round_02/findings.md). They found four
reproducible constructed verifier/schema defects; all were repaired and the
55 saved labels stayed unchanged. The proposed stale-release defect is still
unconfirmed because the saved reports lack episode-final contact evidence.

Current dish-demo reports motivate this separation. A deep dish can satisfy the
existing IK grasp/containment checks while landing upside down; a tumbler can
finish in the bin but fail rim-bracketing and finger-closure proxies. The first
case also exposes a **contract gap**: the current written task allows arbitrary
arrangements but does not specify functional orientation. Record uprightness as
a proposed requirement to adjudicate, not a silently added threshold. The second
case should not be rejected as a task outcome solely because it used a different
grasp. Both clips belong in the verifier's initial challenge set.

### Proposed adversarial development loop

The user proposes giving another agent the initial verifier and asking it to
expose reward hacking or other problems, then repairing the implementation or
requesting targeted operation. This is a useful candidate for a recurring
environment-development stage.

The attacker's assignment is:

> Find reproducible cases where the reward or verifier disagrees with the task requirements, and identify the evidence needed to confirm that disagreement.

Search for false acceptance, false rejection, and reward incentives that favor
incomplete behavior. Exclusively tightening acceptance can suppress valid
exploration or produce a checker that rejects everything.

1. **Freeze the specification and implementation.** Record task requirements,
   permitted alternatives, reward, verifier, and simulator versions. The attacker
   may inspect them and write test programs, but experiments run against fixed
   versions. Task-execution exploits must use permitted commands and declared
   setup conditions; editing the verifier, logs, or physics is not such an exploit.
2. **Generate candidate counterexamples.** Inspect code for missing conditions,
   search near thresholds, perturb recorded trajectories, vary valid scenes,
   search action sequences, or train an adversarial policy. Preserve unsuccessful
   attack attempts as well as findings.
3. **Assess independently.** Require an initial setup, test fixture or executable
   actions, recorded reward and verifier outputs, and the claimed unmet or wrongly
   rejected requirement. Check reproducibility and evidence. Another agent can
   review the finding, but separate agents may share the same false assumptions.
4. **Repair or collect evidence.** Fix a confirmed implementation error; request
   targeted replay, teleoperation, inspection, or a functional test when physical
   validity or the intended requirement is uncertain. Do not silently redefine
   the task merely to reject a newly discovered strategy.
5. **Retest and retain evidence.** Keep confirmed cases as regression tests,
   evaluate repairs on withheld cases and valid alternatives, and run fresh
   attacks against a new version. Check the affected simulator components when
   the repair changes physics rather than verification.

| Candidate finding | Likely next step |
|---|---|
| A held object is accepted as placed | Check the required release and support conditions, then repair verification |
| Repeated approach and retreat earns more than finishing | Inspect reward accumulation and termination |
| An object passes through a wall to reach its destination | Investigate collision geometry, numerical behavior, or dynamics |
| A valid alternate grasp is rejected | Remove an unnecessary strategy restriction |
| A visually closed box may be unlatched | Request a latch test and improve the evidence used for verification |

### Constructed tests, reachable exploits, and physical evidence

This process can begin before a strong exploring robot policy exists. The attacker
can construct verifier tests around partial insertion, unlatched lids, unstable
stacks, asset-size variation, and gripper-supported outcomes. A constructed state
can expose an incomplete predicate. An executable rollout establishes that a
learner can reach and exploit it under the allowed interface. Report those results
separately: a teleport or physically impossible fixture is not evidence of a
reachable policy exploit.

Full-state inspection and adversarial test controllers are explicitly separate
diagnostic capabilities. They do not expand the observation inputs of the
deployable visual policy. Actual simulation episodes follow the repository trial
recording conventions described in [Proposed pipeline responsibilities](#proposed-pipeline-responsibilities).

A targeted operator request for a suspected latch error could be:

> Close this lid at several positions around the current acceptance threshold, release it, and perform the agreed latch test. Record which configurations remain secured.

Record the achieved setup and actual motions. This experiment can distinguish a
wrong threshold, insufficient visual evidence, and a missing simulator mechanism.
If the requirement itself is ambiguous, resolve that ambiguity with the task owner
before assigning success labels. The program's collection capacity supplies the
physical evidence needed to adjudicate these cases and broaden validated coverage.

### Evaluation, prior work, and product artifact

The general attack-and-repair pattern has prior art.
[Adversarial Reward Auditing](https://arxiv.org/abs/2602.01750) uses a hacker policy
to expose learned reward weaknesses in language-model RLHF. The proposed robotics
workflow adds physical experiments and routing between verifier, reward, and
simulator repairs, but its effectiveness and any novelty require independent
validation.

Compare ordinary verifier development with development using the attack loop,
starting from the same implementation and recording operator and compute effort.
Measure false acceptance, false rejection of valid behavior, and unresolved
evidence on reserved cases, including fresh attacks. Report results by failure
type and asset/scene coverage, and distinguish constructed fixtures from reachable
rollouts. Failure to find another exploit establishes only the tested coverage
under that search budget. Downstream training benefit requires a separate policy
comparison with verifier and environment versions recorded.

Each task's verifier package should include the outcome definition, measurement
procedure, implementation, confirmed counterexamples, valid alternatives, held-out
evaluation protocol, and versioned results. Independence requires evidence beyond
the score being optimized; merely re-running the same predicate cannot establish
that it expresses the intended physical outcome.

## Active simulator diagnosis and repair

### Research objective and working conclusion

> An agent can direct physical experiments that diagnose simulator errors, repair them, and improve predictions of unseen real interactions—with a limited operator budget.

The operator budget defines a controlled research comparison. For the broader
product effort, collection capacity is available: validated coverage and training
benefit are the primary objectives, while operator effort remains a reported cost.

This is a research hypothesis to test. The deliverable is a validated simulator
for training and evaluating learned policies. Start by measuring simulator
improvement with controllers and policies held fixed; evaluate downstream policy
training separately. Code-as-policy can execute diagnostic probes, but improving
that code must not count as evidence of improved simulation.

Targeted replay provides controlled input comparisons. Targeted teleoperation can
discover informative motions, reach difficult states, and expose mechanisms; its
recorded commands can then become replay probes. Select the method according to
the uncertainty being tested and available executable behavior. Measure held-out
prediction improvement and validated coverage, with collection effort, setup, and
reset time reported alongside them. Operator efficiency is a comparison metric,
not the sole product objective.

### Motivation and relation to existing work

The user reports that, when reproducing SimEX, improving the code-as-policy
controller appeared sufficient for stronger execution and demonstration capture.
This is a reported observation, not an independently verified attribution study.
It motivates separating controller robustness from simulator predictive fidelity.

[SimEX](https://arxiv.org/html/2609.38982) uses qualitative fixed-policy replay to
align its simulator and evaluates task success. Its direct-repair baseline removes
replay, hypothesis generation, and candidate screening together. The reviewed
ablations do not isolate simulator updates while retaining the same policy-repair
machinery, or measure before/after simulator prediction error on held-out real
interactions. Its results support the usefulness of the overall controller
development loop; the contribution of improved simulator fidelity remains
unisolated.

Active identification is established prior work:
[ASID](https://weirdlabuw.github.io/asid/) designs informative exploration for
simulator identification, and [ASBI](https://arxiv.org/abs/2510.15331) selects
actions using information gain for parameter estimation.
[SimOpt](https://arxiv.org/abs/1810.05687) interleaves real experience, simulator
distribution adaptation, and policy training. Novelty cannot rest on an agent
iterating between simulation and reality alone.

The candidate contribution is diagnosis across competing observation,
calibration, actuation, geometry, and dynamics errors; selection of the evidence
needed to distinguish them; and repairs validated across unseen interactions and
policies. Both parameter changes and missing mechanisms belong in scope.
Establishing novelty requires closer comparison and experiments; changing the
downstream policy type alone is insufficient.

### Diagnostic loop

1. **Locate disagreement.** Compare commands, joint responses, object motion,
   and observable grasp, slip, contact, and release events. The earliest measurable
   divergence guides investigation but does not establish its cause.
2. **Form competing explanations.** Preserve alternatives and uncertainty. For
   example, poor grasp contact might arise from geometry, gripper response, or
   friction.
3. **Select a discriminating experiment.** Compare candidate probes across the
   possible explanations. Prefer measurable prediction differences, accounting
   for placement uncertainty, sensor uncertainty, and collection cost. Reuse
   existing recordings when they already contain sufficient evidence.
4. **Collect the evidence.** Specify the object, setup tolerances, motion or
   teleoperation constraints, recording requirements, and repetitions. Record
   actual commands, proprioception, RGB, timing, and the achieved initial state.
5. **Repair the simulator.** Fit against observed responses rather than merely
   making a rollout succeed. If all candidate models fit poorly, reconsider the
   physical representation instead of indefinitely adjusting parameters.
6. **Validate independently.** Test withheld motions and initial conditions,
   including failures and previously matched interactions. Retain a repair only
   when evidence supports improvement without unacceptable regressions.

Probe success/failure boundaries as well as easy successes. Small changes in grasp
offset, speed, or grip command can reveal disagreement that repeated successful
demonstrations conceal. Reserve nearby cases for validation instead of fitting
every measured case.

### Targeted teleoperation and targeted replay

**Targeted replay** executes an agent-selected recorded or generated command
sequence in simulation and reality. **Targeted teleoperation** lets the operator
supply the motion for an agent-specified experiment. These are complementary
collection methods, and a teleoperated interaction can subsequently become a
replay probe.

| Aspect | Targeted replay | Targeted teleoperation |
|---|---|---|
| Best use | Controlled response comparisons and systematic sweeps | Unfamiliar mechanisms, difficult states, and recovery behavior |
| Advantage | Repeatable inputs make disagreements easier to investigate | Human skill makes informative interactions feasible |
| Limitation | Available trajectories may miss relevant behavior; new probes may be infeasible | Operator adaptation can conceal discrepancies if only outcomes are compared |
| Example | Repeat a grasp at several closing speeds or lift accelerations | Discover how to release a latch or recover from partial engagement |

The agent should inspect existing recordings and use short replay probes when
they answer the question and the motion is executable. Request teleoperation
directly when human skill is the practical way to discover a motion, reach the
diagnostic state, or expose a mechanism. Record the resulting command stream and
replay it in candidate simulators. Replay-first is not a mandatory sequence.

For example, to distinguish drawer friction, a spring, and a latch, request
opening to several intermediate positions, pausing, and releasing. Replay the
recorded commands against candidate models, then validate the repair at an
opening distance or speed withheld from fitting.

Replay semantics must be explicit. Command replay tests response through the
simulated controller and physics. Forcing the simulated robot through measured
real joint states bypasses part of the actuation dynamics; it can isolate other
components but cannot establish actuation fidelity. Re-running a fixed policy
also differs from replaying commands: different observations can change its
actions. Matched-scene inputs to a frozen policy can separately probe visual
sensitivity.

Initial-state estimates and RGB-derived object tracks carry uncertainty. Operator
placement is not exact ground truth. Additional identification measurements, if
available, remain separate from the deployed RGB policy's inputs.

### Evidence and initial comparison

| Claim | Required evidence |
|---|---|
| Simulator prediction improves | Lower held-out error under recorded commands, measured through motion, event timing, slip, release, and failure boundaries |
| Repairs generalize | Improvement across new initial conditions, action sequences, and fixed policies not used for diagnosis |
| Simulation benefits learned policies | Better held-out real performance after training in the revised simulator, with matched recipes, data and compute budgets, and multiple seeds |

An initial diagnostic experiment can isolate the first two claims. Product
acceptance also requires the third claim; diagnostic accuracy alone does not
establish training value. A revised simulator may correctly predict a real failure
and therefore reduce simulated task success. Prediction improvement should not
be judged by increasing simulated success or
by a small success-rate gap alone: simulation and reality can both fail.

One proposed diagnostic pilot uses two task families and deliberately introduced
calibration, timing, geometry, and friction errors, including combinations. Task
selection and this pilot design remain open. Known injected errors support
diagnosis scoring; real-world cases also need independent predictive tests where
the true physical parameters are unknown.

Compare targeted replay only, targeted teleoperation only, and a hybrid that
selects between them. Include passive task-demonstration collection or a fixed
probe suite as a baseline for the value of active selection. Hold the simulator
fitting method and operator-time budget constant. Count setup, resets, failed
attempts, and execution; report compute and agent cost separately. Freeze metrics
and reserve evaluation cases before adaptation. Exact budgets, tolerances, and
acceptance thresholds remain to be decided.

## Targeted collection workflow

Treat operator collection as a way to answer specific uncertainties. A request
should state the competing explanations, the controlled change, the observations
and telemetry to record, and the result that would distinguish those explanations.

| Collection type | Example request | Primary topics |
|---|---|---|
| Asset inspection | Rotate an object; expose its underside, contact surfaces, and moving parts; include a metric reference. | 1, 3, 6 |
| Visual capture | Observe the same object and arrangement under controlled lighting and viewpoints. | 2 |
| Mechanism probing | Operate one mechanism; pause and release it at intermediate states. | 3, 4, 7 |
| Controlled motion | Repeat comparable motions at different speeds, loads, or grip commands with synchronized telemetry. | 4, 5, 6 |
| Strategy coverage | Show a blocked approach, alternate grasp, bimanual stabilization, or regrasp. | 8, 10, 11 |
| Failure and recovery | Produce a controlled miss or partial engagement, then recover. | 7, 9 |
| Verifier counterexample | Reproduce a suspicious acceptance or rejection; record a functional test and a nearby valid alternative. | 7, 9, 11 |
| Independent policy evaluation | Run fixed policies on reserved real cases and compare training conditions. | 13 |

For example, if two candidate drawer models predict different behavior after
release halfway open, request that release test. If they differ only under fast
motion, request matched slow and fast trials. Ordinary complete-task episodes
and diagnostic captures serve different purposes.

## Proposed pipeline responsibilities

The shared platform should provide the calibrated robot, action interface,
camera and timing model, trial recording, and evaluation infrastructure. Task
families then provide the appropriate physical representations and validation
methods for rigid objects, articulated mechanisms, deformables, or other domains.

Each generated task package should contain:

- Visual assets, collision geometry, mechanisms, and functional annotations.
- Physical parameter estimates, uncertainty ranges, and supporting evidence.
- Task definitions, initialization constraints, and a verifier package with its
  measurement procedure, valid alternatives, counterexamples, and evaluation results.
- Training scenario distributions, including difficult and recoverable states.
- A separately identified reference controller or demonstration generator.
- A declared observation/action interface, supported training adapters and recipes,
  and evaluated checkpoints where available.
- Physical tests, held-out real comparisons, and known unsupported behavior.
- Versioned validation reports, regression cases, and declared coverage limits.

For implementation trials, follow the repository's [AGENTS.md](../AGENTS.md):
create a unique trial directory and `info.txt` before execution; retain failures;
keep observations, reports, renders, and audits together; and export the complete
actual top-camera video by default, including failed episodes. Wrist video export
requires an explicit request. Agent-in-the-loop trials also require `traj.md`,
with missing telemetry marked unknown and agent assessments separated from the
independent final evaluation. Postprocessing belongs to the existing trial.

## Lessons from the previous simulator work

These observations are from simulation development, not evidence of real-robot
transfer:

- Changing an object's yaw exposed wrist limits and required a physical regrasp.
  Geometry variation can change the required strategy, not just its coordinates.
- A rounded plug could be geometrically seated while contact jitter prevented
  the required stability dwell. Visual fit, collision behavior, numerical
  stability, and evaluation must be checked separately.
- Successful demonstrations used full simulator state and tuned control code.
  They established feasibility in tested layouts without establishing RGB-policy
  learnability, arbitrary-layout coverage, or training benefit on the real robot.

## Discussion record

For each topic, record agreed decisions, unresolved questions, requested evidence,
and acceptance tests here or within its numbered section. Cross-topic discussions
are recorded in [Product design and comparison with LLM agent RL environments](#product-design-and-comparison-with-llm-agent-rl-environments),
[Policy choice and exploration](#policy-choice-and-exploration),
[Verifier design and adversarial testing](#verifier-design-and-adversarial-testing), and
[Active simulator diagnosis and repair](#active-simulator-diagnosis-and-repair).
The [SimFoundry review](#simfoundry-review-against-the-roadmap) supplies a provisional
coverage assessment. Individual roadmap topics and experimental acceptance
criteria remain open; proposals and novelty claims are not validated results.

### Current positions and open decisions

| Discussion | Position recorded | Still open |
|---|---|---|
| Product scope | Scalable, versioned RL environments backed by physical evidence; data and collection capacity are available | First supported task families, acceptance thresholds, and cost/benefit targets |
| Tool use | Authoring and training tools are available; reliable general manipulation primitives cannot be assumed | Concrete platform interfaces and evaluated training integrations |
| Policy choice | VLA guidance plus an independent RL actor is a candidate; MLPs do not automatically solve exploration | Actor inputs, algorithm, curriculum, residual/direct-RL comparisons, and deployment or distillation path |
| Verifier | Scripted checks can serve as verifiers; adversarial tests should expose false acceptance and false rejection | Task definitions, measurement, adjudication, and validated attack/repair procedures |
| Active diagnosis | Replay and teleoperation are complementary; physical evidence determines whether to repair verification, rewards, or simulation | Probe selection, pilot tasks, held-out evaluation, and demonstrated training benefit |

The earlier operator-budget research objective is retained verbatim above for
controlled comparisons. It does not impose a collection bottleneck on the product.
Code-as-policy remains a reference or diagnostic instrument; its improvement alone
does not establish better simulation or learned-policy training.

### Keep improvement claims attributable

The discussion raised a recurring concern: changing the policy, verifier, and
simulator together makes the cause of a performance change difficult to identify.
Use distinct comparisons, even when development iterates across all three:

| Claim being tested | Comparison |
|---|---|
| Verifier improves | Evaluate old and new verifiers on the same reserved cases with independently established outcomes |
| Simulator improves | Compare versions against the same held-out real command/response records; use fixed policies separately to test closed-loop agreement |
| Learning recipe improves | Hold the environment, verifier, observation access, and data fixed; compare recipes with reported training budgets and seeds |
| Revised simulation improves real training | Train under old and revised simulators with matched recipes and data; evaluate resulting policies using a fixed real task protocol |

Targeted new evidence can guide the next iteration, but retain separate holdouts
for acceptance. Record revisions to task definitions and verification explicitly;
a changed success threshold must not appear as a policy or simulator improvement.

### Discussion TODOs

- [x] **Record product, policy, and diagnosis discussions.** Preserve
  the SimFoundry coverage assessment, practical tool limitations, policy options,
  and the distinction between proposals and validated results.
- [x] **Record the initial verifier discussion.** Reward versus verification,
  scripted-check failures, use of data and operators, and the proposed adversarial
  loop are documented in [Verifier design and adversarial testing](#verifier-design-and-adversarial-testing).
- [ ] **Finalize verifier design and validation for the first task families.**
  Choose outcome definitions, measurement procedures, tolerances, treatment of
  insufficient evidence, and scripted or learned implementations. Specify attacker
  access, search methods, independent adjudication, held-out cases, regression
  requirements, and acceptance thresholds. Validate both error rates and effects
  on policy learning before treating the approach as established.
- [ ] **Select the policy experiment.** Choose the guide and learner, declare
  full-state versus visual inputs, define the handover/curriculum, and compare
  recovery and real transfer with direct and residual RL.
- [ ] **Specify the diagnosis pilot.** Choose task families, probe selection,
  replay/teleoperation comparisons, held-out physical predictions, and attribution
  controls before implementing the experiment.
- [ ] **Define the first product acceptance criteria.** Audit available data and
  telemetry, select supported interaction families and scenario coverage, and
  establish simulator, verifier, throughput, and real training-benefit thresholds.
- [ ] **Continue the numbered roadmap.** Discuss unresolved fidelity and collection
  requirements one topic at a time; the cross-topic proposals do not resolve all
  13 topics.
