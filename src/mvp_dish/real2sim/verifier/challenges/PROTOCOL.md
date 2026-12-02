# Simulator-backed verifier challenges

A report-only counterexample is a hypothesis. To claim that a challenge attacks
the **current** task-success verifier, save a reproducible simulator state and
run the frozen verifier on telemetry from that state. Keep the source simulator
measurements separate from the verifier input so a missing predicate cannot be
silently supplied as a label.

For final-state predicates (containment, orientation, support, stability, and
release), a settled final state with the actual task assets and bin is enough.
Use a short state transition only when the failure depends on history, such as
a release measurement that becomes stale after later re-contact. A full YAM IK
pick-and-place is unnecessary unless the challenge specifically concerns grasp
or trajectory validity.

Each case must save:

1. A script that creates the Isaac scene and can be rerun.
2. A final-state image or video, plus the relevant simulator measurements.
3. The exact verifier input, visual review input if any, and verifier output.
4. An explicit expected outcome, showing which task condition the current
   verifier misses. Assertions should reject a scene that failed to realize the
   intended physical state.
5. Limits of the proof, especially proxy grippers, inferred support, or missing
   measured contacts.

Use contact-sensor data when the claim depends on contact. A visible near-touch
or manually edited JSON field alone does not establish a physical attack.
Retest the frozen verifier first; repair and regression testing are separate
steps after the finding is accepted.

For object-state reward-hacking searches, vary actual asset poses and stacks in
the task bin, let every object remain dynamic, and measure a real dwell. Check
the exact compiled mesh footprint when a conservative bound is inconclusive.
Replay a selected final state in a **fresh simulator process** before calling
it a confirmed attack: a pile that stands only after a sequence of test-state
teleports may be a contact-cache artifact. Separate simulator facts (pose,
contact, footprint, motion) from the semantic judgment (whether that placement
fulfills the task). Record any disputed semantic label as pending adjudication.
