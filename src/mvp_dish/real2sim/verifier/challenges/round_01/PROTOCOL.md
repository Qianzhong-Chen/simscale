# Task-success verifier challenge: round 01

The frozen inputs and hashes are in [baseline.json](baseline.json). The
challenger may inspect human demonstrations, saved simulation videos and reports,
and run the frozen verifier on copied reports or constructed states. It must not
edit the baseline verifier, source labels, or source reports during discovery.

Submit at most **five distinct, evidence-backed claims** in this round. Three to
five is the target, but fewer is correct if the evidence does not support more.
For each claim, record:

1. The exact source video/report or constructed state, and how to reproduce it.
2. The frozen verifier's predicate values and episode result.
3. The claimed task outcome, with frame/state evidence and uncertainty.
4. Whether the case is action-reachable or only a constructed state.
5. The suspected cause: contract ambiguity, measurement error, implementation
   error, simulator/asset defect, or insufficient evidence.

The owner adjudicates each claim independently of the challenger. Confirmed
cases become regression tests or contract examples before rules change. Cases
without enough evidence remain unresolved; they are not counted as verifier
failures. Re-run the full 55-report baseline after each accepted revision and
record changed labels. Challenge the revision again in a later round.

Priority in this first round: false passes, false failures, valid alternatives,
and the inferred requirement that all dishware end upright. Do not count the
already-known inverted deep dish, smoky tumbler, or radius-proxy false negative
as new findings.
