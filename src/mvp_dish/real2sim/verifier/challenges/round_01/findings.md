# Round 01: independent challenge and adjudication

Baseline: [baseline.json](baseline.json). The challenger was read-only and
submitted three distinct issues, plus one threshold question. The owner ran the
two minimal reproductions against the frozen verifier. None of these cases is a
confirmed mislabel among the 55 saved interaction reports.

| ID | Status | Finding and evidence | Classification |
|---|---|---|---|
| C01 | Confirmed constructed false pass | An inverted bowl with both initial and final quaternions `[0,1,0,0]` returns `pass` when the other checks pass. The verifier compares the two poses, yielding cosine 1, although the opening points down. See `reproduce.py`. The current IK runner starts objects upright, so this was not observed in the saved set. | Orientation measurement error. |
| C02 | Confirmed schema false failure | Two distinct bowls can share one asset type. With `requested_assets=["bowl","bowl"]` and two object rows keyed only by `asset="bowl"`, inventory fails and final state cannot distinguish the two. See `reproduce.py`. All 55 saved reports happen to use unique asset names, and the current IK runner rejects duplicate asset names at preflight. | Instance identity/schema gap. |
| C03 | Unconfirmed prospective false pass | `gripper_clear_after_release` is recorded when each object's placement finishes, then reused as an episode-final release check. In a multi-object job, a later arm could re-contact the earlier object. No saved report shows that re-contact; the final arm-object contact state is absent. | Missing final-state measurement. |
| C04 | Open contract question, not counted as a defect | The current cosine threshold passes a vessel tilted up to almost 60 degrees. Whether that is still functional needs a task-specific tolerance and stronger human evidence. | Contract ambiguity. |

The challenger reviewed the representative human end-state sheets and one full
human episode. An apparent sideways cup in a wrist-camera image was upright in
the top view. **No defensible human-demo counterexample to the upright rule was
found** in this round; that rule remains provisional for dishware beyond the
user-corrected deep dish.

The round is capped at two confirmed defects and one unresolved measurement gap.
It does not pad the list to five. After repair, rerun the 55 saved reports and
record both the regression outcomes and any label changes.

## Repair and retest

- C01: repaired by using each object's declared local functional-up axis and
  final quaternion. If the axis is unavailable, orientation is `unknown` unless
  a final-state visual review resolves it. The constructed inverted bowl now
  fails.
- C02: the verifier accepts unique `instance_id` values and separate final
  states for repeated asset types. A legacy report with two `bowl` rows but no
  instance IDs now returns `unknown` rather than `fail`; a report with distinct
  IDs can pass. The IK runner's duplicate-asset restriction remains a separate
  input-generation limitation.
- C03: unchanged pending an episode-final contact measurement and a reachable
  counterexample. C04 remains a contract question.

Regression tests and `reproduce.py` pass. Retesting the 55 saved reports gives
the same **30 provisional passes, 24 failures, 1 unknown**; none contains
duplicate asset names or final quaternion telemetry, so these repairs do not
change a legacy label. The new runner's declared local-axis path has syntax and
unit checks, but still needs a fresh Isaac run.
