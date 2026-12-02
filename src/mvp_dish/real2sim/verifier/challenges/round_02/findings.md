# Round 02: challenge after first repair

The frozen revised inputs are in [baseline.json](baseline.json). The independent
challenger submitted two new constructed cases and no confirmed mislabel in the
55 saved interaction videos. The owner reproduced both against the frozen
round-02 verifier before repair; [reproduce.py](reproduce.py) records the cases.

| ID | Adjudication | Evidence and correction |
|---|---|---|
| R02-1 | Confirmed evidence-arbitration bug | The saved [inverted deep-dish video](../../../ab_test/team_a/output/interactions/success/single_marble_white_deep_dish_seed_0.mp4) is visually labeled `down` and fails. Adding a contradictory final identity quaternion and declared +Z functional axis to a copy of its report made it pass. This is a constructed metadata error, not a change to the source report. Numeric and reviewed orientation disagreement now returns `unknown` with both evidence sources recorded. |
| R02-2 | Confirmed inventory false failure | A requested cup with all positive checks failed solely because `final_checks` also contained an untouched distractor. The verifier now requires final states for all requested instances while allowing unrelated telemetry keys. |

Both constructed cases now return the intended `unknown` and `pass`,
respectively. The 18 relevant unit tests pass. The 55-report retest remains
**30 provisional passes, 24 failures, 1 unknown**; these metadata conditions do
not occur in the saved reports. No third defensible issue was added merely to
reach a numeric quota.

Open from round 01: final arm-object contact is still not measured, so a stale
release flag could cause a false pass after a later arm re-contacts a previously
placed object. That is a measurement task for a fresh Isaac run, not a confirmed
saved-video failure.
