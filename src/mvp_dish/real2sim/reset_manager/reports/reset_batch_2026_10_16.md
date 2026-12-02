# Reset manager: ten first-frame Isaac scenes

Two random seeds were run at each object count from one through five, using
`batch_resets.py` with seed base `20261016`. All ten selected scenes passed the
conservative bounds check and isolated Isaac tabletop check. No robot motion
or manipulation ran. The per-scene first frames, `batch_manifest.json`,
`summary.json`, and `contact_sheet.png` are in
`../../output/verifier_reset/batch_2026_10_16_10scenes/`.

| Objects | Seeds | First batch result |
| --- | --- | --- |
| 1 | 20261026, 20261027 | 2 passed, one attempt each |
| 2 | 20261036, 20261037 | 2 passed, one attempt each |
| 3 | 20261046, 20261047 | 2 passed; second required two attempts |
| 4 | 20261056, 20261057 | 2 passed; first required two attempts |
| 5 | 20261066, 20261067 | 2 passed; first required two attempts |

The three retries exposed undersized catalog bounds for the handles of
`wood_umber_mug`, `pale_yellow_mug`, and `blue_table_white_mug`. Isaac audited
the authored USD bounds, rejected the initial layouts, and resampled poses
with the same bin and objects. After correcting the three catalog and registry
bounds, each of those seeds passed again on its first attempt under
`../../output/verifier_reset/catalog_fix_checks/`. Across all accepted first
batch scenes, the smallest conservative pair gap was 18.3 mm and measured
non-table contact force was zero. The first frames were inspected together in
the contact sheet; they show distinct bin/object layouts without visible
overlap.

This check covers the actual asset USDs on the isolated tabletop for 1.5 s.
It does not yet certify clearance to the full YAM station or robot.
