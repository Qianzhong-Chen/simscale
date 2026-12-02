# scenario/cap: privileged-state code-as-policy (CaP) experts (pim-scenario)

> **Rule for every scripted expert (user, 2026-11-17).** It follows the demos' task structure: **one arm works at a
> time, never both arms on different objects.** Match the task structure first (which arm handles which object, in what
> order, and no parallel work on different objects); only then match speed, acceleration and gripper timing. Aggregate
> motion statistics such as "both arms moving %" are not targets.
>
> **Neither existing CaP version follows this rule.** v4 (`cap_*_v2`) is parallel-arm and does not follow the demo
> pattern. Its data was used in the scene+real and scene+object+real fine-tunes on 2026-11-17, and those runs were left
> running. v3/v3b (`cap_*_v1`) moves both arms at once less often, but one arm often waits holding its object while the
> other works on a different object (see "Task structure" below). A future expert must be rebuilt one arm at a time.
>
> **Rule: copy the demos' motion pattern, including human preferences (user, 2026-11-17).** Approach, grasp choice and
> object order follow what the operators do in the demos, not what is easiest to script. **Cups: insert a finger into
> the cup and pinch the wall or rim; never wrap the cup body.** The user's example of the wrong grasp is
> `cap_091502_v2/place_the_mixed_dishes_into_the_plastic_bin/episode_01a1ea97-964b-7b33-a502-7c0804cebc21` (seed
> 105026): both cups are held around the body, with the gripper about 0.70 / 0.77 open (1 = open).
>
> **Cup grasps in the existing sets** (expert grasp log cross-checked with the recorded gripper state while holding;
> `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap/cup_grasps_20261117.json`):
> - **091502, v3b and v4 (`cap_091502_v1`, `cap_091502_v2`): both cups body-wrapped in 11/11 episodes each.** The
>   gripper is 0.65-0.79 open while holding them. This does not follow the demos.
> - **085952, v3 and v4 (`cap_085952_v1`, `cap_085952_v2`): the tumbler is rim-pinched in 11/11 each, not body-wrapped.**
>   The gripper is 0.07-0.08 open, and a wrist-camera frame shows the wall between the fingers with one finger inside.
>   The grasp type is insert-and-pinch, but the approach (from above-forward) has not been checked against the demos.

Scripted bimanual experts for the real-failed matched scenes, run in-process by the shared recorder
(`common/recorder/record_runner.py --policy py:<file>:<Class>`). They read privileged state (`priv`: object/bin
poses, joints, link_6 poses) and emit absolute 30 Hz joint + gripper targets (1 = open). They never write to the
simulator.

| File | Role |
|---|---|
| `kinematics.py` | NumPy YAM kinematics: USD revolute-chain FK (the AlphaNIST `collection.py` recipe, constants extracted from the matched-eval robot USD `yam_xdof_crankshaft_serrated_collision_v2.usd`), analytic Jacobian, damped-least-squares IK on the pad-centre pose (position + full orientation, optional free axis, active-set joint limits), batched many-seed IK (`ik_global`). |
| `collision.py` | Coarse gripper-vs-bin clearance check (gripper housing, fingers and wrist camera sample points vs the bin's outer box) used to pick grasps that do not hit the crate. |
| `cap_core.py` | Expert base class: one generator program per env and arm; teleop-like motion primitives (min-jerk joint moves, straight Cartesian moves with per-tick IK, min-jerk gripper close/open, settle-and-correct), per-episode variation, FK check against `priv["link6_pose"]`, JSONL phase log. |
| `expert_085952.py` | Scene 085952_579_512f016d (jade plate + dark tumbler, blue crate). |
| `expert_091502.py` | Scene 091502_838_b7bdf76d (gray tub; orange/green cups in the far corners, red bowl, small mustard plate). |
| `mock_run.py` | CPU dry run (perfect tracking, objects kinematically attached to a closed gripper): catches exceptions and IK dead ends before a GPU job. No contact physics. |
| `run_cap.sh` | Wrapper around `common/recorder/record_drive.py` for CaP jobs (through `common/gpu_gate.sh`). |
| `freeze.sh` | Write-once code snapshot `frozen/<tag>/` used by every GPU job, so editing the working files never changes a queued or running job. |
| `summarize_run.py` | Per-env verifier verdicts, per-object failed checks, time-to-pass, and the expert's phase log of a run. |
| `teleop_match.py` | Joint-speed / gripper-timing / hold statistics of recorded CaP episodes vs `scenario/teleop_profile.json`. |
| `cap_check.py` | Per-episode check of exported episodes against the lead's guard (every commanded joint within the teleop p95 speed/acc caps, every tick). |
| `kin_report.py` | CaP vs teleop per-joint speed / acceleration p50 / p95 / max (wraps `scenario/teleop_kin_limits.py`). |
| `write_manifest.py` | `<record_dir>/cap_manifest.json`: every rollout with verdict, time-to-pass, cap compliance, asset-defect tags, code version; first N passes marked. |
| `run_091502_gate_collect.sh` | 091502 dev gate (first 10 t1 variants) and, if >= 5/10 pass, the collection until 10 passes, in one GPU-gate slot. |

(Results and numbers: see the sections below; filled in from the runs listed there.)

## How to run

```bash
cd <repo>          # /home/david_chen/yamlab on the workstation, /data/david_chen/yamlab on dgx02
src/mvp_dish/policy_improve/scenario/cap/freeze.sh <tag>          # write-once code snapshot for the job
src/mvp_dish/policy_improve/common/gpu_gate.sh 8 pim-scenario-cap -- \
  src/mvp_dish/policy_improve/scenario/cap/run_cap.sh <record_dir> <run_name> <scene_set_dir> \
    "py:<repo>/src/mvp_dish/policy_improve/scenario/cap/frozen/<tag>/expert_085952.py:Cap085952" \
    '{"debug_dir": "<record_dir>/runs/<run_name>/cap_debug"}' <repeats> 30 [--no-record] -- <scene ids...>
~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/scenario/cap/summarize_run.py <record_dir>/runs/<run_name> [--events]
~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/scenario/cap/cap_check.py <record_dir>
~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/scenario/teleop_kin_limits.py --compare <record_dir>/place_the_mixed_dishes_into_the_plastic_bin
```
Time limit: 30 s per object (the matched-eval rule; 60 s for 085952, 120 s for 091502). No policy server.

## Motion model (cap_core.py)

- Every arm command is the expert's absolute 30 Hz target (the recorded training action).
- **Joint speed / acceleration caps (the lead's guard, 2026-11-17):** every segment is time-scaled (min-jerk) so that each
  commanded joint stays within `CAP_MARGIN` = 0.85 of the real-teleop moving-sample p95 caps
  (`scenario/teleop_kin_limits.json`: speed 0.71-1.03 rad/s, acceleration 12-18 rad/s^2 per joint). The shaper first
  solves the whole joint path (Cartesian moves: sequential IK every 4 mm / 0.02 rad, lightly smoothed), then picks the
  shortest duration whose discrete 30 Hz speed and acceleration are below the caps (exact check on the emitted
  commands, lengthened 8 % at a time). Nothing is clipped after the fact. Long transfers are joint-space min-jerk moves
  (with a via point if the pad would dip).
- Gripper: min-jerk close over 1.0 s, open over 0.9 s.
- Per-episode variation (seeded by the scene seed): grasp-point jitter +-1 cm along the rim / +-2 mm radially, speed scale
  U(0.8, 1.2) on the nominal speeds (the caps always bound the result), +-1 cm placement jitter.
- Both arms run concurrently; they coordinate through flags (e.g. the tumbler pick starts once the plate is lifted, and
  the tumbler goes over the crate only after the right arm has left it).

## Scene 085952_579_512f016d (jade plate 26.3 cm + dark tumbler -> blue crate on the right)

Asset defects (tagged in every episode's `sim.policy.asset_defects` and in `expert_args.tag_asset_defects`):
`crate_width` (inner short side 26.4-27.2 cm vs a 26.3 cm plate) and `rim_pinch_twist` (the sim plate pivots in a
rim pinch more freely than the real one). Neither is worked around: no object writes, no penetration tricks.

**Strategy** (all closed-loop on privileged poses, re-planned at every phase start):
- **Plate, right arm, no handover.** The right arm rim-pinches the plate's back-right rim: jaw radial, fingers
  tilted about 45° along the rim tangent, descending vertically onto the rim.
  - The pinch is chosen over plate-plane angle (20-60° from the crate's long axis), finger tilt and jaw sign. It is
    the first candidate whose whole gripper (housing, fingers, wrist camera) clears the crate's outer box by
    ≥15 mm at via, pre-grasp and pinch, and whose lift chain is IK-feasible.
  - A slow tip-up follows: the plate pivots on its far edge, then hangs tilted about 55-60° below the pinch.
    The wrist turns from the pinch tilt toward a near-horizontal forward-left approach as it rises, because the YAM
    can't hold a top-down approach above about 15 cm.
  - The plate is carried on edge over the crate wall, with its lowest point at least 3 cm above the rim.
  - It is centred over the crate's -y half using its privileged pose, lowered until its lowest point is 1 cm above
    the floor, and released.
  - It ends flat on the floor or leaning 30-40° on a wall. With 1-9 mm clearance it sometimes wedges nearly flat
    between the walls instead (crate_width).
- **Tumbler, left arm.** The left arm moves above the tumbler at t=0 and picks it once the plate is lifted, so the
  hold stays short.
  - Grasp: rim pinch on the tumbler's left (+y) rim, jaw radial, fingers tilted 45° forward.
  - It lifts the tumbler 12 cm and waits until the right arm has released the plate and left the crate.
  - It carries the tumbler over the crate's free +y end and releases it about 2.5 cm above the rim, aligned on the
    privileged tumbler pose.
  - This replaces the real failure, a left→right handover beside the crate wall, with a direct placement.
- **End.** Both arms retreat and park at their start pose. The verifier then needs both grippers more than 10 cm
  from the objects and 2 s of stability.

## Scene 091502_838_b7bdf76d (gray tub; orange cup and green cup in the far back corners, red bowl, mustard plate)

**Strategy:**
- **Arm assignment.** The left arm does the red bowl then the orange cup. The right arm does the mustard plate then
  the green cup.
- **Order.** Both near objects first, in parallel. Then straight to the far cups with no park phase; parking early
  was the sim and real failure.
- **Bowl and plate.** Rim pinch: jaw radial, fingers tilted along the rim tangent, on the rim side facing the arm,
  with the gripper clear of the tub by ≥15 mm.
- **Cups.** Body grasp from the arm's side so the cup cannot tip. **Does not follow the demos** (user, 2026-11-17):
  the demos insert a finger into the cup and pinch the wall or rim. See the rule at the top.
  - Approach horizontal or slightly pitched, pads across the body at 4.5 cm height, wrist above the pads so the hand
    clears the table.
  - The hand re-centres on the cup's privileged pose before closing.
- **Lift and carry.** Every pick is lifted straight up first, clearing the corner posts. Every carry crosses the tub
  wall with the object's lowest point at least 3 cm above the rim.
- **Slots and release.** Objects are lowered to about 1.2 cm above the floor and released in fixed tub slots: bowl
  front-left, plate front-right, cups back-left and back-right.
- **One arm over the tub at a time** (a tub lock).

### 085952 results

| Run | Code | Scenes | Pass | Time-to-pass (s) | Note |
|---|---|---|---|---|---|
| smoke1 (dev, no record) | v1 | matched scene x4, 45 s/obj | 4/4 | 34.6 / 37.6 / 40.7 / 44.0 | `yamlab_output/.../scenario/cap/dev/runs/smoke1` |
| t1eval10_v1 (dev, `_dev/`) | v1 (uncapped) | t1 s102000-009, 60 s | **8/10** | median 37.9, max 46.8 | fails: gripper hit the crate wall at the pinch (s102004: fixed in v2 by the clearance-aware pinch choice); plate wedged nearly flat 1.5 cm above the floor between the crate walls, verifier `supported` fail (s102003, crate_width) |
| collect_b1_v3 + collect_b2_v3 | v3 (capped) | t1 s102010-020, 60 s | **11/11** | 30.2-39.6, median 35.1 (first 10: 33.7) | `cap_085952_v1/` (manifest `cap_manifest.json`, first 10 marked) |

All 11 collected episodes stay within the teleop caps at every tick (max ratio to cap 0.849). v1 dev episodes exceed
them (ratio 1.0-1.5), so they are not counted. Plate end states in v3: flat on the floor 3/11, leaning 31-45° 8/11 (no wedged plate in the collection).

### 091502 results

| Run | Code | Scenes | Pass | Time-to-pass (s) | Note |
|---|---|---|---|---|---|
| t1eval10_v3b (dev, `cap_091502_v1/_dev/`) | v3b (capped) | t1 s105000-009, 120 s | **10/10** | 65.9-76.2, median 70.5 | all within the teleop caps; batch 1 first rejected by the export validator v3 (cup-grasp false negative, fixed in v3.1), re-exported |
| collect_b1_v3b + collect_b2_v3b | v3b (capped) | t1 s105010-020, 120 s | **11/11** | 60.3-82.3, median 68.0 (first 10: 67.8) | `cap_091502_v1/` (manifest `cap_manifest.json`, first 10 marked); all within the caps (max ratio 0.850) |

Every cup was grasped by the body on the first try (finger state about 0.74 when closed) and every near object on the
first rim pinch. Bowls and plates end flat (tilt 0°), cups upright.

## FK / IK validation

- **FK vs `priv["link6_pose"]`.** At tick 0 the error is 0.000 mm and 0.000°. The maximum over whole episodes is
  ≤0.001 mm on every env of every run (logged every 150 ticks as `fk_err_max_mm` in `cap_debug/*.jsonl`).
- **FK vs `alphanist/collection.py` `ArmKinematics`.** On 1000 random joint vectors the max difference is
  1.4e-15 (both use the same USD chain). The chain constants match the USD exactly (`kinematics.chain_from_usd()`).
- **Start pose.** The real-data TCP lands at (0.208, 0.008, 0.342) m in the base frame, matching pim-object's audit
  (0.22, 0.01, 0.34).
- **IK on 200 random reachable 6-DoF pad poses.**
  - `ik_global` (48 seeds, batched): 200/200 solved; position error median 0.53 mm (p99 1.34 mm); rotation error
    median 0.07° (p99 0.50°); about 27 ms per solve.
  - Local DLS from a seed within about 0.1 rad: 200/200.
- **Pad position at gripper close (sim, measured FK vs plan).** 0.1-2.6 mm. The exceptions are the two v1 crate
  collisions (13-44 mm), which led to the clearance check.

## Teleop match (commanded actions; `teleop_match.py`, `kin_report.py`)

| statistic | teleop (90 real eps) | CaP 085952 (11) | CaP 091502 (11) |
|---|---|---|---|
| joint speed, moving ticks, p10/p50/p90/p99 (rad/s), left | 0.09/0.27/0.95/1.94 | 0.08/0.23/0.66/0.81 | 0.08/0.25/0.57/0.74 |
| same, right | 0.09/0.29/1.01/2.15 | 0.09/0.34/0.70/0.85 | 0.08/0.26/0.59/0.81 |
| gripper close transition p10/p50/p90 (s) | 0.37/1.00/1.77 | 0.90/0.93/1.17 | 0.87/0.97/1.23 |
| gripper open transition p10/p50/p90 (s) | 0.33/0.87/1.67 | 0.80/0.87/1.03 | 0.77/0.87/1.13 |
| hold close→open p10/p50/p90 (s) | 1.5/3.8/7.7 | 10.2/13.4/18.6 | 12.4/17.7/36.1 |
| share of ticks with both arms moving, p50 | 0.74 | 0.25 | 0.30 |

Per joint, moving samples (`teleop_kin_limits.py --compare`; ranges over the 6 joints, both arms):

| | teleop p50 / p95 / max | CaP 085952 p50 / p95 / max | CaP 091502 p50 / p95 / max |
|---|---|---|---|
| speed (rad/s) | 0.15-0.22 / 0.71-1.03 / 4.3-13.2 | 0.14-0.31 / 0.45-0.82 / 0.55-0.87 | 0.12-0.20 / 0.35-0.66 / 0.60-0.86 |
| acceleration (rad/s^2) | 1.8-2.7 / 12.3-17.8 / 78-224 | 0.17-0.52 / 0.76-1.96 / 1.3-4.9 | 0.12-0.25 / 0.48-1.09 / 0.8-3.6 |

**How CaP differs from teleop:**
- Peak speeds and gripper timing match.
- CaP motion is much smoother: acceleration p95 is about 10× below teleop. Teleop commands carry hand jitter.
- CaP holds objects longer, because the caps slow the carries and arms wait for the crate, the tub lock or the
  other arm.
- CaP arms are both moving only about a quarter of the time, against 0.74 for teleop.
- Files: `yamlab_output/mvp_dish/policy_improve/scenario/cap/{kin_compare,kin_report,teleop_match}_cap_*_v1.json`.

## Failure modes seen (all runs)

1. **Gripper vs crate wall at the plate pinch.** v1, 085952 s102004: the wrist hits the crate when the plate lies close
   to it. Fixed from v2 by the gripper/crate clearance check (≥15 mm) when choosing the pinch.
2. **Plate wedged between the crate walls.** v1, 085952 s102003: the plate fell nearly flat, 6.6° tilt, 1.5 cm above the
   floor, held by wall friction; the verifier fails `supported`. This is the crate_width defect: a 26.3 cm plate in a
   26.4-27.2 cm crate. It was not seen in the 11 v3 episodes (3 flat on the floor, 8 leaning 31-45°). An optional
   `plate_lean_off` placement exists but is unused and untested on GPU.
3. **Export validator false negative on cup body grasps.** Validator v3, fixed in v3.1 by the recorder owner. Not a
   policy failure.

No verifier failure in 22 v3/v3b collection rollouts plus 10 v3b dev rollouts. The scenes are t1 perturbations
(±3 cm, bin ±2 cm/±3°) of one layout each, so this says nothing about wider layouts.

## Code versions (`frozen/<tag>/`, write-once; each episode records the expert file's sha256)

| Tag | Change | Used for |
|---|---|---|
| (working copy at the time) v1 | first expert, no joint caps | 085952 smoke1 + t1eval10_v1 (dev only; exceeds the caps, not counted) |
| v1_091502 | snapshot for a 091502 smoke | withdrawn before running |
| v2_085952 | + gripper/crate clearance check, tumbler pick after the plate lift, faster plate lift | withdrawn before running (no caps) |
| v3 | + teleop speed/acceleration caps in the trajectory shaper, joint-space transfers | **cap_085952_v1 collection** (11/11) |
| v3b | + tub clearance for 091502 grasps; optional `plate_lean_off` for 085952 (off, same behaviour as v3). **091502 cups body-wrapped, does not follow the demos** | **cap_091502_v1 dev gate + collection** (10/10, 11/11) |
| v3c | portable paths (no hard-coded /home: recorder path found from `__file__`, shell scripts use `REPO`/`PY`) | path smoke on the workstation (1 env, 10 s, ran from /tmp) |
| v4 | arm scheduling only (see "v4" below); caps and gripper timing unchanged. **Parallel-arm, and 091502 cups body-wrapped: does not follow the demo pattern** | v4 GPU dev gate (5+5); **cap_085952_v2 + cap_091502_v2 collection** (used in the scene+real and scene+object+real fine-tunes, 2026-11-17) |
| v4b | not in the repo: rejected, information only (rim_pinch_twist compensation; see "v4 GPU dev gate") | 091502 dev gate only, kept in `.../scenario/cap_v4b_info_only/` |

## Data

| | Location | Content |
|---|---|---|
| 085952 dataset | `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap_085952_v1/` (moved from yamlab_assets on 2026-11-17; the old path is a symlink) | `place_the_mixed_dishes_into_the_plastic_bin/` (11 exported, real raw-demo layout), `raw/` (11 raw logs), `episodes.jsonl`, `cap_manifest.json` (first 10 marked, tags crate_width + rim_pinch_twist), `runs/` (runner artifacts and the expert phase logs `cap_debug/`) |
| 091502 dataset | `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap_091502_v1/` (moved; old path is a symlink) | same layout, 11 episodes |
| 085952 / 091502 v4 datasets | `.../scenario/cap_085952_v2/`, `.../scenario/cap_091502_v2/` | same layout, 11 episodes each (CaP v4 @ 8a048f3, first 10 marked). **Parallel-arm, does not follow the demo pattern** (`TASK_STRUCTURE_NOTE.json` in each folder); used in the scene+real and scene+object+real fine-tunes (2026-11-17) |
| dev runs | `.../cap_085952_v1/_dev/`, `.../cap_091502_v1/_dev/`, `.../cap_*_v2/_dev/`, `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap/dev/` | **deleted 2026-11-17** (user order: delete smoke/probe/dev folders after the test; `policy_improve/CLEANUP_20261117.md`). The dev-gate numbers in this README remain the record |

### Task structure: real demos vs v3 vs v4

The proxy below counts the fraction of episode time in which both gripper commands are closed (< 0.5; 1 = open), i.e.
both arms holding something. It does not identify the object, so in the demos a two-arm closure can also be a
handover, one shared object or a partly pressed trigger. Real demos: 90 episodes of `1013_delivery_variable_dish`.

| | both closed, p50 (p90) of episode time | longest both-closed stretch, p50 | episodes with > 1 s both closed |
|---|---|---|---|
| real demos | 0.061 (0.206) | 1.5 s | 55/90 |
| 085952 v3 (`cap_085952_v1`) | 0.088 (0.099) | 2.8 s | 11/11 |
| 085952 v4 (`cap_085952_v2`) | 0.050 (0.089) | 1.1 s | 8/11 |
| 091502 v3 (`cap_091502_v1`) | 0.371 (0.385) | 18.6 s | 11/11 |
| 091502 v4 (`cap_091502_v2`) | 0.139 (0.160) | 4.8 s | 11/11 |

Both versions assign each arm its own objects. v4 overlaps the arms' motions (both arms moving 0.52-0.53 of the time,
against 0.25-0.30 in v3). v3 overlaps the holds: an arm keeps its object while it waits for the other arm, so on
091502 both grippers are closed for 37 % of the episode. Neither is "one arm at a time".
| scene sets | `/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/scenes/cap_t1_{085952,091502}_v1/` | t1 train seeds 102000-039 / 105000-039 (dev gate used the first 10; collection used 102010-020 / 105010-020) |

## v4: arm scheduling (lead-approved scope; caps and gripper timing unchanged)

> **Superseded by the one-arm rule (top of this file).** v4 schedules both arms on different objects in parallel to
> raise "both arms moving %". That statistic measures motion overlap, not task structure. Don't reuse this scheduling.

Only the scheduling changes. The same per-joint caps apply at every tick (each motion retimed so that **every**
commanded tick is ≤ 0.85× the teleop p95 speed and acceleration, exact check). Gripper close is still 1.0 s and open
0.9 s. There is no action noise.

- **Blended motions.** `plan_path` / `path_move` turn an approach (start → via → pre-grasp → final descent) into one
  min-jerk motion with no stops, lightly smoothed and retimed exactly under the caps. 085952's plate tip-up and lift
  to carry height are blended the same way.
- **Tub/crate zone mutex**, held only from the carry over the bin to the retreat.
  - An arm waits *before* picking while the other arm holds an object that is not yet in the zone.
  - When both arms hold objects, the first to grasp goes first.
  - Approaches are slowed (not paused) to arrive just in time, using the other arm's published zone ETA (exact
    durations from the retimed plans).
- **Shorter stationary phases.**
  - The close starts 0.2-0.3 s before the final descent ends.
  - The arm leaves half-way through the 0.9 s open.
  - Settle and hold ticks are cut to 1-3.
  - The arm that finishes first parks slowly, timed to the other arm's ETA.
- **Cheaper motions.**
  - Carries and places choose, among all feasible wrist orientations, the one with the shortest capped move time.
    This includes letting the wrist turn with joint 1.
  - Grasps choose the cheapest feasible approach chain.
  - Lowering into the bin is a joint-space move when the rigidly carried object stays clear of the walls; this is
    checked with `rigid_path_slack` against the bin's walls and rim.
  - Carries lift first only if the predicted object path would cut a wall.
- **Speed jitter** (±20 %) now slows only free-space moves, never moves while holding an object.
- **091502 order.** The left arm takes the far orange cup first, then the bowl; the right arm takes the plate, then
  the green cup. Each arm's first tub visit therefore falls at a different time.
- **085952 order** is unchanged (plate first). The left times its tumbler pick to the right arm's carry start and
  waits outside the crate's +y end only if the right is still inside.

Mock (CPU, `mock_metrics.py`) calibration: on frozen v3b, the mock reproduces the GPU numbers. Both-arms-moving is
0.26 / 0.28 against sim 0.25 / 0.30. Hold p50 is 14.6 / 17.4 s against sim 13.4 / 17.7 s. Time-to-pass is 35 / 68 s
against sim 35 / 68 s.

| mock, 10 t1 variants | both-arms-moving p50 | hold p50 (p90) | time-to-pass median (max) | max cap ratio |
|---|---|---|---|---|
| 085952 v3b | 0.26 | 14.6 s (34.0) | 35.2 s (40.4) | 0.850 |
| 085952 v4 (frozen/v4) | 0.55 | 7.5 s (9.9) | 23.6 s (24.5) | 0.849 |
| 091502 v3b | 0.28 | 17.4 s (34.0) | 68.2 s (79.1) | 0.850 |
| 091502 v4 (frozen/v4) | 0.52 | 6.8 s (7.8) | 33.9 s (35.8) | 0.850 |
| teleop (real) | 0.74 | 3.8 s (7.7) | | |

The GPU dev gate below is 5 rollouts per scene. Collection goes to `cap_085952_v2/` and `cap_091502_v2/`, and only
after `frozen/v4/` is committed.

The CPU dry run of all 40 t1 variants per scene (`mock_run.py`) finishes every object in every variant. On 091502 the
small-plate carry falls back to the dip-guarded transfer: the mock hangs the plate through the table, so the rigid
path check cannot clear. In sim the plate rests on the table instead.

### v4 GPU dev gate (sim, 5 rollouts per scene, t1 seeds 102021-025 / 105021-025; `cap_*_v2/_dev/runs/t1dev5_*`)

| | passes / export (v3.1) | both-arms-moving p50 (p10-p90) | hold p50 / p90 | time-to-pass median (max) | max cap ratio |
|---|---|---|---|---|---|
| 085952 v4 | 5/5, 5/5 | **0.528** (0.514-0.534) | **7.32 s** / 8.51 s | 20.7 s (23.5) | 0.849 |
| 091502 v4 | 5/5, 5/5 | **0.541** (0.494-0.573) | **8.03 s** / 9.10 s | 33.7 s (37.7) | 0.849 |
| 091502 v4b (**rejected**, information only) | 5/5, 5/5 | 0.579 (0.516-0.587) | 7.37 s / 8.06 s | 33.5 s (36.9) | 0.849 |
| v3 sim (collection) | 11/11, 11/11 | 0.25 / 0.30 | 13.4 / 17.7 s | 35.1 / 68.0 s | 0.85 |
| teleop (real) | | 0.74 | 3.8 / 7.7 s | | |

- 085952 v4 meets every criterion: both-arms-moving ≥ 0.50, hold p50 ≤ 8 s, 5/5 passes, export OK, every tick within
  the caps.
- 091502 v4 misses the hold bar by 0.03 s. Its rim-pinched plate and bowl swing in the pinch while carried (the open
  rim_pinch_twist defect), so the placement needed a 4-11 cm correction while lowering. The plate holds were
  8.5-10 s.
- **Manager's decision (2026-11-17): 091502 collects with v4.** The 8.03 s hold is accepted as a pass (down from
  17.7 s in v3, every other criterion met).
- **v4b is rejected: information only, never collected, now or later.** It aims rim-held objects as if they hang below
  the pinch, which compensates the defect in expert code; asset defects are fixed in the asset, never worked around in
  the policy. Its code, gate run and 5 gate episodes are kept outside the repo and outside `cap_091502_v2/`, in
  `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/cap_v4b_info_only/` (README and INFO_ONLY.txt
  there). There is no `frozen/v4b/` in the repo.
