# common/recorder: shared sim rollout recorder (owner pim-scenario; used by pim-object)

Records Isaac rollouts on the **current baseline instrument** and writes them in the **real raw-demo layout**
(`/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin/`,
cluster copy `/nfs_data/david_chen/1013_delivery_variable_dish`), plus a raw per-tick log that keeps
everything needed to re-export.

| File | Role |
|---|---|
| `record_runner.py` | Isaac engine. A verbatim copy of the baseline's probe runner `runner_snapshot_run_probe.py` (sha256 `62a722a3…88c0c`, from `eval/20261116/jam_matched_10k_27eps_5trials/`) with the recorder added on top. All changes are marked `RECORDER`; physics, reset, cameras, `apply()` clamp, verifier cadence and stop rules are unchanged. It refuses to run unless `PROBE_SUBSTEPS=2 PROBE_LOG=light PROBE_ROBOT_USD=…collision_v2.usd`. |
| `record_drive.py` | Driver. Takes a scene set and plans batches like `eval_matched.py` (by object count, ≤ `--max-envs`). Runs `record_runner.py` per batch with the baseline env and CLI flags, then exports the kept episodes. |
| `raw_writer.py` | Per-tick buffers, plus one ffmpeg process per env × camera fed by its own thread (bounded queue). Writes raw episodes atomically and appends to `episodes.jsonl`. No Isaac imports. |
| `export_raw_to_yam.py` | Raw episode → real raw-demo episode, with a validator. Edit `real_arrays()` / `real_metadata()` to change the format. |
| `expert_api.py`, `test_expert.py` | In-process expert (code-as-policy) interface and a trivial expert: hold the pose, toggle the grippers. |
| `check_format_gate.py` | The lead's format gate (CPU): export → 30c9b45 converter → pi05 training dataloader → field-by-field and action-vs-state-lag comparison with real demos. |
| `smoke_gpu.sh` | GPU smokes: format gate, expert, overhead pair. Isaac-only; uses the shared 8121 server. |
| `bin_guard.py`, `test_bin_guard.py` | First-frame black-bin guard: a thin runner wrapper around the shared detector `../bin_colour_check.py`, and its CPU test. See the guard section below. |

## Run a recorded RS batch (VLA; the shared 10k server must be up on ws://127.0.0.1:8121; never start your own)

```bash
cd /home/david_chen/yamlab
src/mvp_dish/policy_improve/common/gpu_gate.sh 10 pim-<session>-rs -- \
  ~/miniforge3/envs/yam_lab/bin/python src/mvp_dish/policy_improve/common/recorder/record_drive.py \
    --record-dir /nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/<method>/<dataset_vN> \
    --scenes-dir <scene set dir with index.json> [--episodes <scene ids>] --repeats 10 --max-envs 15 \
    --port 8121 --write all --run-name <name>
```
- Time limits default to `eval_matched` (45 s per object for 1-object scenes, 30 s per object otherwise). Override with `--time-limit-per-object S` or `--seconds S` (fixed).
- `--write success` writes only verifier passes. The `episodes.jsonl` line is written either way, for yield.
- Expert (CaP): `--policy py:<module.path|/abs/file.py>:<Class> --expert-args '<json>'`. No server is needed. `--source` defaults to CaP.
- `--no-record` reproduces the base runner, composite `video.mp4` included (used for overhead measurements).
- `--no-export` skips the per-batch export. Run it later with `export_raw_to_yam.py --record-dir <dir>`.

## Output layout (`--record-dir D`)

```
D/raw/episode_<uuid7>/                 raw log, every written episode (kept or not)
    sim_state.npz                      per-tick arrays (keys + meaning in raw_metadata.json sim.sim_state_doc)
    {top,left,right}_camera-images-rgb.mp4   640x480 H.264 Constrained Baseline, no B-frames, yuv420p, 30/1, T frames
    raw_metadata.json                  {id, task_name, env_loop_frequency, num_frames, duration, start_time_unix, sim{...}}
D/episodes.jsonl                       one line per rollout: episode, written, kept, frames, source, scene_set, scene_id,
                                       base_scene, seed, tier, repeat, verifier_status, finish_reason, elapsed_s,
                                       time_to_pass_s, batch_dir, env_index, policy, raw_dir
D/place_the_mixed_dishes_into_the_plastic_bin/episode_<uuid7>/   real raw-demo layout, kept episodes only
D/export_log.jsonl                     export results incl. validator rejections
D/runs/<run-name>/                     plan.json, camera_config.json, initial_joints.json, <batch>_scenes.json,
                                       <batch>.log, <batch>/episode_NN/{asset.json,result.json,evidence.json,
                                       probe_contacts.npz,first_*.png,...}, <batch>/summary_result.json (timings)
```
- **One driver per record dir at a time.** `episodes.jsonl` is appended without locking.
- On dgx02, use one record dir per GPU.

### Exported episode (= real raw demo)

| File | Content |
|---|---|
| `{left,right}-joint_pos.npy` | (T,6) float64: measured joint1–6 (the policy state) |
| `{left,right}-gripper_pos.npy` | (T,1) float64: `clip(q[left_finger] / -0.0475, 0, 1)`, measured, 1 = open (the runner's formula) |
| `action-{left,right}-pos.npy` | (T,7) float64: the **raw policy command** of tick t, before the ±0.08 rad clamp (VLA: `chunk[:, t % 50]`; CaP: the expert's per-tick target). That is 6 joints, then the commanded gripper `clip(cmd, 0, 1)`. Same frame as the state, no shift. This is the manager's binding decision of 2026-11-16. The applied (clamped) target stays in `sim_state.npz` only. |
| `timestamp.npy` | (T,) float64: absolute unix seconds, episode start + t/30 |
| `{top,left,right}_camera-images-rgb.mp4` | copied from raw; frame t = the policy's view at tick t |
| `metadata.json` | the real keys (`id, operator_id, task_name, duration, env_loop_frequency, station_metadata, camera_info, attributes`), plus a `sim` block |

The `sim` block holds:
- `source` (RS/CaP), `scene_set`, `scene_id`, `base_scene`, `seed`, `tier`, `repeat`, `real_episode_id`;
- `verifier_status` and the full `verifier` verdict (per-object checks), `kept`, `finish_reason`, `elapsed_s`, `time_limit_s`, `time_to_pass_s`;
- `policy`: VLA checkpoint/config/server metadata, or the expert class, file and sha256;
- `code`: yamlab HEAD, branch, dirty flag, `git diff HEAD` sha256, untracked count, runner/base sha256, sha256 of each imported verifier/reset/run_openpi_sim file;
- `probe_env`, `physics`, `batch`, `scene` (the full scene dict incl. the bin `opening`), `camera_config`, `initial_joints`, `export` (format version);
- `render_check`: the first-frame black-bin guard verdict (see the guard section);
- `raw_episode`.

`station_metadata` / `camera_info` come from the jam camera config (`eval_matched.camera_config()`).

### Validator (export; failures are logged and not exported)

- T is the same for every array and every video.
- First-frame gripper state ≥ 0.9 on both arms.
- Action gripper is in [0, 1].
- Gripper state ≤ 0.35 once the command has been < 0.3 for more than `--grip-lag-ticks` (default 10) ticks.
  - The literal lag-0 rule fails 178/180 real arm-episodes, because the fingers take frames to close. With 10 ticks, 7/180 fail.

## sim_state.npz (raw, per tick t; full doc in `raw_writer.SIM_STATE_DOC`)

- **Robot state:**
  - `state` (T,14): the exact policy proprio state;
  - `joint_pos`, `joint_vel` (T,2,J): both arms, all joints, fingers in metres;
  - `finger_pos_m` (T,2,2);
  - `link6_pose` (T,2,7).
- **Commands:**
  - `action_raw` (T,14): raw VLA chunk step or expert output;
  - `joint_target_applied` (T,2,6);
  - `gripper_cmd_raw_norm` (T,2), `gripper_cmd_raw_m` (T,2);
  - `gripper_cmd_applied_m` (T,2,2): after the ±5 mm/tick clamp;
  - `gripper_cmd_applied_norm` (T,2);
  - `action_applied` (T,14);
  - `target_applied_full` (T,2,J);
  - `clamped` (T,14): bool;
  - `inference`, `chunk_index`, `chunk_step`.
- **Objects and bin:**
  - `obj_pos`, `obj_quat`, `obj_lin_vel`, `obj_ang_vel` (T,K,·), env frame, with `obj_ids` and `obj_assets`;
  - `bin_pos`, `bin_quat`, `bin_yaw`, `bin_asset`: the bin is kinematic, so its pose is constant;
  - `env_origin`, `arm_base_pos`, `joint_names`.
- **Verdict:** `verifier_status` (T,): −1 not evaluated, 0 fail, 1 pass, 2 unknown, 3 error. It is evaluated every 3rd tick after physics.
- **Contacts:** finger/object contact logs at 30 Hz stay in the runner's `probe_contacts.npz` (`sim.batch.probe_contacts`).

## Expert API (`expert_api.py`)

`reset(scenes, info)` once. Then `act(tick, state (n,14), priv) -> (n,14)` every 30 Hz tick, for all n envs:
- the output is absolute joint targets plus a normalised gripper (1 = open);
- it goes through the same `apply()` clamp as the VLA;
- `priv` holds joint pos/vel, link_6 poses, per-env objects (pos/quat/vel), bins (pose + `opening`), the latest verdicts and the running mask.

See the module docstring.

## Measured overhead / gate results (2026-11-17, workstation 5090, shared 8121 server, concurrent pim jobs)

Data in `/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/scenario/recorder_smoke_v1/`; logs in
`/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/scenario/recorder_smoke_v1/`.

| Run | Envs × limit | Result | Loop wall/tick | Recording cost (capture + finalize) |
|---|---|---|---|---|
| `gate_vla` (VLA) | 2 × 15 s | 2/2 pass (~8 s), exported 2 | 0.46 s | 7.3 ms/tick + 0.4 s; ≈ 1.6 % |
| `expert_test` (HoldToggleExpert) | 2 × 5 s | 150 frames each, correct toggles | 0.29 s | 5.2 ms/tick + 0.4 s; ≈ 2 % |
| `overhead_record` (VLA) | 4 × 20 s | 4/4 pass, exported 4 | 0.50 s | 9.3 ms/tick + 0.7 s = 2.97 s of 130 s; 0.10 s per env-sim-s |
| `overhead_base` (`--no-record`, the base runner) | same 4 scenes | 4/4 pass | 0.27 s | n/a (composite review video costs 2.8 s) |

- **The record/base A/B wall difference (4.21 vs 2.15 s wall per env-sim-s) is GPU and server contention, not recording.** In the recorded run:
  - the sim render steps took 84 s, against 56 s in the base run;
  - the policy round trip took 15.9 s, against 1.5 s; the shared server was serving another client.

  Both are outside the recorder's timers.
- **Recording-attributable cost is about 2–4 % at 2–4 envs.** It grows with the env count: about 2–3 ms per env per tick, mostly the GPU→CPU image copy. Expect roughly 60–90 ms per tick at 30 envs, against a 0.4–0.6 s base tick (estimate). `summary_result.json` reports `timings_s.record_capture_s` and `throughput` for every batch.
- **Raw episode size:** about 2.1 MB per 8 s (3 cameras, about 0.27 MB per sim-second).
- **Recorded frames:** frame 0 equals the runner's `first_*.png` policy observation within compression error (mean 1.15/255).
- **Format gate (`check_format_gate.py`): OVERALL PASS.**
  - Files, shapes, dtypes and video properties are identical to the real demos.
  - Gripper state at t = 0 (L/R): 0.997/0.988.
  - 10-tick closing check: 0/4 sim arm-episodes fail, against 7/180 real.
  - The converter's `info.json` features and parquet columns are identical to `lerobot_place_dishes_90`.
  - The pi05 dataloader produces a batch of actions (4,50,32).
- **Lag (reported, not gated):** mean |action[t] − state[t+k]|.
  - Real (90 demos): joints best at k = +5 (0.0225 rad), k = 0 gives 0.039; gripper best at k = +3 (0.027).
  - Sim (raw command): best at k = +1 (0.0015 rad), k = 0 gives 0.006; gripper 0.013.
  - The sim robot tracks the VLA command within a tick; the real follower lags the leader by about 5 ticks.
- **Converter traps:**
  - `convert_yam_data.py` auto-selects `h264_nvenc`, which fails without a visible GPU, so the gate forces `libx264`.
  - It ends with a bare `exit()`.
  - In `~/openpi/.venv` on this workstation, torchcodec ops fail on real LeRobot videos too, so the loader check uses pyav.

## Known deviations from the real demos

- **Timestamps** are exactly 1/30 s apart. The real recordings are wall clock, median dt ≈ 0.0336 s, with jitter. The converter ignores them and uses frame_index/30.
- **Video**: 30/1 fps. The older real episodes say 29.73 nominal (174782/5879), the newer ones 30/1. Encoded with x264 veryfast crf 18, Constrained Baseline like the real files, so the bitrate differs.
- **Values** are float32 sim values stored as float64.
- **Metadata**: same top-level keys plus `sim`.
  - `camera_info` holds sim pinhole intrinsics (jam K, f = 381) with zero distortion and model "none".
  - `device_id` is "sim", `operator_id` is "sim-RS"/"sim-CaP", and `attributes` are "sim" strings.
  - `station_metadata.extrinsics.top_camera` is the jam calibration, not the 1013 desk station.
- **Action semantics**: the action is the raw policy command, before the runner's clamp. The real action is the leader-arm command, which leads the follower by about 5 ticks (best lag +5, 0.023 rad over 12 demos). The sim lag is reported by `check_format_gate.py`, not gated. The gripper action is the commanded value, like the real leader gripper.
- **Folder names** are `episode_<uuid7>`, as in the real 1013 recordings. The alphanist schema's `.npy.mp4` suffix is not used, and the converter accepts both.

## Gripper validator rule (v2, 2026-11-17, manager's decision; owner pim-scenario)
The closing check is a format and semantic sanity check, not a grasp-quality filter.
- **Allowance:** the gripper state may stay > 0.35 for up to `GRIP_ALLOW_TICKS` = **74** ticks after the command drops below 0.3. That is the real-demo maximum closing delay (`grip_delay_stats.py`).
  - Over 1,539 real closing runs: p99.5 = 8 ticks, max = 74.
  - Per arm-episode max: p99.5 = 64; the tail is several episodes (37, 45, 63, 74), not a single outlier.
  - Delays above 10 ticks are logged as **warnings** in `export_log.jsonl` (6/90 real episodes would warn), not rejected.
- **Hard checks:** first gripper state ≥ 0.9; action gripper in [0, 1].
  - **Direction:** on a real open↔closed command transition (from ≥ 0.7 to < 0.3, or the reverse, held ≥ 10 ticks, starting from a state with room to move), the state must move ≥ 0.05 in the same direction within 74 ticks.
- **Results:** the 90 real demos give 0 failures (the old 10-tick rule failed 7/180 arm-episodes). The 15 recorded 083755 VLA episodes give 0 failures (the old rule rejected 1).
- **Re-export after a rule change:** run `export_raw_to_yam.py --record-dir <dir>` again. Kept episodes not yet exported, including those rejected earlier, are re-validated.

## Gripper validator v3 (2026-11-17, manager's decision; supersedes the v2 absolute-level check)
- **No absolute "held" level.** Sim fingers resting on a rim sit at ~0.24.
- **Hard checks:** open ≥ 0.9 at t = 0; command in [0, 1]; direction on genuine open↔closed command transitions (`grip_direction_errors`).
  - A close must drop the state ≥ 0.10 within 74 ticks; real minimum 0.14 (p1 0.25, n 177).
  - A reopen must raise it ≥ 0.30; real minimum 0.34 (n 180).
  - Real demos: 0/90 fail.
- **Fidelity tag (not a rejection):** `sim_hold_wider_than_real` when an arm's median settled holding state (command < 0.3 for > 10 ticks) exceeds the real p99, 0.173. Real per arm-episode median: p50 0.076, max 0.328. Written to `metadata.json` `sim.fidelity_tags` and `sim.gripper_hold_median`.

## Gripper validator v3.1 (2026-11-17)
- **Direction check reference changed.** A close is measured from the gripper's open level before the 0.3 crossing: the max state over a 2 s (60-tick) lookback, which must exceed 0.8. It no longer uses the state at the crossing.
- **Why:** on a gradual close onto a wide object, the fingers stop on it (state ~0.78) before the command reaches 0.3 or even 0.7. That made CaP 091502 cup-body grasps false negatives.
- **Opening** is symmetric: the min state over the lookback, which must be < 0.5.
- Thresholds unchanged: fall ≥ 0.10, rise ≥ 0.30.
- **Results:** real 0/90 fail; CaP 085952 0/11; CaP 091502 dev 0/5. One VLA 085155 rollout (seed 101002) stays rejected: the state moved 0.002 in 74 ticks after a full close command.

## First-frame black-bin guard (2026-11-17)
- **Failure:** the SAM 3D bins' `UsdPrimvarReader` for displayColor has no fallback. When the primvar bind fails at Isaac start-up, every bin in that process renders solid black on every camera, from frame 0 to the end. It went unnoticed in rs_vla_v1 (22 episodes) and objrs_v1 (11).
- **Detector:** `src/mvp_dish/policy_improve/common/bin_colour_check.py`. It is pim-object's, installed verbatim, and the only implementation; `bin_guard.py` only wraps it.
  - It projects the bin's inner floor into the top camera.
  - **black** = floor dark (max RGB < 45) > 0.5 and bin-coloured < 0.1.
  - **warn** = not black and bin-coloured < 0.5, or "bin floor not in view", or the detector could not run.
- **Runner:** `record_runner.py --bin-guard abort|warn|off` (default `abort`).
  - It checks every env's tick-0 top frame (calibrated RGB, `bgr=False`) right after settling.
  - That is before the review videos, the `BatchRecorder` (`raw/` staging dirs, `episodes.jsonl`), the policy connection and `--save-first-frames`.
  - **Any black env with `abort`:** one `BIN_GUARD BLACK` line per bad env plus a summary line, then `<output-dir>/bin_guard_abort.json` (verdicts, time, host/pid/argv) and **exit code 75**. No episode is written anywhere.
  - **`warn` verdicts never abort.** They are logged and recorded.
- **v2 (2026-11-17): a flat bin aborts like a black one.** With the v2 bins' fallback colour, a bind failure renders a flat, untextured bin instead of a black one (cap_085952_v5 collect_v5a/obj2-3_b1). Any detector warn with the floor in view (coloured < 0.5) is now verdict `flat`: it exits 75 in mode `abort`, is listed in `flat_envs` / `abort_envs`, and logs `BIN_GUARD FLAT`. Floor not in view and detector errors still only warn.
- **Metadata:** every recorded episode gets `sim.render_check = {"bin_guard": {detector, detector_sha256, guard, frame: 0, camera: "top", mode, checked, verdict, black, warn, dark, coloured, n_px, poly}}`. Export copies it into `metadata.json`.
- **Driver:** on exit 75, `record_drive.py` moves the batch dir and its log to `runs/<run>/superseded_black_bins/<batch>_<unix time>/` and prints `GUARD` and `RETRY`.
  - It reruns the batch up to `--bin-guard-retries` times (default 1); after that it prints `FAIL`, as for any failed batch.
  - `--bin-guard` is forwarded to the runner. Skip/resume is unchanged.
- **Callers other than `record_drive.py`**, such as the `--no-record` eval scripts, now see exit 75 on a black process. Pass `--bin-guard warn` or `off` to get the old behaviour.
- **Test (CPU):** `~/miniforge3/envs/yam_lab/bin/python test_bin_guard.py`.
  - Detector verdicts on known black and normal exported episodes of both bin types, cross-checked against the runner's lossless `first_top_camera.png`.
  - The abort/pass decision and `render_check`.
  - The driver retry loop with a fake runner.
  - `render_check` through `raw_metadata.json` and export.

## Path hygiene and git provenance (2026-11-17, lead's request)
- **Paths:** everything the recorder writes goes through `paths.sanitize()`: raw_metadata.json, episodes.jsonl, metadata.json, export_log.jsonl, and the runner's result/summary/asset JSONs.
  - Any string under a yamlab checkout root (this one, `/home/david_chen/yamlab`, `/data/david_chen/yamlab*`) becomes repo-relative (`src/mvp_dish/...`), including inside `py:<file>:<Class>` expert specs.
  - NFS paths stay absolute.
  - The engine and driver find the checkout from their own location (`Path(__file__).resolve().parents[5]`), so they run from any checkout, e.g. dgx02's `/data/david_chen/yamlab`.
- **Provenance:** `sim.code.git_commit` and `sim.code.git_dirty` are taken at record time.
- **Backfill** of earlier data: `scenario/backfill_home_paths.py`.
  - It adds `sim.code.git_commit_backfilled = "2a967e8"` and `sim.code.pre_validator_v3_1`.
  - Backups are in `yamlab_output/mvp_dish/policy_improve/backfill_home_paths_20261117/`.
