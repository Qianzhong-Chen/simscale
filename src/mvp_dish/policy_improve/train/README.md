# policy_improve/train: data, configs and launch tools for the pim fine-tunes (2026-11-17)

Run records are in `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/`: `PREP.md`, `runs/<id>/run.json` and `patches/`.

**Sim sets** are read with `--sim-root`:
- on us05: `/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve` (`scenario/…`, `object/…`);
- on dgx01: `/nfs_data/david_chen/policy_improve_20261117/sim_raw_s3` (flat `<set>/` layout).

**Built datasets:** `yamlab_output/mvp_dish/policy_improve/train/lerobot/pim_20261117/<id>/`, on S3 under `dataset/policy_improve_20261117/train/<id>/`, and on dgx01 at `/nfs_data/david_chen/policy_improve_20261117/lerobot/`.

## Data build (run on dgx01, CPU only)

| File | What it does |
|---|---|
| `build_all.sh` | One command: manifests → conversion → merge → verify → sim-vs-norm ranges → CPU dataloader check. |
| `make_manifests.py` | Seeded nested real ordering (seed 20261117) and per-run sim/real manifests. |
| `convert_sim.py` | Runs the openpi 30c9b45 `convert_yam_data.py` on the sim episodes, in incremental batches. |
| `merge_lerobot.py` | Real prefix + converted sim → one LeRobot v2.1 dataset, in the real training copy's schema. |
| `verify_dataset.py` | Real episodes byte-equal to the source, sim equal to raw, contiguous indices, 224² videos with frames = rows. |
| `sim_stats_vs_norm.py` | Sim state/action ranges against the 10k norm stats. |
| `dataloader_check.py` | One CPU batch through the exact openpi pipeline; asserts the 10k norm-stats sha. |

## openpi configs (no push)

| File | What it does |
|---|---|
| `patch_openpi_config.py` | Makes the dgx01 R0–R3 configs; equals `patches/pi05_pim_7c8d42b.patch`. |
| `patch_openpi_lambda.py` | Makes the `pi05_yam_dish_pim_l_*` configs (2k steps); equals `patches/pim_lambda_configs.patch`. |

## Launch and checkpoints

| File | What it does |
|---|---|
| `make_sky_task.py` | SkyPilot task YAML (Lambda, H100:N, autostop + down). |
| `launch_direct.sh` | `sky launch --retry-until-up` (noop), rsync the 10k params and dataset straight to the instance, verify, `sky exec` train. |
| `launch_dgx01_l.sh` | Same configs on dgx01 GPUs 0+6 (used once; that attempt was abandoned). |
| `presign_put.py` + `s3_put_upload.py` | Instance → S3 with per-object presigned PUT URLs; no credentials on the instance; stall abort and retry. |
| `push_ckpt_s3b.sh` | Upload, verify count and bytes, release, `sky down`. |
| `copy_s3_to_dgx01.sh` | S3 → dgx01 `/nfs_exp` (aws v2, no proxy), then verify. |
| `write_run_json_lambda.py` | Writes or updates `runs/<id>/run.json`. |

**Proxy rule** (user, 2026-11-17): never use `setproxy_1` on dgx01/dgx02; every transfer unsets the proxy variables.

## v2 retrain (dgx01, data on /nfs_exp/david_chen/policy_improve_20261117_v2/data, user OK)

| File | What it does |
|---|---|
| `spec_from_manifest.py` | Producer manifests (objrs_v2_train_manifest.json, F7 v3 variants) → explicit-episode spec. Absolute paths only; no globbing. |
| `make_manifests_v2.py` | Spec → per-run manifests (same seeded nested real prefixes); refuses superseded/quarantine paths. |
| `build_v2.sh <tag> <spec> <variant> "<runs>"` | Convert → merge → verify → ranges → CPU dataloader check, into `lerobot_v2/<variant>/`. |
| `launch_dgx01_v2.sh` | Idle GPUs only, ≥ 200 GB free on /nfs_exp, starts `stall_guard.sh`. |
| `stall_guard.sh` | After the first progress line, 10 min with no train-log output stops our process group only and writes `STALLED.txt`. |

## Obsolete, kept for the record (they exit at once)

| File | Why |
|---|---|
| `sync_sim.sh` | rsync over the slow relay; sim data now moves through S3. |
| `pull_ckpt.sh` | instance → us05 download runs under 1.7 MB/s. |
| `push_ckpt_s3.sh` | v1, superseded by `push_ckpt_s3b.sh`. |
| `launch_pim_run.sh` | dgx01 5k-step plan, never run. |
| `write_run_json.py` | dgx01 v1, superseded by `write_run_json_lambda.py`. |
