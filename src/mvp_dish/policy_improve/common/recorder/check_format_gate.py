"""Lead's format gate for recorder episodes (CPU only): sim episodes in the real raw-demo layout must convert with
the real converter, load with the pi05 training dataloader, and match a real demo.

    ~/openpi/.venv/bin/python check_format_gate.py --record-dir <recorder dir with >= 2 recorded episodes>
        [--real-episodes 12] [--lerobot-home <scratch>] [--report <json>]

Steps (re-execs itself with JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' HF_LEROBOT_HOME=<scratch> and the openpi
30c9b45 export on PYTHONPATH):
  1. export: raw episodes -> <record-dir>/format_gate_NOT_TRAINING/place_the_mixed_dishes_into_the_plastic_bin/
     (export_raw_to_yam.py --include-failed --keep-invalid, so a 2-episode smoke always has data; sim.kept and the
     validator result are recorded)
  2. convert: openpi 30c9b45 scripts/yam_data/convert_yam_data.py main() on those episodes into
     <lerobot-home>/local/recorder_gate (fps 30, 224 resize-with-pad, abs_joint); compare meta/info.json and the
     parquet columns with the real LeRobot set /nfs_us/david_chen/dataset/lerobot_place_dishes_90
  3. load: config pi05_yam_delivery_variable_dish_full with repo_id -> the local repo, norm stats from the 10k
     checkpoint assets (never recomputed); transformed samples + one batch from create_data_loader
  4. compare with real raw demos: (a) file set, shapes, dtypes, metadata keys, video codec/size/fps/frames = T;
     (b) gripper state at t = 0 >= 0.9; (b2) gripper closing check with a 10-tick allowance (state <= 0.35 once
     the command has been < 0.3 for > 10 ticks): sim arm-episode failure rate must be <= the real rate over all 90
     demos; (c) action-vs-state relation, REPORTED ONLY (manager): mean |action[t] - state[t+k]| by lag k for
     joints (rad, 12 joints) and grippers; action = the exported raw command; the applied (clamped) target is
     shown for information.
Gate passes on (manager, 2026-11-16): keys/shapes/dtypes, gripper ~1 at t=0, the 10-tick gripper check,
converter + dataloader OK; the lag is reported.
Prints every number; writes a JSON report; exit code 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = Path("/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/openpi_30c9b45")
CKPT = Path("/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000")
ASSET_ID = "Qianzhong-Chen/1013_delivery_variable_dish"
REAL_RAW = Path("/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin")
REAL_LEROBOT = Path("/nfs_us/david_chen/dataset/lerobot_place_dishes_90")
SCRATCH = Path("/tmp/claude-1014/-home-david-chen-yamlab/0438716a-be15-4724-9a4d-3d00d542ce15/scratchpad/"
               "recorder_lerobot")
REPO_ID = "local/recorder_gate"
LAGS = list(range(-2, 9))
CAMS = ("top_camera", "left_camera", "right_camera")


def reexec(lerobot_home: Path) -> None:
    want = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "HF_LEROBOT_HOME": str(lerobot_home),
            "PYTHONPATH": f"{EXP}/src:{EXP}/packages/openpi-client/src", "HF_HUB_OFFLINE": "1"}
    if all(os.environ.get(k) == v for k, v in want.items()):
        return
    os.execve(sys.executable, [sys.executable, *sys.argv], dict(os.environ, **want))


def episode_arrays(ep: Path) -> dict:
    return {f.stem: np.load(f) for f in sorted(ep.glob("*.npy"))}


def lag_errors(ep: Path) -> dict:
    a = episode_arrays(ep)
    state = {s: np.concatenate([a[f"{s}-joint_pos"], a[f"{s}-gripper_pos"]], 1) for s in ("left", "right")}
    act = {s: a[f"action-{s}-pos"] for s in ("left", "right")}
    T = len(a["timestamp"])
    out = {}
    for k in LAGS:
        lo, hi = max(0, -k), min(T, T - k)
        if hi - lo < 10:
            continue
        j = np.mean([np.abs(act[s][lo:hi, :6] - state[s][lo + k:hi + k, :6]).mean() for s in act])
        g = np.mean([np.abs(act[s][lo:hi, 6] - state[s][lo + k:hi + k, 6]).mean() for s in act])
        out[k] = (float(j), float(g))
    return out


def video_info(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_read_packets,has_b_frames",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"][0]


def describe(ep: Path) -> dict:
    a = episode_arrays(ep)
    meta = json.loads((ep / "metadata.json").read_text())
    return {"files": sorted(p.name for p in ep.iterdir()),
            "arrays": {k: {"shape_wo_T": list(v.shape[1:]), "dtype": str(v.dtype), "T": len(v)} for k, v in a.items()},
            "metadata_keys": sorted(meta), "task_name": meta.get("task_name"),
            "env_loop_frequency": meta.get("env_loop_frequency"),
            "videos": {c: video_info(ep / f"{c}-images-rgb.mp4") for c in CAMS},
            "grip0": [float(a["left-gripper_pos"][0, 0]), float(a["right-gripper_pos"][0, 0])],
            "grip_range": [float(min(a["left-gripper_pos"].min(), a["right-gripper_pos"].min())),
                           float(max(a["left-gripper_pos"].max(), a["right-gripper_pos"].max()))],
            "action_grip_range": [float(min(a["action-left-pos"][:, 6].min(), a["action-right-pos"][:, 6].min())),
                                  float(max(a["action-left-pos"][:, 6].max(), a["action-right-pos"][:, 6].max()))],
            "timestamp": {"first": float(a["timestamp"][0]), "median_dt": float(np.median(np.diff(a["timestamp"])))}}


def lag_table(eps: list[Path]) -> dict:
    per = [lag_errors(e) for e in eps]
    keys = sorted(set.intersection(*[set(p) for p in per]))
    return {k: (float(np.mean([p[k][0] for p in per])), float(np.mean([p[k][1] for p in per]))) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record-dir", type=Path, required=True)
    ap.add_argument("--real-episodes", type=int, default=12)
    ap.add_argument("--lerobot-home", type=Path, default=SCRATCH)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--skip-load", action="store_true")
    args = ap.parse_args()
    reexec(args.lerobot_home)
    checks: dict[str, bool] = {}
    report: dict = {"record_dir": str(args.record_dir)}

    # 1. export ------------------------------------------------------------------------------------------
    # a separate, clearly marked folder: it may hold verifier failures, so it is never training data
    out = args.record_dir / "format_gate_NOT_TRAINING" / "place_the_mixed_dishes_into_the_plastic_bin"
    r = subprocess.run([sys.executable, str(HERE / "export_raw_to_yam.py"), "--record-dir", str(args.record_dir),
                        "--include-failed", "--keep-invalid", "--out", str(out)], capture_output=True, text=True)
    print("[export]", r.stdout.strip(), r.stderr.strip()[-500:])
    sim_eps = sorted(p for p in out.glob("episode_*") if p.is_dir())
    checks["export_has_2_episodes"] = len(sim_eps) >= 2
    if not sim_eps:
        sys.exit("no exported episodes")
    real_eps = sorted(p for p in REAL_RAW.glob("episode_*") if p.is_dir())
    pick = [real_eps[int(i)] for i in np.linspace(0, len(real_eps) - 1, args.real_episodes)]

    # 4a/b. layout, shapes, dtypes, videos, gripper at t=0 -------------------------------------------------
    real_d = describe(pick[0])
    sim_d = [describe(e) for e in sim_eps]
    report["real_example"] = {"episode": pick[0].name, **real_d}
    report["sim"] = {e.name: d for e, d in zip(sim_eps, sim_d)}
    print(f"\n[layout] real {pick[0].name}: files {real_d['files']}")
    for e, d in zip(sim_eps, sim_d):
        extra, missing = sorted(set(d["files"]) - set(real_d["files"])), sorted(set(real_d["files"]) - set(d["files"]))
        same_arrays = {k: v["shape_wo_T"] + [v["dtype"]] for k, v in d["arrays"].items()} == \
                      {k: v["shape_wo_T"] + [v["dtype"]] for k, v in real_d["arrays"].items()}
        T = {v["T"] for v in d["arrays"].values()}
        frames = {c: int(v["nb_read_packets"]) for c, v in d["videos"].items()}
        vid_ok = all((v["codec_name"], v["width"], v["height"], v["pix_fmt"]) == ("h264", 640, 480, "yuv420p")
                     for v in d["videos"].values()) and set(frames.values()) == T
        meta_keys_ok = set(real_d["metadata_keys"]) <= set(d["metadata_keys"])
        print(f"[layout] sim {e.name}: missing {missing} extra {extra}; arrays match real (shape w/o T, dtype): "
              f"{same_arrays}; T={T} frames={frames}; video {[(v['codec_name'], v['profile'], v['width'], v['height'], v['pix_fmt'], v['r_frame_rate']) for v in d['videos'].values()][0]}"
              f" (real {[(v['codec_name'], v['profile'], v['width'], v['height'], v['pix_fmt'], v['r_frame_rate']) for v in real_d['videos'].values()][0]}); "
              f"metadata keys superset of real: {meta_keys_ok} (extra {sorted(set(d['metadata_keys']) - set(real_d['metadata_keys']))}); "
              f"task '{d['task_name']}' fps {d['env_loop_frequency']}")
        print(f"[gripper] sim {e.name}: state t0 L/R {d['grip0']}, state range {d['grip_range']}, action grip range "
              f"{d['action_grip_range']}; timestamp first {d['timestamp']['first']:.2f} median dt "
              f"{d['timestamp']['median_dt']:.4f}")
        checks[f"{e.name}:files"] = not missing and not extra
        checks[f"{e.name}:arrays"] = same_arrays and len(T) == 1
        checks[f"{e.name}:videos"] = vid_ok
        checks[f"{e.name}:metadata"] = meta_keys_ok and d["task_name"] == real_d["task_name"] and \
            d["env_loop_frequency"] == 30.0
        checks[f"{e.name}:grip_t0"] = min(d["grip0"]) >= 0.9
    print(f"[gripper] real {pick[0].name}: state t0 {real_d['grip0']}, range {real_d['grip_range']}, action grip "
          f"range {real_d['action_grip_range']}, timestamp median dt {real_d['timestamp']['median_dt']:.4f}")

    # 4c. action vs state lag --------------------------------------------------------------------------------
    real_lag, sim_lag = lag_table(pick), lag_table(sim_eps)
    report["lag"] = {"real": real_lag, "sim": sim_lag, "real_episodes": [p.name for p in pick]}
    print(f"\n[lag] mean |action[t] - state[t+k]|, real = {len(pick)} demos, sim = {len(sim_eps)} episodes")
    print("   k   real joints(rad)  real grip   sim joints(rad)  sim grip")
    for k in LAGS:
        if k in real_lag and k in sim_lag:
            print(f"{k:4d}   {real_lag[k][0]:.4f}           {real_lag[k][1]:.4f}      {sim_lag[k][0]:.4f}           "
                  f"{sim_lag[k][1]:.4f}")
    # extra (not gated): the same table for the RAW policy target (VLA chunk) instead of the applied target
    raw_tables = []
    for e in sim_eps:
        rd = json.loads((e / "metadata.json").read_text()).get("sim", {}).get("raw_episode")
        if rd and (Path(rd) / "sim_state.npz").exists():
            with np.load(Path(rd) / "sim_state.npz") as z:
                st = z["state"].astype(np.float64)
                ap_ = z["joint_target_applied"].astype(np.float64)
                ar = np.concatenate([ap_[:, 0], z["gripper_cmd_raw_norm"][:, :1], ap_[:, 1],
                                     z["gripper_cmd_raw_norm"][:, 1:]], 1)
            T = len(st)
            tab = {}
            for k in LAGS:
                lo, hi = max(0, -k), min(T, T - k)
                if hi - lo >= 10:
                    jj = np.r_[0:6, 7:13]
                    tab[k] = (float(np.abs(ar[lo:hi, jj] - st[lo + k:hi + k, jj]).mean()),
                              float(np.abs(np.clip(ar[lo:hi, [6, 13]], 0, 1) - st[lo + k:hi + k, [6, 13]]).mean()))
            raw_tables.append(tab)
    if raw_tables:
        keys = sorted(set.intersection(*[set(t) for t in raw_tables]))
        raw_lag = {k: (float(np.mean([t[k][0] for t in raw_tables])), float(np.mean([t[k][1] for t in raw_tables])))
                   for k in keys}
        report["lag"]["sim_applied_target"] = raw_lag
        print("[lag] (info) sim APPLIED (clamped) target vs state: " + "  ".join(
            f"k={k}: {v[0]:.4f}/{v[1]:.4f}" for k, v in raw_lag.items()) +
            f"; best joint lag {min(raw_lag, key=lambda k: raw_lag[k][0])}")
    rb = min(real_lag, key=lambda k: real_lag[k][0])
    sb = min(sim_lag, key=lambda k: sim_lag[k][0])
    ratio = sim_lag[rb][0] / real_lag[rb][0]
    print(f"[lag] best joint lag: real {rb} ({real_lag[rb][0]:.4f} rad), sim {sb} ({sim_lag[sb][0]:.4f} rad); "
          f"sim/real error at the real best lag {ratio:.2f}")
    report["lag"].update(real_best=rb, sim_best=sb, ratio_at_real_best=ratio)
    # reported only (manager's decision): no pass/fail on the lag

    # b2. gripper closing check, sim failure rate vs real (all real demos) -----------------------------------
    sys.path.insert(0, str(HERE))
    from export_raw_to_yam import validate as _validate

    def grip_fail_rate(eps):
        fails = total = 0
        for e in eps:
            a = episode_arrays(e)
            for side in ("left", "right"):
                one = {k: v for k, v in a.items() if k.startswith(side) or k.startswith(f"action-{side}")}
                other = "right" if side == "left" else "left"
                one.update({f"{other}-gripper_pos": np.ones((1, 1)), f"action-{other}-pos": np.ones((1, 7))})
                errs = [x for x in _validate(one, len(a["timestamp"]), {}, 10)
                        if x.startswith(f"{side} gripper state > 0.35")]
                fails += bool(errs)
                total += 1
        return fails, total

    rf, rt = grip_fail_rate(real_eps)
    sf, st_ = grip_fail_rate(sim_eps)
    print(f"[gripper] 10-tick closing check: sim {sf}/{st_} arm-episodes fail, real {rf}/{rt}")
    report["grip_closing"] = {"sim": [sf, st_], "real": [rf, rt]}
    checks["grip_closing_rate_le_real"] = sf / max(st_, 1) <= rf / max(rt, 1)

    # 2. convert ------------------------------------------------------------------------------------------
    sys.path.insert(0, str(EXP / "scripts/yam_data"))
    import convert_yam_data as cy  # noqa: E402  (needs HF_LEROBOT_HOME set before import)

    base = args.lerobot_home / REPO_ID
    shutil.rmtree(base, ignore_errors=True)
    # libx264 forced: auto-selection picks h264_nvenc, which fails without a visible GPU (the real set is libx264)
    cfg = cy.YAMSConfig(yam_data_path=[str(out)], repo_name=REPO_ID, max_workers=1, benchmark_encoders=False,
                        encoder_name="libx264", encoding_quality="fast",
                        push_to_hub=False, fps=30, resize_size=224, action_space="abs_joint")
    try:
        cy.main(cfg)
    except SystemExit:  # the converter ends with a bare exit() when use_hugging_face is False
        pass
    info = json.loads((base / "meta/info.json").read_text())
    real_info = json.loads((REAL_LEROBOT / "meta/info.json").read_text())

    def feats(i):
        return {k: (v["dtype"], v["shape"], v.get("names")) for k, v in i["features"].items()}

    same_feats = feats(info) == feats(real_info)
    print(f"\n[convert] {base}: episodes {info['total_episodes']} frames {info['total_frames']} fps {info['fps']} "
          f"codebase {info['codebase_version']} robot {info.get('robot_type')} (real {real_info.get('robot_type')}); "
          f"features identical to real: {same_feats}")
    if not same_feats:
        for k in sorted(set(feats(info)) | set(feats(real_info))):
            if feats(info).get(k) != feats(real_info).get(k):
                print(f"   feature {k}: sim {feats(info).get(k)} real {feats(real_info).get(k)}")
    import pandas as pd
    sim_pq = pd.read_parquet(sorted((base / "data").rglob("*.parquet"))[0])
    real_pq = pd.read_parquet(sorted((REAL_LEROBOT / "data").rglob("*.parquet"))[0])
    cols_ok = list(sim_pq.columns) == list(real_pq.columns) and all(
        type(sim_pq[c].iloc[0]).__name__ == type(real_pq[c].iloc[0]).__name__ and
        np.asarray(sim_pq[c].iloc[0]).shape == np.asarray(real_pq[c].iloc[0]).shape for c in real_pq.columns)
    tasks = (base / "meta/tasks.jsonl").read_text().strip()
    print(f"[convert] parquet columns {list(sim_pq.columns)} match real (names, cell type, cell shape): {cols_ok}; "
          f"tasks.jsonl {tasks}")
    for c in CAMS:
        v = video_info(sorted((base / "videos").rglob(f"{c}-images-rgb/*.mp4"))[0])
        print(f"[convert] {c}: {v['width']}x{v['height']} {v['codec_name']} {v['pix_fmt']} {v['r_frame_rate']} "
              f"frames {v['nb_read_packets']}")
    report["convert"] = {"repo": str(base), "info": info, "features_identical": same_feats,
                         "parquet_columns_match": cols_ok, "tasks": tasks}
    checks["convert_features"] = same_feats
    checks["convert_parquet"] = cols_ok
    checks["convert_task"] = '"task_index": 0' in tasks and "place the mixed dishes into the plastic bin" in tasks

    # 3. load with the training dataloader ------------------------------------------------------------------
    if not args.skip_load:
        import dataclasses

        import lerobot.common.datasets.lerobot_dataset as _lrd

        from openpi.training import config as _config
        from openpi.training import data_loader as _dl

        # torchcodec's ops do not load in this workstation venv (a REAL LeRobot video fails the same way), so the
        # check decodes with pyav; the data on disk is unchanged by this choice
        _lrd.get_safe_default_codec = lambda: "pyav"
        print("[load] video backend: pyav (torchcodec ops fail in ~/openpi/.venv on this workstation, real data too)")

        tc = _config.get_config("pi05_yam_delivery_variable_dish_full")
        data = dataclasses.replace(tc.data, repo_id=REPO_ID,
                                   assets=_config.AssetsConfig(assets_dir=str(CKPT / "assets"), asset_id=ASSET_ID))
        tc = dataclasses.replace(tc, data=data, batch_size=4, num_workers=0)
        dc = tc.data.create(tc.assets_dirs, tc.model)
        ds = _dl.create_torch_dataset(dc, tc.model.action_horizon, tc.model)
        raw0 = ds[0]
        print(f"\n[load] dataset len {len(ds)}; raw sample keys {sorted(raw0)}; state {tuple(raw0['state'].shape)} "
              f"actions {tuple(raw0['actions'].shape)} prompt '{raw0.get('prompt', raw0.get('task'))}' "
              f"top image {tuple(raw0['top_camera-images-rgb'].shape)}")
        tds = _dl.transform_dataset(ds, dc)
        s = tds[len(ds) // 2]
        print("[load] transformed sample: " + ", ".join(
            f"{k}: {tuple(np.asarray(v).shape)}" for k, v in sorted(s.items()) if not isinstance(v, dict)) +
            "; images " + ", ".join(f"{k}: {tuple(np.asarray(v).shape)}" for k, v in s.get("image", {}).items()))
        act = np.asarray(s["actions"])
        print(f"[load] normalised actions: min {act.min():.3f} max {act.max():.3f}; norm stats from "
              f"{CKPT / 'assets' / ASSET_ID}")
        loader = _dl.create_data_loader(tc, shuffle=True, num_batches=1, skip_norm_stats=False)
        obs, actions = next(iter(loader))
        print(f"[load] create_data_loader batch: state {obs.state.shape} actions {actions.shape} images "
              f"{ {k: v.shape for k, v in obs.images.items()} } tokens {getattr(obs, 'tokenized_prompt', None).shape}")
        report["load"] = {"len": len(ds), "batch_actions_shape": list(actions.shape)}
        checks["load"] = actions.shape[1:] == (tc.model.action_horizon, tc.model.action_dim)

    report["checks"] = checks
    print("\n[gate] " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in checks.items()))
    ok = all(checks.values())
    print("[gate] OVERALL", "PASS" if ok else "FAIL")
    if args.report:
        args.report.write_text(json.dumps(report, indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
