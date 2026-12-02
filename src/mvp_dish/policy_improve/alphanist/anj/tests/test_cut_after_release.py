"""cut_after_release: the cut rule on synthetic gripper traces, and a full cut of a synthetic exported episode
(arrays sliced, videos re-encoded to the new frame count, validator v3.1 re-run, metadata updated)."""
import json
import shutil
import subprocess

import numpy as np
import pytest


def trace(T, close_at, open_at, *, rise=0.08, reclose=None, arm="right"):
    """Arrays of an exported episode: one arm closes at close_at, reopens at open_at (state follows with a ramp)."""
    cmd = np.ones(T)
    cmd[close_at:open_at] = 0.0
    if reclose is not None:
        cmd[reclose:] = 0.0
    state = np.ones(T)
    for t in range(1, T):
        state[t] = np.clip(state[t - 1] + (rise if cmd[t] > 0.5 else -0.2), 0.08, 1.0)
    out = {"timestamp": np.arange(T) / 30.0}
    for side in ("left", "right"):
        active = side == arm
        out[f"{side}-joint_pos"] = np.zeros((T, 6))
        out[f"{side}-gripper_pos"] = (state if active else np.ones(T))[:, None].copy()
        out[f"action-{side}-pos"] = np.concatenate([np.zeros((T, 6)), (cmd if active else np.ones(T))[:, None]], 1)
    return out


def test_cut_point_release_then_open_capped_and_reclose():
    from anj.cut_after_release import cut_point
    a = trace(200, 40, 120)  # state rises 0.08 per frame from 0.08: >= 0.9 after 11 frames
    c = cut_point(a)
    assert c["active_arm"] == "right" and c["r"] == 120
    assert a["right-gripper_pos"][c["end"], 0] >= 0.9 and a["right-gripper_pos"][c["end"] - 1, 0] < 0.9
    assert c["K"] == c["end"] - 120 <= 15 and c["base_reached_open"] and c["end"] == c["base_end"]
    slow = cut_point(trace(200, 40, 120, rise=0.02))  # never reaches 0.9 within 15 frames -> capped
    assert slow["end"] == 135 and not slow["base_reached_open"]
    short = cut_point(trace(126, 40, 120, rise=0.02))  # episode ends before the cap
    assert short["end"] == 125
    left = cut_point(trace(200, 30, 60, arm="left"))
    assert left["active_arm"] == "left" and left["r"] == 60
    with pytest.raises(ValueError):
        cut_point(trace(100, 40, 100))  # still closed at the last frame: no release


def test_cut_episode_end_to_end(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")
    from anj.cut_after_release import cut_episode
    from raw_writer import CAMERAS, ENCODER_ARGS, VIDEO_NAME, video_packets
    T = 90
    src = tmp_path / "src" / "episode_test"
    src.mkdir(parents=True)
    a = trace(T, 20, 60)
    for k, v in a.items():
        np.save(src / f"{k}.npy", v)
    for cam in CAMERAS:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=640x480:rate=30",
                        "-frames:v", str(T), *ENCODER_ARGS, str(src / VIDEO_NAME.format(camera=cam))], check=True)
    meta = {"id": "episode_test", "duration": T / 30, "env_loop_frequency": 30.0,
            "sim": {"verifier_status": "pass", "videos": {}}}
    (src / "metadata.json").write_text(json.dumps(meta))
    out = tmp_path / "out"
    out.mkdir()
    row = cut_episode(src, out, inside_check=False)
    dest = out / "episode_test"
    n = row["end"] + 1
    assert row["r"] == 60 and n < T
    for f in dest.glob("*.npy"):
        assert len(np.load(f)) == n
    for cam in CAMERAS:
        v = video_packets(dest / VIDEO_NAME.format(camera=cam))
        assert int(v["nb_read_packets"]) == n and (v["codec_name"], v["pix_fmt"], v["r_frame_rate"]) == \
            ("h264", "yuv420p", "30/1") and v["profile"] == "Constrained Baseline"
    m = json.loads((dest / "metadata.json").read_text())
    assert m["duration"] == pytest.approx(n / 30) and m["sim"]["num_frames"] == n
    assert m["sim"]["cut_after_release"]["original_frames"] == T and m["sim"]["cut_after_release"]["validator_errors"] == []
    bad = tmp_path / "src2" / "episode_fail"
    shutil.copytree(src, bad)
    meta["sim"]["verifier_status"] = "fail"
    (bad / "metadata.json").write_text(json.dumps(meta))
    from anj.cut_after_release import Drop
    with pytest.raises(Drop):
        cut_episode(bad, out, inside_check=False)


def test_end_offset_moves_the_end_and_is_recorded():
    from anj.cut_after_release import cut_point, rule_text
    a = trace(200, 40, 120)
    base = cut_point(a)
    c = cut_point(a, -9)
    assert c["end"] == base["end"] - 9 and c["base_end"] == base["end"] and c["end_offset"] == -9
    assert c["frames_before_release"] == 120 - c["end"]
    assert c["gripper_cmd_at_end"] == a["action-right-pos"][c["end"], 6]
    assert "end = base end -9 frames (-0.30 s)" in rule_text(-9, True) and "inside the bin" in rule_text(-9, True)
    with pytest.raises(ValueError):
        cut_point(trace(30, 2, 5), -40)  # before the first frame


def test_inside_check_uses_the_runner_containment_rule(tmp_path):
    from conftest import AN_J, need
    from anj.cut_after_release import containment_settings, inside_at
    scene_dir = need(AN_J.parents[2] / "us_mix_dish_real/reset_scenes_sam3d_bins")
    scene = json.loads((scene_dir / "083126_773_c17f0a12.json").read_text())  # navy_plate, gray bin
    b = scene["bin"]
    floor = b["position_m"][2] + b["opening"]["floor_z_m"]
    lo = scene["objects"][0]["local_bounds_m"][0][2]
    inside_pos = np.array([[[b["position_m"][0], b["position_m"][1], floor - lo + 0.002]]])
    table_pos = np.array([scene["objects"][0]["position_m"]])[None]
    quat = np.array([[[1.0, 0, 0, 0]]])
    settings = containment_settings()
    assert settings["penetration_tolerance_m"] > 0
    ok = inside_at(scene, {"obj_pos": inside_pos, "obj_quat": quat}, 0, settings)
    assert ok["pass"] and ok["objects"][0]["status"] == "pass"
    out = inside_at(scene, {"obj_pos": table_pos, "obj_quat": quat}, 0, settings)
    assert not out["pass"]


def test_cut_episode_keeps_only_dishes_inside_at_the_cut_frame(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")
    from conftest import AN_J, need
    from anj.cut_after_release import cut_many
    from raw_writer import CAMERAS, ENCODER_ARGS, VIDEO_NAME
    scene = json.loads((need(AN_J.parents[2] / "us_mix_dish_real/reset_scenes_sam3d_bins") /
                        "083126_773_c17f0a12.json").read_text())
    b = scene["bin"]
    floor = b["position_m"][2] + b["opening"]["floor_z_m"]
    lo = scene["objects"][0]["local_bounds_m"][0][2]
    T = 90
    a = trace(T, 20, 60)  # release r = 60
    src = tmp_path / "src"
    for name, z_cut in (("episode_in", floor - lo + 0.002), ("episode_above", b["position_m"][2] + 0.25)):
        ep, raw = src / name, tmp_path / "raw" / name
        ep.mkdir(parents=True)
        raw.mkdir(parents=True)
        for k, v in a.items():
            np.save(ep / f"{k}.npy", v)
        for cam in CAMERAS:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x480:rate=30",
                            "-frames:v", str(T), *ENCODER_ARGS, str(ep / VIDEO_NAME.format(camera=cam))], check=True)
        pos = np.zeros((T, 1, 3))
        pos[:] = [b["position_m"][0], b["position_m"][1], z_cut]
        np.savez(raw / "sim_state.npz", obj_pos=pos, obj_quat=np.tile([1.0, 0, 0, 0], (T, 1, 1)))
        (ep / "metadata.json").write_text(json.dumps({"id": name, "duration": T / 30, "sim": {
            "verifier_status": "pass", "scene": scene, "raw_episode": str(raw)}}))
    rows = cut_many(sorted(src.iterdir()), tmp_path / "out" / "eps", end_offset=-9, log_path=tmp_path / "log.jsonl")
    status = {r["episode"]: r["status"] for r in rows}
    assert status == {"episode_in": "cut", "episode_above": "drop"}
    kept = json.loads((tmp_path / "out/eps/episode_in/metadata.json").read_text())["sim"]["cut_after_release"]
    assert kept["end_offset"] == -9 and kept["inside_check"]["pass"] and "-9 frames" in kept["rule"]
    assert kept["git_commit"]
    assert "not inside" in next(r["reason"] for r in rows if r["status"] == "drop")
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 2
