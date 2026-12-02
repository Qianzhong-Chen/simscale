"""CPU test of the first-frame bin guard (v2: black + flat): bin_guard.py (runner wrapper) +
common/bin_colour_check.py (detector) + record_drive.py's exit-75 retry. No Isaac, no GPU.

    ~/miniforge3/envs/yam_lab/bin/python test_bin_guard.py

Inputs (read-only): exported episodes on NFS. Frame 0 of top_camera-images-rgb.mp4 is decoded with cv2 and converted
BGR->RGB (the runner's frames are RGB); sim.scene / sim.camera_config.top come from that episode's metadata.json.
Where the batch dir still has it, the runner's own lossless frame 0 (first_top_camera.png) is checked as well: that is
exactly what the runner's guard sees (H.264 lowers the flat crate's blue fraction).
Samples: black = rs_vla_v1 / objrs_v1 (in place or under superseded_black_bins/); flat = the 6 cap_085952_v5
collect_v5a/obj2-3_b1 episodes under superseded_flat_bins/ (one Isaac process, v2 bins, fallback colour); normal =
clean rs_vla_v1 / cap_085952_v1 / objrs_v1 episodes. Everything the test writes (fake driver runs, a raw-episode round
trip) goes to a local temporary directory that is removed at the end. Exit status 0 = all checks passed.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bin_guard  # noqa: E402
from bin_guard import (EXIT_CODE, abort_record, check_bin, evaluate_envs, first_frame_gate,  # noqa: E402
                       ros_camera)
from bin_colour_check import BLACK_COLOURED_FRAC, BLACK_DARK_FRAC, FLAT_TEXTURE_MAX, WARN_COLOURED_FRAC  # noqa: E402


def flat_expected(r: dict) -> bool:
    """Detector v3: a measured, non-black floor is flat when bin-coloured < 0.5 OR texture < FLAT_TEXTURE_MAX."""
    return r["coloured"] < WARN_COLOURED_FRAC or r["texture"] < FLAT_TEXTURE_MAX
from paths import sanitize  # noqa: E402

PI = Path("/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve")
LAYOUT = "place_the_mixed_dishes_into_the_plastic_bin"
CHECK_DIR = PI / "object/black_bin_check"
RS, OBJRS, CAP, CAP5 = (PI / "scenario/rs_vla_v1", PI / "object/objrs_v1", PI / "scenario/cap_085952_v1",
                        PI / "scenario/cap_085952_v5")
SET_ROOTS = {"rs_vla_v1": RS, "objrs_v1": OBJRS, "cap_085952_v1": CAP, "cap_085952_v5": CAP5}
QUARANTINE = ("", "superseded_black_bins/", "superseded_flat_bins/")
REQUIRED_BLACK = ["episode_01a1e897-e995-72ef-b396-5a35c2222c95",   # rs_vla_v1 083755, gray tub
                  "episode_01a1e8dd-d10d-78c6-aab5-33dcc9f5337d"]   # rs_vla_v1 085155, blue crate
FAILURES: list[str] = []


def check(cond, what: str) -> None:
    if not cond:
        FAILURES.append(what)
        print(f"  FAIL: {what}", flush=True)


def resolve(set_root: Path, episode: str) -> Path | None:
    for sub in QUARANTINE:
        path = set_root / sub / LAYOUT / episode
        if (path / "metadata.json").exists():
            return path
    return None


def runner_png(sim: dict, episode: str, set_root: Path) -> np.ndarray | None:
    """The runner's own lossless frame 0 (first_top_camera.png, saved RGB->BGR), as RGB, if its batch dir exists."""
    batch = sim.get("batch") or {}
    out_dir, env = str(batch.get("output_dir") or ""), batch.get("env_index")
    marker = f"/{set_root.name}/"
    if marker not in out_dir or env is None:
        return None
    rel = out_dir.split(marker, 1)[1]
    for sub in QUARANTINE:
        ep = set_root / sub / rel / f"episode_{int(env):02d}"
        png, result = ep / "first_top_camera.png", ep / "result.json"
        if png.exists() and result.exists() and json.loads(result.read_text()).get("raw_episode") == episode:
            return cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
    return None


def load(path: Path, set_name: str, expect: str) -> dict:
    sim = json.loads((path / "metadata.json").read_text())["sim"]
    cap = cv2.VideoCapture(str(path / "top_camera-images-rgb.mp4"))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot decode frame 0 of {path}")
    return {"set": set_name, "expect": expect, "dir": path, "ep": path.name, "sim": sim,
            "scene": sim["scene"], "top": sim["camera_config"]["top"], "bin": sim["scene"]["bin"]["asset_id"],
            "scene_id": str(sim.get("scene_id") or "?"), "bgr": bgr, "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            "png": runner_png(sim, path.name, SET_ROOTS[set_name]),
            "where": next((q.strip("/") for q in QUARANTINE[1:] if q in str(path)), "in place")}


def select_samples() -> list[dict]:
    rs_black = json.loads((CHECK_DIR / "rs_vla_v1_black_episodes.json").read_text())
    obj_black = json.loads((CHECK_DIR / "objrs_v1_black_episodes.json").read_text())
    samples = []
    # black: the two named rs_vla_v1 episodes + 4 more (083755 gray, 085155 blue) + objrs_v1 one per bin type
    for ep in REQUIRED_BLACK + [rs_black[i] for i in (1, 14, 16, 21) if i < len(rs_black)]:
        path = resolve(RS, ep)
        check(path is not None, f"black sample {ep} not found in rs_vla_v1 or its superseded_black_bins")
        if path is not None:
            samples.append(load(path, "rs_vla_v1", "black"))
    picked = set()
    for ep in obj_black:
        path = resolve(OBJRS, ep)
        if path is None:
            continue
        s = load(path, "objrs_v1", "black")
        if s["bin"] not in picked:
            picked.add(s["bin"])
            samples.append(s)
    check(picked == {"blue_crate", "gray_bin"}, f"objrs_v1 black samples of both bin types (got {sorted(picked)})")
    # flat: all 6 episodes of the cap_085952_v5 flat process
    flat = sorted((CAP5 / "superseded_flat_bins" / LAYOUT).glob("episode_*"))
    check(len(flat) == 6, f"6 flat samples in cap_085952_v5/superseded_flat_bins (got {len(flat)})")
    samples += [load(p, "cap_085952_v5", "flat") for p in flat]
    # normal: rs_vla_v1 not in the black list: 2 each of 090215 / 091218 / 092040 + the 5 clean 085155
    per_scene: dict[str, list] = {}
    for path in sorted((RS / LAYOUT).glob("episode_*")):
        if path.name in rs_black:
            continue
        sim = json.loads((path / "metadata.json").read_text())["sim"]
        per_scene.setdefault(str(sim.get("scene_id"))[:6], []).append(path)
    for prefix, count in (("090215", 2), ("091218", 2), ("092040", 2), ("085155", 5)):
        paths = per_scene.get(prefix, [])[:count]
        check(len(paths) == count, f"rs_vla_v1 normal {prefix}: {len(paths)}/{count} episodes")
        samples += [load(p, "rs_vla_v1", "normal") for p in paths]
    samples += [load(p, "cap_085952_v1", "normal") for p in sorted((CAP / LAYOUT).glob("episode_*"))[:2]]
    picked = set()
    for path in sorted((OBJRS / LAYOUT).glob("episode_*")):
        if path.name in obj_black:
            continue
        s = load(path, "objrs_v1", "normal")
        if s["bin"] not in picked:
            picked.add(s["bin"])
            samples.append(s)
        if len(picked) == 2:
            break
    return samples


def per_sample(samples: list[dict]) -> None:
    print("\n== 1. per-sample verdicts (frame 0, RGB, bgr=False) ==")
    print(f"detector thresholds (common/bin_colour_check.py): black = dark > {BLACK_DARK_FRAC} and coloured < "
          f"{BLACK_COLOURED_FRAC}; warn = not black and coloured < {WARN_COLOURED_FRAC}. "
          f"guard v2: a warn with the floor in view = flat (aborts like black)")
    print("margins: m_dark = dark - 0.5, m_col = 0.1 - coloured (black needs both > 0); m_flat = coloured - 0.5 "
          "(flat when < 0). png = the runner's lossless first_top_camera.png (what the runner guard sees); "
          "swap = coloured with R/B swapped")
    header = (f"{'expect':6} {'set':13} {'episode':22} {'scene':6} {'bin':10} {'dark':>5} {'col':>5} {'n_px':>5} "
              f"{'verdict':7} {'m_dark':>6} {'m_col':>6} {'m_flat':>6} {'png col':>7} {'png verdict':11} {'swap':>5} "
              f"where")
    print(header)
    print("-" * len(header))
    for s in samples:
        r = check_bin(s["rgb"], s["scene"], s["top"], "rgb")
        r_bgr = check_bin(s["bgr"], s["scene"], s["top"], "bgr")
        swapped = check_bin(s["bgr"], s["scene"], s["top"], "rgb")  # the wrong channel order
        r_png = check_bin(s["png"], s["scene"], s["top"], "rgb") if s["png"] is not None else None
        s["result"], s["result_png"] = r, r_png
        png_col = f"{r_png['coloured']:.3f}" if r_png else "-"
        png_verdict = r_png["verdict"] if r_png else "-"
        print(f"{s['expect']:6} {s['set']:13} {s['ep'][8:30]:22} {s['scene_id'][:6]:6} {s['bin']:10} "
              f"{r['dark']:5.3f} {r['coloured']:5.3f} {r['n_px']:5d} {r['verdict']:7} "
              f"{r['dark'] - 0.5:+6.3f} {0.1 - r['coloured']:+6.3f} {r['coloured'] - 0.5:+6.3f} "
              f"{png_col:>7} {png_verdict:11} {swapped['coloured']:5.3f} {s['where']}")
        name = f"{s['set']} {s['ep']}"
        check(r == r_bgr, f"{name}: RGB with bgr=False and BGR with bgr=True disagree")
        if s["expect"] == "black":
            check(r["verdict"] == "black" and (r_png is None or r_png["verdict"] == "black"),
                  f"{name}: known black sample not black")
        elif s["expect"] == "normal":
            check(r["verdict"] == "ok" and (r_png is None or r_png["verdict"] == "ok"),
                  f"{name}: known normal sample flagged ({r['verdict']}, png {r_png and r_png['verdict']})")
            if r_png is not None:
                check(abs(r_png["dark"] - r["dark"]) <= 0.05 and abs(r_png["coloured"] - r["coloured"]) <= 0.05,
                      f"{name}: runner PNG measurement differs from the mp4 frame ({r_png} vs {r})")
        else:  # flat: verdict follows the v3 rule (coloured < 0.5 or texture < 2.5); one such sample alone aborts
            check(r["verdict"] == ("flat" if flat_expected(r) else "ok"),
                  f"{name}: flat sample verdict {r['verdict']} does not follow coloured {r['coloured']} / texture {r['texture']}")
            check(r["verdict"] == "flat", f"{name}: known flat sample not flagged by detector v3 (texture {r['texture']})")
            if flat_expected(r):
                d = first_frame_gate([s["rgb"]], [s["scene"]], [s["top"]], mode="abort")
                check(d["abort"] and d["exit_code"] == 75 and d["flat_envs"] == [0],
                      f"{name}: flat sample alone must abort")
        if s["expect"] == "normal" and s["bin"] == "blue_crate":
            check(swapped["coloured"] < WARN_COLOURED_FRAC,
                  f"{name}: swapped channel order should lose the crate blue (got {swapped['coloured']})")

    def group(expect, key="result"):
        return [s[key] for s in samples if s["expect"] == expect and s[key] is not None]
    black, normal, flat = group("black"), group("normal"), group("flat")
    print(f"\nblack  n={len(black):2d} dark min {min(r['dark'] for r in black):.3f} (margin "
          f"{min(r['dark'] for r in black) - 0.5:+.3f}); coloured max {max(r['coloured'] for r in black):.3f} "
          f"(margin {0.1 - max(r['coloured'] for r in black):+.3f})")
    print(f"normal n={len(normal):2d} dark max {max(r['dark'] for r in normal):.3f} (margin to 0.5: "
          f"{0.5 - max(r['dark'] for r in normal):+.3f}); coloured min {min(r['coloured'] for r in normal):.3f} "
          f"(margin to 0.1: {min(r['coloured'] for r in normal) - 0.1:+.3f}, to flat 0.5: "
          f"{min(r['coloured'] for r in normal) - 0.5:+.3f}); runner PNG coloured min "
          f"{min(r['coloured'] for r in group('normal', 'result_png')):.3f}")
    for label, key in (("mp4", "result"), ("runner PNG", "result_png")):
        rows = group("flat", key)
        under = [r for r in rows if flat_expected(r)]
        print(f"flat   n={len(rows):2d} ({label}) dark max {max(r['dark'] for r in rows):.3f}; coloured "
              f"[{min(r['coloured'] for r in rows):.3f}, {max(r['coloured'] for r in rows):.3f}]; flagged flat "
              f"{len(under)}/{len(rows)} (lowest {min(r['coloured'] for r in rows):.3f}, margin "
              f"{0.5 - min(r['coloured'] for r in rows):+.3f}); NOT flagged alone: "
              f"{sorted(r['coloured'] for r in rows if r['coloured'] >= WARN_COLOURED_FRAC)}")
    check(sum(r["verdict"] == "flat" for r in flat) >= 1, "at least one flat sample flagged (mp4)")
    check(sum(r["verdict"] == "flat" for r in group("flat", "result_png")) >= 1,
          "at least one flat sample flagged on the runner's own frames")
    for expect in ("black", "normal"):
        bins = {s["bin"] for s in samples if s["expect"] == expect}
        check(bins == {"blue_crate", "gray_bin"}, f"{expect} samples cover both bin types (got {sorted(bins)})")
    print(f"runner PNG cross-checks: {sum(s['png'] is not None for s in samples)}/{len(samples)} samples")


def batch(samples: list[dict], key: str = "rgb"):
    return [s[key] for s in samples], [s["scene"] for s in samples], [s["top"] for s in samples]


def decision_path(samples: list[dict]) -> None:
    print("\n== 2. runner decision path (first_frame_gate, as record_runner calls it) ==")
    black = [s for s in samples if s["expect"] == "black"]
    normal = [s for s in samples if s["expect"] == "normal"]
    flat = [s for s in samples if s["expect"] == "flat"]
    flat_low = [s for s in flat if s["result"]["coloured"] < WARN_COLOURED_FRAC]
    flat_high = [s for s in flat if s["result"]["coloured"] >= WARN_COLOURED_FRAC]

    d = first_frame_gate(*batch(black), mode="abort", channel_order="rgb")
    print(f"black batch ({len(black)} envs), mode abort -> abort={d['abort']} exit_code={d['exit_code']} "
          f"all_ok={d['all_ok']} black_envs={d['black_envs']} flat_envs={d['flat_envs']}")
    for line in d["lines"][:2] + d["lines"][-1:]:
        print("   ", line)
    check(d["abort"] and d["exit_code"] == EXIT_CODE == 75 and d["all_ok"] is False, "black batch must abort with 75")
    check(d["black_envs"] == d["abort_envs"] == list(range(len(black))) and d["flat_envs"] == [],
          "every black env listed; abort_envs = black_envs")

    d = first_frame_gate(*batch(flat), mode="abort")
    expect_flat = [i for i, s in enumerate(flat) if flat_expected(s["result"])]
    print(f"flat batch (cap_085952_v5 obj2-3_b1 mp4 frames, {len(flat)} envs), mode abort -> abort={d['abort']} "
          f"exit_code={d['exit_code']} all_ok={d['all_ok']} flat_envs={d['flat_envs']} abort_envs={d['abort_envs']}")
    for line in d["lines"]:
        print("   ", line)
    check(d["abort"] and d["exit_code"] == 75 and d["all_ok"] is False, "flat batch must abort with 75")
    check(d["flat_envs"] == d["abort_envs"] == expect_flat and d["black_envs"] == [] and d["warn_envs"] == [],
          "flat envs listed as flat_envs / abort_envs")
    all_ok, _ = evaluate_envs(*batch(flat))
    check(all_ok is False, "evaluate_envs(flat) -> all_ok False")
    if all(s["png"] is not None for s in flat):
        d = first_frame_gate(*batch(flat, "png"), mode="abort")
        print(f"flat batch on the runner's own frames (first_top_camera.png) -> abort={d['abort']} "
              f"flat_envs={d['flat_envs']} coloured={[r['coloured'] for r in d['results']]}")
        print("   ", d["lines"][-1])
        check(d["abort"] and d["flat_envs"], "flat batch aborts on the runner's own frames too")

    d = first_frame_gate(*batch(normal), mode="abort", channel_order="rgb")
    print(f"normal batch ({len(normal)} envs), mode abort -> abort={d['abort']} exit_code={d['exit_code']} "
          f"all_ok={d['all_ok']} black={d['black_envs']} flat={d['flat_envs']} warn={d['warn_envs']}")
    print("   ", d["lines"][-1])
    check(not d["abort"] and d["exit_code"] == 0 and d["all_ok"] is True and not d["abort_envs"]
          and not d["warn_envs"], "normal batch passes")
    d_png = first_frame_gate(*batch([s for s in normal if s["png"] is not None], "png"), mode="abort")
    check(not d_png["abort"] and not d_png["abort_envs"], "normal batch passes on the runner's own frames")
    rc = d["render_checks"][0]
    print("    sim.render_check written for env 0:", json.dumps(rc))
    guard = rc["bin_guard"]
    check(guard["detector"] == "src/mvp_dish/policy_improve/common/bin_colour_check.py", "render_check detector path")
    check(guard["detector_sha256"] == bin_guard.DETECTOR_SHA256 and len(guard["detector_sha256"]) == 64,
          "render_check detector sha256")
    check(guard["guard"] == "bin_guard v2 (2026-11-17)", "render_check guard version v2")
    check({k: guard[k] for k in ("frame", "camera", "mode", "verdict", "black", "warn")} ==
          {"frame": 0, "camera": "top", "mode": "abort", "verdict": "ok", "black": False, "warn": False},
          "render_check fields")
    check(all(k in guard for k in ("dark", "coloured", "n_px")), "render_check has dark/coloured/n_px")
    check(json.loads(json.dumps(sanitize(rc))) == rc, "render_check is plain JSON, unchanged by sanitize")

    mixed = normal[:3] + black[:1] + normal[3:5]
    d = first_frame_gate(*batch(mixed), mode="abort")
    print(f"mixed normal+black (black at env 3 of {len(mixed)}) -> abort={d['abort']} abort_envs={d['abort_envs']}")
    check(d["abort"] and d["black_envs"] == d["abort_envs"] == [3], "one black env aborts the whole process")
    mixed = normal[:2] + flat_low[:1] + normal[2:5]
    d = first_frame_gate(*batch(mixed), mode="abort")
    print(f"mixed normal+flat (flat coloured {flat_low[0]['result']['coloured']} at env 2 of {len(mixed)}) -> "
          f"abort={d['abort']} flat_envs={d['flat_envs']} abort_envs={d['abort_envs']}")
    print("   ", d["lines"][0])
    check(d["abort"] and d["exit_code"] == 75 and d["flat_envs"] == d["abort_envs"] == [2],
          "one flat env aborts the whole process")
    if flat_high:
        mixed = normal[:2] + flat_high + normal[2:4]
        d = first_frame_gate(*batch(mixed), mode="abort")
        print(f"LIMITATION (reported, not a failure): normal + only the flat sample(s) with coloured >= 0.5 "
              f"{[s['result']['coloured'] for s in flat_high]} -> abort={d['abort']}; the real flat process aborts "
              f"because its siblings fall below 0.5")

    d = first_frame_gate(*batch(flat_low[:2]), mode="warn")
    print(f"flat batch, mode warn -> abort={d['abort']} exit_code={d['exit_code']}; render_check verdict="
          f"{d['render_checks'][0]['bin_guard']['verdict']}")
    print("   ", d["lines"][-1])
    check(not d["abort"] and d["exit_code"] == 0 and d["render_checks"][0]["bin_guard"]["verdict"] == "flat",
          "warn mode records and marks flat")
    d = first_frame_gate(*batch(black[:2]), mode="warn")
    check(not d["abort"] and d["render_checks"][0]["bin_guard"]["black"] is True, "warn mode records and marks black")

    d = first_frame_gate(None, [s["scene"] for s in black[:2]], [s["top"] for s in black[:2]], mode="off")
    print(f"mode off -> abort={d['abort']} render_check={json.dumps(d['render_checks'][0])}")
    check(not d["abort"] and d["render_checks"][0]["bin_guard"]["checked"] is False, "off mode checks nothing")

    # floor not in view / detector cannot run -> warn, never abort (also on a flat-process frame)
    for s in (normal[0], flat_low[0]):
        far = json.loads(json.dumps(s["scene"]))
        far["bin"]["position_m"][1] += 3.0
        no_opening = json.loads(json.dumps(s["scene"]))
        no_opening["bin"].pop("opening")
        d = first_frame_gate([s["rgb"], s["rgb"], black[0]["rgb"]], [far, no_opening, black[0]["scene"]],
                             [s["top"], s["top"], black[0]["top"]], mode="abort")
        print(f"{s['expect']} frame: bin moved 3 m sideways (out of view) / bin without opening / black env:")
        for line in d["lines"]:
            print("   ", line)
        check(d["results"][0]["verdict"] == "warn" and "not in view" in d["results"][0].get("reason", ""),
              "floor out of view -> warn")
        check(d["results"][1]["verdict"] == "warn" and "detector error" in d["results"][1].get("reason", ""),
              "detector error -> warn with reason")
        check(d["abort"] and d["abort_envs"] == [2] and d["warn_envs"] == [0, 1] and d["flat_envs"] == [],
              "warns never abort; the black env does")
        d = first_frame_gate([s["rgb"], s["rgb"]], [far, no_opening], [s["top"], s["top"]], mode="abort")
        check(not d["abort"] and d["exit_code"] == 0 and d["all_ok"] is True, "a batch with only warns is recorded")

    # pinned (no --camera-config) cameras are OpenGL: converting must give the same polygon and verdict
    s = normal[0]
    q = s["top"]["rot_wxyz"]
    gl_top = dict(s["top"], convention="opengl", rot_wxyz=[-q[1], q[0], q[3], -q[2]])  # q_ros * (0,1,0,0)
    check(check_bin(s["rgb"], s["scene"], gl_top) == check_bin(s["rgb"], s["scene"], s["top"]),
          "OpenGL camera convention converts to the same ROS projection")
    check(np.allclose(np.abs(ros_camera(gl_top)["rot_wxyz"]), np.abs(q)), "OpenGL->ROS quaternion round trip")

    # bin_guard_abort.json content (runner writes it through paths.sanitize)
    envs = black[:2] + flat_low[:2] + normal[:1]
    d = first_frame_gate(*batch(envs), mode="abort")
    rec = sanitize(abort_record(d, [x["scene"] for x in envs],
                                {"device": "cuda:0", "output_dir": str(HERE / "fake_batch"), "record_dir": None}))
    text = json.dumps(rec, indent=1)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "bin_guard_abort.json").write_text(text)
        back = json.loads((Path(tmp) / "bin_guard_abort.json").read_text())
    print(f"bin_guard_abort.json: guard={back['guard']!r} exit_code={back['exit_code']} abort_envs="
          f"{back['abort_envs']} black_envs={back['black_envs']} flat_envs={back['flat_envs']} "
          f"warn_envs={back['warn_envs']} process keys={sorted(back['process'])} ({len(text)} bytes)")
    check(back["exit_code"] == 75 and back["abort_envs"] == [0, 1, 2, 3] and back["black_envs"] == [0, 1]
          and back["flat_envs"] == [2, 3] and len(back["envs"]) == 5, "abort record content")
    check([e["verdict"] for e in back["envs"]] == ["black", "black", "flat", "flat", "ok"], "abort record verdicts")
    check("/home/" not in text, "abort record holds no /home/<user>/yamlab paths after sanitize")


FAKE_RUNNER = r'''
import json, os, shutil, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--output-dir") + 1]); out.mkdir(parents=True, exist_ok=True)
assert a[a.index("--bin-guard") + 1] == os.environ["FAKE_EXPECT_MODE"], a
counter = Path(os.environ["FAKE_COUNTER"]); calls = (int(counter.read_text()) if counter.exists() else 0) + 1
counter.write_text(str(calls))
print("fake runner call", calls, flush=True)
if calls <= int(os.environ["FAKE_ABORTS"]):
    if os.environ.get("FAKE_ABORT_JSON"):  # a real bin_guard v2 abort record
        shutil.copy(os.environ["FAKE_ABORT_JSON"], out / "bin_guard_abort.json")
    elif os.environ.get("FAKE_NO_ABORT_FILE") != "1":  # a v1-style record (black_envs only)
        (out / "bin_guard_abort.json").write_text(json.dumps({"black_envs": [0], "exit_code": 75}))
    sys.exit(75)
(out / "summary_result.json").write_text(json.dumps({"verifier_counts": {"pass": 1, "fail": 0, "unknown": 0, "error": 0}}))
'''


def driver_loop(normal: dict, flat: list[dict], tmp: Path) -> None:
    print("\n== 3. record_drive.py exit-75 handling (real main(), fake runner, local temp record dir) ==")
    import record_drive as rd
    scenes = tmp / "scenes"
    scenes.mkdir()
    (scenes / "index.json").write_text(json.dumps({"sceneA": {}}))
    (scenes / "sceneA.json").write_text(json.dumps(normal["scene"]))
    fake = tmp / "fake_runner.py"
    fake.write_text(FAKE_RUNNER)
    rd.RUNNER, rd.PY = fake, Path(sys.executable)
    base_env = dict(rd.ENV)

    def drive(run: str, aborts: int, extra=(), no_file=False, mode="abort", abort_json=None):
        counter = tmp / f"{run}_{len(list(tmp.glob('*.count')))}.count"  # fresh call counter per driver run
        rd.ENV = dict(base_env, FAKE_COUNTER=str(counter), FAKE_ABORTS=str(aborts), FAKE_EXPECT_MODE=mode,
                      FAKE_NO_ABORT_FILE="1" if no_file else "0", FAKE_ABORT_JSON=str(abort_json or ""))
        argv = ["record_drive.py", "--record-dir", str(tmp / "rec"), "--scenes-dir", str(scenes), "--run-name", run,
                "--no-export", *extra]
        buf, old = io.StringIO(), sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(buf):
                rd.main()
            code = 0
        except SystemExit as exc:
            code = exc.code
        finally:
            sys.argv = old
        events = [line for line in buf.getvalue().splitlines() if line.split()[:1] and line.split()[0] in
                  ("START", "GUARD", "RETRY", "DONE", "FAIL", "SKIP")]
        calls = int(counter.read_text()) if counter.exists() else 0
        sup_dir = tmp / "rec/runs" / run / "superseded_black_bins"
        superseded = sorted(sup_dir.glob("*")) if sup_dir.exists() else []
        print(f"[{run}] aborts={aborts} {' '.join(extra)} -> exit {code}, runner calls {calls}")
        for line in events:
            print("    " + line.replace(str(tmp), "<tmp>"))
        return code, events, calls, superseded

    code, ev, calls, sup = drive("one_abort", 1)
    kinds = [e.split()[0] for e in ev]
    check(code == 0 and calls == 2 and kinds == ["START", "GUARD", "RETRY", "START", "DONE"], "abort once -> retry -> DONE")
    check(len(sup) == 1 and (sup[0] / "bin_guard_abort.json").exists() and len(list(sup[0].glob("*.log"))) == 1,
          "aborted batch dir + its log moved to superseded_black_bins/<batch>_<t>/")
    check("black/flat bin at frame 0 in 1/1 envs [0]" in ev[1], "v1-style record (black_envs only) still read")
    batch_name = sup[0].name.rsplit("_", 1)[0] if sup else "?"
    check((tmp / "rec/runs/one_abort" / batch_name / "summary_result.json").exists(), "retried batch output in place")
    plan = json.loads((tmp / "rec/runs/one_abort/plan.json").read_text())
    check(plan.get("bin_guard") == {"mode": "abort", "retries": 1, "abort_exit_code": 75}, "plan.json records the guard")

    code, ev, calls, sup = drive("one_abort", 0)
    check(code == 0 and calls == 0 and [e.split()[0] for e in ev] == ["SKIP"], "resume: finished batch is skipped")

    code, ev, calls, sup = drive("two_aborts", 2)
    kinds = [e.split()[0] for e in ev]
    check(code == 1 and calls == 2 and kinds == ["START", "GUARD", "RETRY", "START", "GUARD", "FAIL"],
          "default 1 retry: second abort -> FAIL")
    check(ev[-1].split()[2] == "75" and len(sup) == 2, "FAIL line carries exit 75; both attempts superseded")

    code, ev, calls, sup = drive("retries0", 1, ("--bin-guard-retries", "0"))
    check(code == 1 and calls == 1 and [e.split()[0] for e in ev] == ["START", "GUARD", "FAIL"], "--bin-guard-retries 0")

    code, ev, calls, sup = drive("no_file", 1, no_file=True)
    check(code == 1 and calls == 1 and [e.split()[0] for e in ev] == ["START", "FAIL"] and not sup,
          "exit 75 without bin_guard_abort.json is a plain FAIL (no retry, nothing moved)")

    code, ev, calls, sup = drive("warn_mode", 0, ("--bin-guard", "warn"), mode="warn")
    check(code == 0 and calls == 1, "--bin-guard is forwarded to the runner")

    # a real v2 abort record of the flat process (6 envs: one scene x 6 repeats in one batch)
    d = first_frame_gate(*batch(flat), mode="abort")
    record = tmp / "flat_abort.json"
    record.write_text(json.dumps(sanitize(abort_record(d, [s["scene"] for s in flat]))))
    code, ev, calls, sup = drive("flat_process", 1, ("--repeats", str(len(flat))), abort_json=record)
    guard = next((e for e in ev if e.startswith("GUARD")), "")
    want = f"black/flat bin at frame 0 in {len(d['abort_envs'])}/{len(flat)} envs {d['abort_envs']}"
    check(code == 0 and calls == 2 and want in guard, f"GUARD line names the flat envs ({want!r})")
    check(len(sup) == 1 and json.loads((sup[0] / "bin_guard_abort.json").read_text())["flat_envs"] == d["flat_envs"],
          "flat abort record kept in superseded_black_bins/")


def raw_and_export(sample: dict, tmp: Path) -> None:
    print("\n== 4. sim.render_check through raw_writer -> raw_metadata.json -> export real_metadata() ==")
    from export_raw_to_yam import real_metadata
    from raw_writer import CAMERAS, BatchRecorder
    rc = first_frame_gate([sample["rgb"]], [sample["scene"]], [sample["top"]], mode="abort")["render_checks"][0]
    rec = BatchRecorder(tmp / "rt", 1, write="all")
    eid = rec.start(0, {"arm_base_pos": np.zeros((2, 3)), "env_origin": np.zeros(3)})
    for t in range(3):
        rec.capture(0, {cam: sample["rgb"] for cam in CAMERAS}, {"t_sim": np.float64(t / 30)})
    rec.finish(0)
    keep = ("source", "scene_set", "scene_id", "verifier_status", "policy", "scene", "camera_config", "initial_joints")
    sim_block = {k: sample["sim"].get(k) for k in keep} | {"render_check": rc}
    rec.finalize(0, {"metadata": {"id": eid, "task_name": "t", "env_loop_frequency": 30.0, "sim": sim_block},
                     "index": {"source": sim_block["source"]}}, kept=True)
    raw_dir = tmp / "rt/raw" / f"episode_{eid}"
    raw = json.loads((raw_dir / "raw_metadata.json").read_text())
    exported = real_metadata(raw, dict(np.load(raw_dir / "sim_state.npz")))
    print("raw_metadata.json sim.render_check.bin_guard keys:", sorted(raw["sim"]["render_check"]["bin_guard"]))
    check(raw["sim"]["render_check"] == rc, "raw_metadata.json carries sim.render_check")
    check(exported["sim"]["render_check"] == rc, "exported metadata.json (real_metadata) carries sim.render_check")


def runner_source_order() -> None:
    print("\n== 5. record_runner.py: guard placement (source order; the runner needs Isaac to import) ==")
    src = (HERE / "record_runner.py").read_text()
    marks = {"settle loop": "for settle_step in range(60 * SUBSTEPS):",
             "guard": "guard = first_frame_gate(", "abort exit": 'os._exit(guard["exit_code"])',
             "review videos": "for i in range(n if review_video else 0):",
             "BatchRecorder": "recorder = BatchRecorder(", "policy connect": "connection = (connect(",
             "first frames": "if tick == 0 and args.save_first_frames:", "recorder.start": "recorder.start(i, {",
             "render_check": '"render_check": render_checks[i]'}
    pos = {name: src.find(text) for name, text in marks.items()}
    print("  " + " < ".join(f"{name}@{src.count(chr(10), 0, p) + 1}" for name, p in sorted(pos.items(),
                                                                                       key=lambda kv: kv[1])))
    check(all(p >= 0 for p in pos.values()), f"all markers present {pos}")
    check(pos["settle loop"] < pos["guard"] < pos["abort exit"] <
          min(pos["review videos"], pos["BatchRecorder"], pos["policy connect"], pos["first frames"],
              pos["recorder.start"]), "guard runs after settling and before anything is written")
    check('choices=("abort", "warn", "off"), default="abort"' in src, "--bin-guard abort|warn|off, default abort")
    check('if guard["abort"]:' in src, "runner aborts on the gate's abort flag (black or flat in v2)")


def main() -> int:
    print(f"{bin_guard.GUARD_VERSION}; detector {bin_guard.DETECTOR} sha256 {bin_guard.DETECTOR_SHA256}")
    samples = select_samples()
    print("samples: " + ", ".join(f"{sum(s['expect'] == e for s in samples)} {e}" for e in ("black", "flat", "normal")))
    per_sample(samples)
    decision_path(samples)
    with tempfile.TemporaryDirectory(prefix="test_bin_guard_") as tmp:
        normal = next(s for s in samples if s["expect"] == "normal")
        driver_loop(normal, [s for s in samples if s["expect"] == "flat"], Path(tmp))
        raw_and_export(normal, Path(tmp))
    runner_source_order()
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    for failure in FAILURES:
        print("  -", failure)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
