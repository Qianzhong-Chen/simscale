"""One-env Isaac episodes for the Flow-GRPO debug run, through the unmodified matched-eval runner.

Each episode is one `run_reset_policy_verifier.py` process (1 env) talking to our policy server, with the matched
eval's flags (adaptive limit 30 s/object for multi-object scenes, 50-step chunks, dense render for video, jam
station cameras and start joints). Scenes come from the matched set with the bins swapped to the v2 USDs (mean-
colour fallback, so no black bins). Reward: placed fraction + a speed bonus at full success.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[5]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from mvp_dish import paths  # noqa: E402  (YAMLAB_ASSETS etc.; unset = NFS)

# Repo whose runner the episodes use: this one unless PIM_YAMLAB says otherwise (Lambda: /home/ubuntu/pim/yamlab).
ROOT = Path(os.environ.get("PIM_YAMLAB") or _REPO)

RUNNER = ROOT / "src/mvp_dish/policy/vla/scripts/run_reset_policy_verifier.py"
PREP = ROOT / "src/mvp_dish/policy_improve/online_rl/smoke/prep_isaac_scenes.py"
ISAAC_PY = Path(os.environ.get("PIM_ISAAC_PY", str(Path.home() / "miniforge3/envs/yam_lab/bin/python")))
SCENES = paths.assets("mvp_dish/us_mix_dish_real/reset_scenes_sam3d_bins")
DWELL_S = 2.1            # verifier dwell included in elapsed_sim_s at a pass
REAL_S_PER_DISH = 9.0    # median real seconds per dish over the 20 real successes (plan_v3 App. A)

# plan_v4 §1: the 10 multi-object real scenes (6 F7 real fails, 4 P real successes).
POOL = ["091502_838_b7bdf76d", "090215_558_4658e785", "085155_456_66c122ed", "092040_719_7324bcab",
        "091218_850_64f29a65", "085952_579_512f016d",
        "091648_322_1bb42618", "090758_581_59ac0a17", "091028_181_243b9f62", "090355_861_32712a7a"]


def prepare_station(run_dir: Path) -> None:
    """camera_config.json + initial_joints.json from eval_matched (via the smoke prep script, Isaac python)."""
    if (run_dir / "camera_config.json").exists() and (run_dir / "initial_joints.json").exists():
        return
    tmp = run_dir / "_station"
    subprocess.run([str(ISAAC_PY), str(PREP), str(tmp), "--num-envs", "1"], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    for name in ("camera_config.json", "initial_joints.json"):
        (tmp / name).replace(run_dir / name)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


def scene_file(scene_id: str, run_dir: Path) -> tuple[Path, int]:
    """Write {'scenes': [scene]} with v2 bins; return (path, object count)."""
    out = run_dir / "scenes" / f"{scene_id}.json"
    scene = scene_record(scene_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scenes": [scene]}, indent=1))
    return out, len(scene["objects"]) if "objects" in scene else int(scene["requested_number_of_objects"])


def run_episode(scene_path: Path, ep_dir: Path, run_dir: Path, port: int, n_objects: int,
                render_mode: str = "dense", timeout_s: float = 900.0) -> dict:
    """Run one 1-env episode; return the runner's per-episode result plus process timings.

    render_mode: dense renders every tick (matched-eval parity, smooth video); sparse renders only decision ticks."""
    per_object = 45.0 if n_objects == 1 else 30.0
    cmd = [str(ISAAC_PY), str(RUNNER), "--num-envs", "1", "--scenes-file", str(scene_path),
           "--camera-config", str(run_dir / "camera_config.json"),
           "--initial-joints", str(run_dir / "initial_joints.json"),
           "--adaptive-time-limit", "--time-limit-per-object", str(per_object), "--chunk-steps", "50",
           "--render-mode", render_mode, "--settle-drift-action", "warn", "--port", str(port),
           "--output-dir", str(ep_dir)]
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    ep_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(ep_dir / "runner.log", "w") as log:
        try:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    wall = time.monotonic() - t0
    res_path = ep_dir / "episode_00" / "result.json"
    out = {"rc": rc, "process_wall_s": wall}
    if res_path.exists():
        out["result"] = json.loads(res_path.read_text())
    summ = ep_dir / "summary_result.json"
    if summ.exists():
        out["summary"] = json.loads(summ.read_text())
    return out


def reward(result: dict | None, n_objects: int, *, speed_bonus: float = 0.5) -> dict:
    """placed fraction + speed_bonus * max(0, 1 - t/(1.5*T_ref)) at full success. No exploit gate yet (debug)."""
    if not result:
        return {"reward": 0.0, "placed_frac": 0.0, "success": 0.0, "time_s": float("nan"), "bonus": 0.0,
                "unknown": 0}
    objs = result.get("verifier", {}).get("objects", [])
    placed = sum(o.get("status") == "pass" for o in objs)
    unknown = sum(o.get("status") not in ("pass", "fail") for o in objs)
    frac = placed / max(n_objects, 1)
    success = result.get("finish_reason") == "verifier_pass" or result.get("verifier", {}).get("status") == "pass"
    t = float(result.get("elapsed_sim_s", float("nan"))) - DWELL_S if success else float("nan")
    t_ref = REAL_S_PER_DISH * n_objects
    bonus = speed_bonus * max(0.0, 1.0 - t / (1.5 * t_ref)) if success else 0.0
    return {"reward": frac + bonus, "placed_frac": frac, "success": float(success), "time_s": t, "bonus": bonus,
            "unknown": unknown}


# ---- batched waves (train_multi.py): N envs in one runner process, one scene per env slot -----------------------
def resolve_scene_paths(scene: dict) -> dict:
    """Background, bin and object USD paths on this host (stored as NFS absolute or asset-root-relative)."""
    for entry in (scene.get("background"), scene.get("bin"), *scene.get("objects", ())):
        if entry and entry.get("usd"):
            entry["usd"] = paths.resolve_str(entry["usd"])
    return scene


def scene_record(scene_id: str) -> dict:
    """One scene dict with this host's USD paths and the v2 bin swapped in."""
    scene = resolve_scene_paths(json.loads((SCENES / f"{scene_id}.json").read_text()))
    usd = scene["bin"]["usd"]
    if usd.endswith("_sam3d.usd"):
        v2 = usd.replace("_sam3d.usd", "_sam3d_v2.usd")
        if not Path(v2).exists():
            raise FileNotFoundError(v2)
        scene["bin"]["usd"] = v2
    return scene


def write_scenes(scene_ids: list[str], path: Path) -> list[int]:
    """Scenes file with one entry per env slot; returns each slot's object count."""
    cache = {s: scene_record(s) for s in set(scene_ids)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenes": [cache[s] for s in scene_ids]}, indent=1))
    return [len(cache[s]["objects"]) for s in scene_ids]


def run_wave(scenes_path: Path, out_dir: Path, station: Path, port: int, num_envs: int, *, device: str = "cuda:0",
             per_object_s: float = 30.0, render_mode: str = "sparse", timeout_s: float = 3600.0,
             visible_gpu: int | None = None) -> dict:
    """One runner process with num_envs envs; returns {rc, process_wall_s, results: [per-env result or None], summary}.

    visible_gpu: run the process with CUDA_VISIBLE_DEVICES=<gpu> and --device cuda:0, so Kit's renderer AND PhysX both
    sit on that card (with --device cuda:N alone every process rendered on GPU 0; Lambda 4xA6000 smoke, 2026-11-20)."""
    cmd = [str(ISAAC_PY), str(RUNNER), "--num-envs", str(num_envs), "--scenes-file", str(scenes_path),
           "--camera-config", str(station / "camera_config.json"),
           "--initial-joints", str(station / "initial_joints.json"),
           "--adaptive-time-limit", "--time-limit-per-object", str(per_object_s), "--chunk-steps", "50",
           "--render-mode", render_mode, "--settle-drift-action", "warn", "--port", str(port),
           "--device", device, "--output-dir", str(out_dir)]
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    if visible_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(visible_gpu)
        cmd[cmd.index("--device") + 1] = "cuda:0"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(out_dir / "runner.log", "w") as log:
        try:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    out = {"rc": rc, "process_wall_s": time.monotonic() - t0, "results": []}
    for i in range(num_envs):
        f = out_dir / f"episode_{i:02d}" / "result.json"
        out["results"].append(json.loads(f.read_text()) if f.exists() else None)
    summ = out_dir / "summary_result.json"
    out["summary"] = json.loads(summ.read_text()) if summ.exists() else None
    return out
