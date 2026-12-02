"""Raw per-tick sim episode logs for record_runner.py (pim-scenario, shared with pim-object).

No Isaac imports: this module only buffers per-tick arrays and streams camera frames to ffmpeg.

One raw episode = one environment's rollout, written atomically to
    <record_dir>/raw/episode_<uuid7>/
        sim_state.npz                      per-tick robot / command / object arrays (see SIM_STATE_DOC)
        top_camera-images-rgb.mp4          640x480 H.264 (Constrained Baseline, no B-frames, yuv420p), 30/1 fps,
        left_camera-images-rgb.mp4         one frame per policy tick: frame t = the image the policy would see
        right_camera-images-rgb.mp4        at tick t (before that tick's action is applied)
        raw_metadata.json                  full metadata (task, sim block: source, scene, verdict, policy, runner, env)
and one line per episode (written or not) is appended to <record_dir>/episodes.jsonl.

This is NOT the training format; export_raw_to_yam.py converts it (behind --confirm-format).
"""
from __future__ import annotations

import fcntl
import json
import queue
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from paths import sanitize  # noqa: E402  (repo-relative paths in everything written)

CAMERAS = ("top_camera", "left_camera", "right_camera")
VIDEO_NAME = "{camera}-images-rgb.mp4"
FPS = 30
WIDTH, HEIGHT = 640, 480
F_SETPIPE_SZ = 1031

# x264 settings: Constrained Baseline (as the real D405 recordings), no B-frames (frame-exact cuts), GOP 1 s.
ENCODER_ARGS = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-profile:v", "baseline", "-bf", "0",
                "-g", str(FPS), "-pix_fmt", "yuv420p", "-threads", "1")

SIM_STATE_DOC = {
    "_frames": "Every per-tick array has T rows; row t = policy tick t (30 Hz). Observation fields are read at the "
               "start of tick t, before that tick's action is applied; action fields are what was commanded/applied "
               "at tick t; verifier_status is evaluated after tick t's physics. Positions are in the env frame "
               "(world minus env_origin; the env frame is world-aligned). Quaternions are wxyz.",
    "t_sim": "(T,) float64 s since episode start = t/30",
    "wall_time": "(T,) float64 unix s when tick t was captured (sim runs slower than real time)",
    "state": "(T,14) float32 policy state exactly as observations() builds it: [L j1-j6, L grip, R j1-j6, R grip], "
             "grip = clip(q[left_finger] / OPEN, 0, 1), OPEN = -0.0475 m, 1 = open",
    "joint_pos": "(T,2,J) float32 measured joint positions [left arm, right arm] in joint_names order (rad; finger "
                 "slides in m)",
    "joint_vel": "(T,2,J) float32 measured joint velocities",
    "finger_pos_m": "(T,2,2) float32 measured finger slides [arm][left_finger, right_finger] (m; OPEN = -0.0475)",
    "action_raw": "(T,14) float32 raw policy target for tick t (VLA: chunk[:, t % chunk_steps]; expert: act()), "
                  "normalised gripper (1 = open), unclipped",
    "joint_target_applied": "(T,2,6) float32 joint1-6 targets actually sent by apply() (joint limits, then +-0.08 rad "
                            "around the measured position)",
    "gripper_cmd_raw_norm": "(T,2) float32 commanded gripper [L,R] as output by the policy (normalised, unclipped)",
    "gripper_cmd_raw_m": "(T,2) float32 to_finger(commanded) = OPEN * clip(cmd, 0, 1) (m), before the rate clamp",
    "gripper_cmd_applied_m": "(T,2,2) float32 finger targets actually sent [arm][left_finger,right_finger] "
                             "(to_finger(cmd) clamped to +-5 mm around each measured finger)",
    "gripper_cmd_applied_norm": "(T,2) float32 clip(gripper_cmd_applied_m[:, :, 0] / OPEN, 0, 1)",
    "action_applied": "(T,14) float32 [applied j1-j6, applied grip norm] per arm (convenience; grip from "
                      "gripper_cmd_applied_norm)",
    "target_applied_full": "(T,2,J) float32 full joint-position target vector per arm after apply() (sim units)",
    "clamped": "(T,14) bool: applied differs from raw by > 1e-5 (joints in rad; gripper in m vs to_finger(raw)) - the "
               "joint-limit / rate clamp or the [0,1] gripper clip changed the command",
    "inference": "(T,) bool: a new VLA chunk was requested at tick t (always False for experts)",
    "chunk_index": "(T,) int32 index of the VLA chunk in use (-1 for experts)",
    "chunk_step": "(T,) int32 step inside that chunk (t % chunk_steps; -1 for experts)",
    "link6_pose": "(T,2,7) float32 link_6 pose [arm][x,y,z,qw,qx,qy,qz], env frame",
    "obj_pos": "(T,K,3) float32 object root position, env frame",
    "obj_quat": "(T,K,4) float32 object root orientation wxyz",
    "obj_lin_vel": "(T,K,3) float32 object linear velocity (world-aligned, m/s)",
    "obj_ang_vel": "(T,K,3) float32 object angular velocity (rad/s)",
    "verifier_status": "(T,) int8 verifier verdict computed after tick t (-1 not evaluated, 0 fail, 1 pass, "
                       "2 unknown, 3 error); evaluated every 3rd tick and at the time limit, as in the runner",
    "obj_ids, obj_assets": "(K,) str, object order of the obj_* arrays (scene order)",
    "bin_pos, bin_quat, bin_yaw": "kinematic bin pose (env frame, constant); bin_asset; bin opening is in "
                                  "raw_metadata.json sim.scene.bin.opening",
    "env_origin": "(3,) float64 world position of the env origin",
    "arm_base_pos": "(2,3) float64 left/right arm root position, env frame",
    "joint_names": "(J,) str joint order of joint_pos / target_applied_full (same for both arms)",
}
VERIFIER_CODES = {"fail": 0, "pass": 1, "unknown": 2, "error": 3}


def uuid7() -> str:
    """Time-ordered UUID (version 7), the id style of the real recordings (episode_0197f4c2-5c1a-7...)."""
    ms = time.time_ns() // 1_000_000
    rand = secrets.randbits(74)
    value = (ms << 80) | (0x7 << 76) | ((rand >> 62) << 64) | (0b10 << 62) | (rand & ((1 << 62) - 1))
    return str(uuid.UUID(int=value))


def video_packets(path: Path) -> dict:
    """codec, profile, size, pix_fmt, fps and packet count of the first video stream (no decode)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_read_packets",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)["streams"][0]


class EncoderStream:
    """One ffmpeg process fed raw RGB frames through a pipe by its own thread (bounded queue => bounded RAM)."""

    def __init__(self, path: Path, *, queue_frames: int = 8):
        self.path = Path(path)
        self.log = self.path.with_suffix(".ffmpeg.log")
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
               "-framerate", str(FPS), "-i", "pipe:0", "-an", *ENCODER_ARGS, "-fps_mode", "passthrough",
               "-movflags", "+faststart", str(self.path)]
        self._log_fh = open(self.log, "wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log_fh)
        try:
            fcntl.fcntl(self.proc.stdin.fileno(), F_SETPIPE_SZ, 1 << 20)  # one 640x480 frame fits in the pipe
        except OSError:
            pass
        self.queue: queue.Queue = queue.Queue(maxsize=queue_frames)
        self.frames = 0
        self.error: BaseException | None = None
        self.returncode: int | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                frame = self.queue.get()
                if frame is None:
                    break
                if self.error is None:
                    self.proc.stdin.write(memoryview(frame).cast("B"))
        except BaseException as exc:  # broken pipe etc.; reported at close()
            self.error = exc
            while self.queue.get() is not None:  # drain so put() never blocks forever
                pass
        finally:
            try:
                self.proc.stdin.close()
            except BaseException:
                pass
            self.returncode = self.proc.wait()
            self._log_fh.close()

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"expected ({HEIGHT},{WIDTH},3) uint8, got {rgb.shape} {rgb.dtype}")
        self.queue.put(np.ascontiguousarray(rgb))
        self.frames += 1

    def finish(self) -> None:
        """Signal end of stream (non-blocking)."""
        self.queue.put(None)

    def wait(self) -> None:
        self.thread.join()
        if self.error is not None or self.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path} (rc={self.returncode}, {self.error!r}): "
                               f"{self.log.read_text(errors='replace')[-2000:]}")
        self.log.unlink(missing_ok=True)

    def kill(self) -> None:
        try:
            self.proc.kill()
        except BaseException:
            pass


class BatchRecorder:
    """Raw logs for every env of one runner batch.

    Per env: start() once before its first tick; capture() every tick it is active; finish() when it stops
    (closes its encoders in the background); finalize() after the batch verdict (writes or discards).
    """

    def __init__(self, record_dir: Path, num_envs: int, *, write: str = "all"):
        if write not in ("all", "success"):
            raise ValueError(write)
        self.root = Path(record_dir)
        self.raw = self.root / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "episodes.jsonl"
        self.write_policy = write
        self.n = num_envs
        self.ids: list[str | None] = [None] * num_envs
        self.staging: list[Path | None] = [None] * num_envs
        self.encoders: list[dict[str, EncoderStream]] = [{} for _ in range(num_envs)]
        self.rows: list[dict[str, list]] = [{} for _ in range(num_envs)]
        self.static: list[dict] = [{} for _ in range(num_envs)]
        self.started_at: list[float] = [0.0] * num_envs
        self.timing = {"capture_s": 0.0, "finalize_s": 0.0}

    def start(self, i: int, static: dict) -> str:
        eid = uuid7()
        self.ids[i] = eid
        stage = self.raw / f".episode_{eid}.partial"
        stage.mkdir(parents=True)
        self.staging[i] = stage
        self.encoders[i] = {cam: EncoderStream(stage / VIDEO_NAME.format(camera=cam)) for cam in CAMERAS}
        self.static[i] = static
        self.started_at[i] = time.time()
        return eid

    def capture(self, i: int, frames: dict[str, np.ndarray], row: dict[str, np.ndarray]) -> None:
        for cam in CAMERAS:
            self.encoders[i][cam].write(frames[cam])
        rows = self.rows[i]
        for key, value in row.items():
            rows.setdefault(key, []).append(value)

    def set_last(self, i: int, key: str, value) -> None:
        self.rows[i][key][-1] = value

    def frames(self, i: int) -> int:
        return self.encoders[i]["top_camera"].frames if self.encoders[i] else 0

    def finish(self, i: int) -> None:
        for enc in self.encoders[i].values():
            enc.finish()

    def finalize(self, i: int, meta: dict, kept: bool) -> dict:
        """Write (or discard) env i's episode; append its index line; return the line."""
        started = time.perf_counter()
        stage, eid = self.staging[i], self.ids[i]
        for enc in self.encoders[i].values():
            enc.wait()
        T = self.frames(i)
        arrays = {k: np.stack(v) for k, v in self.rows[i].items()}
        for key, value in arrays.items():
            if len(value) != T:
                raise RuntimeError(f"env {i}: {key} has {len(value)} rows, {T} frames")
        written = self.write_policy == "all" or kept
        line = {"episode": f"episode_{eid}", "written": written, "kept": kept, "frames": T, **meta["index"]}
        if written:
            videos = {}
            for cam in CAMERAS:
                info = video_packets(stage / VIDEO_NAME.format(camera=cam))
                if int(info["nb_read_packets"]) != T or (info["width"], info["height"]) != (WIDTH, HEIGHT):
                    raise RuntimeError(f"env {i} {cam}: video {info} does not match T={T}")
                videos[cam] = info
            np.savez_compressed(stage / "sim_state.npz", **arrays, **self.static[i])
            full = dict(meta["metadata"])
            full["num_frames"] = T
            full["duration"] = T / FPS
            full["start_time_unix"] = self.started_at[i]
            full["sim"] = dict(full["sim"], kept=kept, videos=videos, sim_state_doc=SIM_STATE_DOC)
            (stage / "raw_metadata.json").write_text(json.dumps(sanitize(full), indent=1, default=_native) + "\n")
            final = self.raw / f"episode_{eid}"
            stage.rename(final)
            line["raw_dir"] = str(final.relative_to(self.root))
        else:
            shutil.rmtree(stage, ignore_errors=True)
        with open(self.index, "a") as fh:
            fh.write(json.dumps(sanitize(line), default=_native) + "\n")
        self.rows[i] = {}
        self.timing["finalize_s"] += time.perf_counter() - started
        return line

    def abort(self) -> None:
        for i in range(self.n):
            for enc in self.encoders[i].values():
                enc.kill()
            if self.staging[i] is not None and self.staging[i].exists():
                shutil.rmtree(self.staging[i], ignore_errors=True)


def _native(item):
    if hasattr(item, "tolist"):
        return item.tolist()
    if hasattr(item, "item"):
        return item.item()
    if isinstance(item, Path):
        return str(item)
    raise TypeError(f"cannot serialize {type(item).__name__}")
