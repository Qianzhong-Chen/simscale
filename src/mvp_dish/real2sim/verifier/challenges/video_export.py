"""Write Isaac camera frames as browser-compatible H.264 MP4."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2


def open_video(path: Path, fps: int, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    raw = path.with_name(path.stem + ".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {raw}")
    return writer, raw


def finish_video(writer: cv2.VideoWriter, raw: Path, final: Path) -> None:
    writer.release()
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final),
    ], check=True)
    raw.unlink()
