"""Finalize evaluation recordings as H.264 MP4s suitable for browser playback.

Adapted from the existing VLA evaluator's make_browser_video helper, without
importing or changing that pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess


def probe_video(path):
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=codec_name,pix_fmt,width,height,nb_read_frames',
        '-of', 'json', str(path),
    ], check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout)['streams']
    if not streams or int(streams[0].get('nb_read_frames', 0)) < 1:
        raise ValueError(f'video has no readable frames: {path}')
    return streams[0]


def make_browser_video(path: Path, destination: Path | None = None):
    """Encode H.264/yuv420p with faststart, verify it, then publish atomically.

    Source recordings remain intact if conversion or decoding fails. Passing
    the same source/destination repairs existing MP4V files in place.
    """
    path = Path(path)
    destination = Path(destination) if destination is not None else path
    source_info = probe_video(path)
    temporary = destination.with_name(destination.stem + '.h264.tmp.mp4')
    try:
        subprocess.run([
            'ffmpeg', '-y', '-v', 'error', '-xerror', '-i', str(path), '-an',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary),
        ], check=True)
        info = probe_video(temporary)
        if (info['codec_name'] != 'h264' or info['pix_fmt'] != 'yuv420p'
                or info['nb_read_frames'] != source_info['nb_read_frames']
                or (info['width'], info['height']) != (source_info['width'], source_info['height'])):
            raise ValueError(f'video conversion changed frames or dimensions: {path}')
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(temporary),
                        '-f', 'null', '-'], check=True)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
