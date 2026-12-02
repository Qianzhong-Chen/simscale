import subprocess

import cv2
import numpy as np
import pytest

from rsl_rl.utils.video import make_browser_video, probe_video


def record_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
    assert writer.isOpened()
    for index in range(6):
        frame = np.full((48, 64, 3), (index * 20, 80, 160), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_h264_output_has_all_frames_and_faststart(tmp_path):
    source, output = tmp_path/'.capture.mp4', tmp_path/'video.mp4'
    record_video(source)
    make_browser_video(source, output)
    info = probe_video(output)
    assert info['codec_name'] == 'h264' and info['pix_fmt'] == 'yuv420p'
    assert int(info['nb_read_frames']) == 6
    data = output.read_bytes()
    assert data.index(b'moov') < data.index(b'mdat')
    capture = cv2.VideoCapture(str(output))
    try:
        ok, frame = capture.read()
        assert ok and frame.shape == (48, 64, 3)
        np.testing.assert_allclose(frame.mean((0, 1)), [0, 80, 160], atol=12)
    finally:
        capture.release()
    assert source.exists()  # original is preserved until caller accepts the result


def test_failed_repair_preserves_original(tmp_path, monkeypatch):
    source = tmp_path/'video.mp4'
    record_video(source)
    original = source.read_bytes()
    real_run = subprocess.run
    def fail_encoder(command, **kwargs):
        if command[0] == 'ffmpeg':
            raise subprocess.CalledProcessError(1, command)
        return real_run(command, **kwargs)
    monkeypatch.setattr(subprocess, 'run', fail_encoder)
    with pytest.raises(subprocess.CalledProcessError):
        make_browser_video(source)
    assert source.read_bytes() == original
    assert not source.with_name('video.h264.tmp.mp4').exists()
