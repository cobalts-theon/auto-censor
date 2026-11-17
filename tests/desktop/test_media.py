"""Kiểm thử helper xử lý media (QImage, snapshot, ghi video MP4) cho Desktop GUI."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage

from privacy_vision.desktop.media import VideoRecorder, bgr_to_qimage, save_snapshot


def test_bgr_to_qimage_returns_independent_rgb_image():
    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 200)  # BGR -> RGB(200, 20, 10)

    qimg = bgr_to_qimage(frame)
    frame.fill(0)  # Đảm bảo QImage không trỏ chung vùng nhớ với numpy array

    assert isinstance(qimg, QImage)
    assert qimg.width() == 16
    assert qimg.height() == 12
    assert qimg.pixelColor(0, 0).red() == 200
    assert qimg.pixelColor(0, 0).green() == 20
    assert qimg.pixelColor(0, 0).blue() == 10


def test_save_snapshot_writes_png_in_snapshots_dir(tmp_path):
    frame = np.full((24, 32, 3), 128, dtype=np.uint8)
    snap_path = save_snapshot(frame, tmp_path)

    assert snap_path.parent == tmp_path / "snapshots"
    assert snap_path.suffix == ".png"
    assert snap_path.is_file()
    assert snap_path.stat().st_size > 0


def test_video_recorder_lifecycle(tmp_path):
    recorder = VideoRecorder()
    assert not recorder.is_recording

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    out_path = recorder.start(tmp_path, frame.shape, fps=20.0)
    assert recorder.is_recording
    assert out_path.parent == tmp_path / "recordings"

    assert recorder.write(frame) is True
    assert recorder.write(frame) is True

    saved_path, frames, duration = recorder.stop()
    assert not recorder.is_recording
    assert saved_path == out_path
    assert frames == 2
    assert duration >= 0.0
    assert out_path.is_file()
