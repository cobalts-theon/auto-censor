"""Helper xử lý media cho Desktop GUI: chuyển đổi QImage, chụp ảnh và ghi video MP4."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from PySide6.QtGui import QImage


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """Chuyển đổi khung hình BGR numpy sang QImage RGB888 độc lập bộ nhớ."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


def save_snapshot(frame: np.ndarray, outputs_dir: Path) -> Path:
    """Lưu khung hình hiện tại dưới dạng PNG vào thư mục outputs/snapshots/."""
    snapshots_dir = outputs_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = snapshots_dir / f"snapshot_{ts}.png"
    cv2.imwrite(str(snap_path), frame)
    return snap_path


class VideoRecorder:
    """Quản lý vòng đời ghi video MP4 trực tiếp từ luồng preview."""

    def __init__(self) -> None:
        self._writer: cv2.VideoWriter | None = None
        self.path: Path | None = None
        self.frames: int = 0
        self.start_time: float = 0.0

    @property
    def is_recording(self) -> bool:
        """Kiểm tra bộ ghi có đang hoạt động hay không."""
        return self._writer is not None

    @property
    def elapsed_seconds(self) -> float:
        """Thời lượng đã ghi tính bằng giây."""
        return perf_counter() - self.start_time if self.is_recording else 0.0

    def start(self, outputs_dir: Path, frame_shape: tuple[int, ...], fps: float) -> Path:
        """Khởi tạo tệp MP4 mới trong outputs/recordings/ và bắt đầu ghi."""
        recordings_dir = outputs_dir / "recordings"
        recordings_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = recordings_dir / f"record_{ts}.mp4"
        h, w = frame_shape[:2]
        rec_fps = max(15.0, fps) if fps > 5.0 else 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.path), fourcc, rec_fps, (w, h))
        self.frames = 0
        self.start_time = perf_counter()
        return self.path

    def write(self, frame: np.ndarray) -> bool:
        """Ghi thêm một khung hình nếu đang trong phiên ghi."""
        if self._writer is None:
            return False
        self._writer.write(frame)
        self.frames += 1
        return True

    def stop(self) -> tuple[Path | None, int, float]:
        """Kết thúc phiên ghi, giải phóng writer và trả về (đường_dẫn, số_frame, thời_lượng)."""
        dur = self.elapsed_seconds
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return self.path, self.frames, dur
