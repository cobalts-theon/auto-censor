"""Tiến trình nền (Worker Threads) cho PrivacyVision Desktop.

Quản lý luồng webcam thời gian thực (WebcamWorker), luồng xử lý ảnh tĩnh (ImageFileWorker)
và luồng xử lý video ngoại tuyến (VideoFileWorker) trong các QThread riêng biệt để đảm bảo
giao diện đồ họa chính không bị giật lag (Zero-freeze UI).
"""
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import sys
import cv2
from PySide6.QtCore import QThread, Signal

from .session import run_session
from .camera import CameraOptions, open_camera


class WebcamWorker(QThread):
    """Tiến trình nền nhận luồng hình ảnh từ camera và thực thi pipeline bảo vệ quyền riêng tư."""

    def __init__(self, config, camera, buffer, parent=None, camera_options=None, vcam_broadcaster=None, pipeline_factory=None):
        """Khởi tạo worker camera."""
        super().__init__(parent)
        self.session_id = uuid4().hex
        self.config = config
        self.camera = camera
        self.buffer = buffer
        self.camera_options = camera_options or CameraOptions()
        self.vcam_broadcaster = vcam_broadcaster
        self.pipeline_factory = pipeline_factory

    def run(self):
        """Thực thi vòng lặp bắt khung hình và suy luận mô hình AI."""
        # Hỗ trợ monkeypatch linh hoạt trên window.run_session (để đảm bảo tương thích với các bài test)
        mod_win = sys.modules.get('privacy_vision.desktop.window')
        session_func = getattr(mod_win, 'run_session', run_session) if mod_win else run_session
        kwargs = {
            'capture_factory': partial(open_camera, options=self.camera_options),
            'session_id': self.session_id,
            'vcam_broadcaster': self.vcam_broadcaster,
        }
        if self.pipeline_factory is not None:
            kwargs['pipeline_factory'] = self.pipeline_factory
        session_func(
            self.config,
            self.camera,
            self.buffer,
            self.isInterruptionRequested,
            **kwargs,
        )


class ImageFileWorker(QThread):
    """Tiến trình nền xử lý che mờ ảnh tĩnh kèm cập nhật tiến trình phần trăm (%)."""

    # Tín hiệu phát tiến độ: (phan_tram, thong_diep_buoc)
    progress = Signal(int, str)
    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, input_path, output_path, config, pipeline_factory=None, parent=None):
        super().__init__(parent)
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.config = config
        self.pipeline_factory = pipeline_factory

    def run(self):
        """Đọc ảnh, chạy pipeline AI, lưu kết quả và phát tiến trình từng giai đoạn."""
        try:
            self.progress.emit(10, 'Đang đọc file ảnh...')
            img = cv2.imread(str(self.input_path))
            if img is None:
                raise ValueError(f'Không thể đọc file ảnh: {self.input_path.name}')

            self.progress.emit(35, 'Đang nạp mô hình AI...')
            if self.pipeline_factory is not None:
                pipeline = self.pipeline_factory(self.config)
            else:
                from privacy_vision.pipeline import PrivacyPipeline
                pipeline = PrivacyPipeline(self.config)

            self.progress.emit(65, 'Đang nhận diện và che đối tượng...')
            t0 = perf_counter()
            result = pipeline.process(img)
            elapsed_ms = (perf_counter() - t0) * 1000.0

            self.progress.emit(90, 'Đang lưu ảnh kết quả...')
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(self.output_path), result.image):
                raise OSError(f'Không thể lưu file ảnh: {self.output_path.name}')

            self.progress.emit(100, 'Hoàn thành xử lý ảnh')
            self.finished_signal.emit({
                'image': result.image.copy(),
                'detections': list(result.detections),
                'elapsed_ms': elapsed_ms,
                'input_path': str(self.input_path),
                'output_path': str(self.output_path),
            })
        except Exception as e:
            self.error_signal.emit(str(e))


class VideoFileWorker(QThread):
    """Tiến trình nền xử lý che mờ từng khung hình của file video ngoại tuyến theo lô."""

    # Tín hiệu phát tiến độ: (frame_hiện_tại, tổng_frame, fps_xử_lý, thời_gian_đã_chạy, frame_mẫu)
    progress = Signal(int, int, float, float, object)
    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, input_path, output_path, pipeline=None, tracker=None, parent=None,
                 config=None, pipeline_factory=None):
        """Khởi tạo worker xử lý file video."""
        super().__init__(parent)
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.pipeline = pipeline
        self.config = config
        self.pipeline_factory = pipeline_factory
        self.tracker = tracker
        self._interrupted = False

    def requestInterruption(self):
        """Yêu cầu dừng sớm tiến trình xử lý video."""
        self._interrupted = True
        super().requestInterruption()

    def run(self):
        """Thực hiện đọc từng khung hình, che mờ thông tin và ghi ra video mới."""
        try:
            from privacy_vision.cli.video import process_video

            pipeline = self.pipeline
            if pipeline is None:
                if self.pipeline_factory is not None:
                    pipeline = self.pipeline_factory(self.config)
                else:
                    from privacy_vision.pipeline import PrivacyPipeline
                    pipeline = PrivacyPipeline(self.config)

            def cb(current, total, fps, elapsed, frame=None):
                if self._interrupted or self.isInterruptionRequested():
                    return False
                self.progress.emit(current, total, fps, elapsed, frame)
                return True

            report = process_video(
                self.input_path,
                self.output_path,
                pipeline,
                tracker=self.tracker,
                progress_callback=cb
            )
            report['interrupted'] = bool(self._interrupted or self.isInterruptionRequested())
            self.finished_signal.emit(report)
        except Exception as e:
            self.error_signal.emit(str(e))
