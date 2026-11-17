"""Giao diện đồ họa máy tính (Desktop GUI) PySide6 cho PrivacyVision.

Điều khiển thời gian thực hệ thống che mờ camera/video với khả năng tùy chỉnh linh hoạt:
- Đối tượng bảo vệ: khuôn mặt, biển số xe, căn cước công dân, tài liệu và thẻ.
- Hiệu ứng che: pixelate, blur, blackout.
- Tính năng mở rộng: chụp ảnh snapshot, ghi video mp4, phát webcam ảo (Virtual Camera),
  xử lý ảnh và video ngoại tuyến.
"""
from datetime import datetime
from pathlib import Path
import threading
from time import perf_counter
import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer, QUrl, QSize
from PySide6.QtGui import QPixmap, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox,
    QFileDialog, QGroupBox, QFrame, QSlider, QGridLayout
)

from privacy_vision.config import PipelineConfig, DetectorConfig, MODEL_FILES
from .session import PreviewBuffer, run_session
from .camera import CameraOptions, open_camera
from .media import VideoRecorder, bgr_to_qimage, save_snapshot
from privacy_vision.virtualcam import check_virtual_cam_support, VirtualCamBroadcaster

# Tái xuất khẩu (re-export) từ các module con để đảm bảo tương thích ngược
from .theme import get_icon, DARK_STYLESHEET
from .workers import WebcamWorker, VideoFileWorker


def _v_separator() -> QFrame:
    sep = QFrame()
    sep.setFrameShape(QFrame.Shape.VLine)
    sep.setStyleSheet('color: #3f3f46; max-height: 24px;')
    return sep


def _make_button(text: str, icon_name: str, enabled: bool = True) -> QPushButton:
    btn = QPushButton(text)
    btn.setIcon(get_icon(icon_name))
    btn.setIconSize(QSize(18, 18))
    btn.setEnabled(enabled)
    return btn


class WebcamWindow(QMainWindow):
    """Cửa sổ chính của ứng dụng PrivacyVision Desktop."""

    def __init__(self, models_dir, default_camera=None):
        super().__init__()
        self.models_dir = Path(models_dir)
        self.worker = None
        self.video_file_worker = None
        self.closing = False
        self.last_preview_at = 0.0
        self.gui_frames = 0
        self.gui_tick = perf_counter()
        self.gui_fps = 0.0
        self.document_checkpoint = None
        self.buffer = PreviewBuffer()
        self.last_frame = None
        self.recorder = VideoRecorder()
        self._pipeline_lock = threading.Lock()
        self._cached_pipeline_key = None
        self._cached_pipeline = None
        self._prewarm_stop = threading.Event()

        self.vcam_support = check_virtual_cam_support()
        self.vcam_broadcaster = VirtualCamBroadcaster(
            device=self.vcam_support.get('device'),
            enabled=False,
        )

        self.setWindowTitle('PrivacyVision — Hệ thống che mờ bảo vệ dữ liệu nhạy cảm')
        self.resize(1200, 800)
        self.setStyleSheet(DARK_STYLESHEET)

        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        top_split = QHBoxLayout()
        top_split.setSpacing(12)
        top_split.addWidget(self._build_preview_panel(), 3)
        top_split.addWidget(self._build_settings_panel(), 2)
        main_layout.addLayout(top_split, 1)
        main_layout.addWidget(self._build_bottom_deck(default_camera))

        self._build_hidden_compat_controls()
        self._init_document_checkpoint()
        self._connect_signals()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(10)
        self._start_prewarm()

    @staticmethod
    def _pipeline_key(config: PipelineConfig):
        doc = config.document_detector_config
        return (
            config.device,
            tuple((d.source, str(d.checkpoint), d.imgsz, d.classes) for d in config.detectors),
            (str(doc.checkpoint), doc.imgsz, doc.classes) if doc else None,
        )

    def _get_or_create_pipeline(self, config: PipelineConfig):
        """Tái sử dụng PrivacyPipeline đã nạp & warmup nếu cùng bộ model/device."""
        from privacy_vision.pipeline import PrivacyPipeline
        key = self._pipeline_key(config)
        with self._pipeline_lock:
            if self._cached_pipeline is not None and self._cached_pipeline_key == key:
                self._cached_pipeline.config = config
                return self._cached_pipeline
            pipeline = PrivacyPipeline(config)
            if getattr(pipeline, 'device', 'cpu') != 'cpu':
                pipeline.process(np.zeros((360, 640, 3), dtype=np.uint8))
            self._cached_pipeline = pipeline
            self._cached_pipeline_key = key
            return pipeline

    def _start_prewarm(self):
        """Nạp và warmup model AI ngầm ngay khi mở app để bấm Bắt đầu là chạy ngay."""
        if not (self.models_dir / MODEL_FILES['face']).is_file():
            return
        try:
            cfg = self.create_pipeline_config()
        except (ValueError, OSError):
            return

        def _warm():
            if not self._prewarm_stop.is_set():
                try:
                    self._get_or_create_pipeline(cfg)
                except Exception:
                    pass

        threading.Thread(target=_warm, name='pv-prewarm', daemon=True).start()

    @property
    def is_recording(self) -> bool:
        return self.recorder.is_recording

    def _build_preview_panel(self) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.preview = QLabel('Chưa bật camera hoặc chưa tải tệp')
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(540, 380)
        self.preview.setStyleSheet(
            'background-color: #09090b; color: #a1a1aa; border: 2px solid #27272a; '
            'border-radius: 8px; font-size: 14px; font-weight: 500;'
        )
        layout.addWidget(self.preview, 1)
        return box

    def _build_settings_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # 1. Đối tượng Nhận diện
        grp_det = QGroupBox('Đối tượng Nhận diện')
        det_layout = QVBoxLayout(grp_det)
        det_layout.setSpacing(5)
        self.checks = {}
        for key, label, visible in (
            ('face', 'Khuôn mặt (Face)', True),
            ('plate', 'Biển số xe (Plate)', True),
            ('document', 'Giấy tờ và Thẻ (CCCD, ATM, Bằng lái)', True),
            ('card', 'Thẻ ATM / Card', False),
            ('cccd', 'CCCD', False),
        ):
            chk = QCheckBox(label)
            chk.setChecked(True)
            if visible:
                det_layout.addWidget(chk)
            else:
                chk.hide()
            self.checks[key] = chk
        self.check_face = self.checks['face']
        self.check_plate = self.checks['plate']
        self.check_doc = self.checks['document']
        self.check_card = self.checks['card']
        self.check_cccd = self.checks['cccd']

        row_conf = QHBoxLayout()
        row_conf.addWidget(QLabel('Độ nhạy AI (Conf):'))
        self.document_confidence = QDoubleSpinBox()
        self.document_confidence.setRange(0.05, 0.95)
        self.document_confidence.setSingleStep(0.05)
        self.document_confidence.setValue(0.20)
        self.document_confidence.setToolTip('Số thấp bắt nhạy hơn; số cao tăng độ chuẩn xác')
        row_conf.addWidget(self.document_confidence)
        det_layout.addLayout(row_conf)
        layout.addWidget(grp_det)

        # 2. Hiệu ứng Che
        grp_eff = QGroupBox('Hiệu ứng Che')
        eff_layout = QVBoxLayout(grp_eff)
        eff_layout.setSpacing(6)
        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel('Kiểu che:'))
        self.mode = QComboBox()
        self.mode.addItems(['pixelate', 'black', 'blur'])
        self.mode.setToolTip('pixelate: hạt vuông | blur: làm mờ | black: che đen')
        row_mode.addWidget(self.mode)
        eff_layout.addLayout(row_mode)

        self.row_pixel_widget = QWidget()
        row_pixel = QHBoxLayout(self.row_pixel_widget)
        row_pixel.setContentsMargins(0, 0, 0, 0)
        row_pixel.addWidget(QLabel('Độ to hạt che:'))
        self.pixel_size = QSpinBox()
        self.pixel_size.setRange(10, 64)
        self.pixel_size.setSingleStep(4)
        self.pixel_size.setValue(16)
        self.pixel_size.setSuffix(' px')
        self.pixel_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.pixel_size_slider.setRange(10, 64)
        self.pixel_size_slider.setSingleStep(4)
        self.pixel_size_slider.setValue(16)
        self.pixel_size_slider.setToolTip('Kéo thanh trượt để phóng to hoặc thu nhỏ hạt pixel')
        self.pixel_size_slider.valueChanged.connect(self.pixel_size.setValue)
        self.pixel_size.valueChanged.connect(self.pixel_size_slider.setValue)
        row_pixel.addWidget(self.pixel_size)
        row_pixel.addWidget(self.pixel_size_slider)
        eff_layout.addWidget(self.row_pixel_widget)
        layout.addWidget(grp_eff)

        # 3. Hiển thị
        grp_frame = QGroupBox('Hiển thị')
        frame_layout = QVBoxLayout(grp_frame)
        frame_layout.setSpacing(6)
        self.show_boxes_check = QCheckBox('Hiển thị khung và nhãn nhận diện (AI Boxes)')
        self.show_boxes_check.setToolTip('Vẽ khung chữ nhật và tên nhãn AI trực tiếp lên màn hình')
        frame_layout.addWidget(self.show_boxes_check)
        layout.addWidget(grp_frame)

        # 4. Bảng Thống kê
        grp_stats = QGroupBox('Bảng Thống kê Đối tượng Đang phát hiện')
        stats_layout = QVBoxLayout(grp_stats)
        table_frame = QFrame()
        table_frame.setStyleSheet('background-color: #121214; border: 1px solid #27272a; border-radius: 6px;')
        grid = QGridLayout(table_frame)
        grid.setContentsMargins(8, 6, 8, 6)
        grid.setSpacing(6)
        for row, (attr, title, color) in enumerate((
            ('tbl_face', 'Khuôn mặt:', '#f4f4f5'),
            ('tbl_plate', 'Biển số xe:', '#f4f4f5'),
            ('tbl_doc', 'Giấy tờ & Thẻ:', '#f4f4f5'),
            ('tbl_total', 'Tổng số vùng che:', '#22c55e'),
        )):
            grid.addWidget(QLabel(title), row, 0)
            val = QLabel('0')
            val.setAlignment(Qt.AlignmentFlag.AlignRight)
            val.setStyleSheet(f'font-weight: bold; color: {color};')
            grid.addWidget(val, row, 1)
            setattr(self, attr, val)
        stats_layout.addWidget(table_frame)
        layout.addWidget(grp_stats)
        layout.addStretch()
        return panel

    def _build_hidden_compat_controls(self):
        """Khởi tạo các điều khiển ẩn để giữ tương thích hoàn toàn với bộ test."""
        self.document_mode = QComboBox()
        self.document_mode.addItems(['Fields only', 'Full document'])
        self.document_mode.setCurrentIndex(1)
        self.document_mode.hide()

        self.whole_documents = QCheckBox('Che vùng giấy từ cụm field')
        self.whole_documents.setChecked(True)
        self.whole_documents.hide()
        self.document_mode.currentIndexChanged.connect(lambda i: self.whole_documents.setChecked(i == 1))

        self.strategy = QComboBox()
        self.strategy.addItems(['heuristic', 'detector', 'hybrid'])
        for i in (1, 2):
            self.strategy.model().item(i).setEnabled(False)
        self.strategy.hide()

        self.checkpoint_button = QPushButton('Chọn model (.pt)...')
        self.checkpoint_button.clicked.connect(self.select_document_checkpoint)
        self.checkpoint_button.hide()

        self.inference_size = QComboBox()
        self.inference_size.addItems(['640', '800', '960'])
        self.inference_size.setCurrentText('800')
        self.inference_size.hide()

        self.rotate = QCheckBox('Quét xoay thẻ')
        self.rotate.hide()
        self.strict = QCheckBox('Bảo mật tuyệt đối')
        self.strict.hide()

    def _init_document_checkpoint(self):
        doc_checkpoint = self.models_dir / 'document_best.pt'
        if doc_checkpoint.is_file():
            self.document_checkpoint = doc_checkpoint
            for i in (1, 2):
                self.strategy.model().item(i).setEnabled(True)
            self.strategy.setCurrentText('detector')
            self.checkpoint_button.setText(f'Model giấy tờ: {doc_checkpoint.name}')
            self.checks['card'].setChecked(False)
            self.checks['cccd'].setChecked(False)

    def _build_bottom_deck(self, default_camera) -> QGroupBox:
        deck = QGroupBox('Điều khiển Chức năng và Camera')
        layout = QVBoxLayout(deck)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        btn_bar = QHBoxLayout()
        btn_bar.setSpacing(8)
        self.start_button = _make_button('Bắt đầu', 'start', True)
        self.stop_button = _make_button('Dừng', 'stop', False)
        self.snapshot_button = _make_button('Chụp ảnh', 'camera', False)
        self.record_button = _make_button('Ghi video', 'record', False)
        self.open_output_button = _make_button('Mở thư mục kết quả', 'folder', True)
        self.btn_process_image = _make_button('Che ảnh', 'image', True)
        self.btn_process_video = _make_button('Che video', 'video', True)

        for w in (self.start_button, self.stop_button, self.snapshot_button, self.record_button,
                  _v_separator(), self.open_output_button, self.btn_process_image, self.btn_process_video):
            btn_bar.addWidget(w)
        layout.addLayout(btn_bar)

        cam_bar = QHBoxLayout()
        cam_bar.setSpacing(10)
        cam_bar.addWidget(QLabel('Cổng Camera:'))
        self.camera = QSpinBox()
        self.camera.setRange(0, 20)
        if default_camera is not None:
            self.camera.setValue(default_camera)
        elif Path('/dev/video1').exists():
            self.camera.setValue(1)
        cam_bar.addWidget(self.camera)

        cam_bar.addWidget(QLabel('Độ phân giải:'))
        self.resolution = QComboBox()
        self.resolution.addItems(['1280x720', '960x540', '640x480', '640x360'])
        self.resolution.setCurrentText('1280x720')
        cam_bar.addWidget(self.resolution)

        cam_bar.addWidget(QLabel('FPS:'))
        self.camera_fps = QSpinBox()
        self.camera_fps.setRange(5, 120)
        self.camera_fps.setValue(30)
        cam_bar.addWidget(self.camera_fps)

        cam_bar.addWidget(QLabel('Thiết bị:'))
        self.device = QComboBox()
        self.device.addItems(['auto', 'cpu', '0'])
        cam_bar.addWidget(self.device)
        cam_bar.addWidget(_v_separator())

        self.virtual_cam_check = QCheckBox('Virtual Camera (Meet/Zoom)')
        self.virtual_cam_check.setToolTip('Phát luồng video đã che mờ vào webcam ảo để gọi Google Meet, Zoom, Teams')
        cam_bar.addWidget(self.virtual_cam_check)
        self.vcam_badge = QLabel('VCam: Tắt')
        self.vcam_badge.setStyleSheet('color: #a1a1aa; font-size: 11px;')
        cam_bar.addWidget(self.vcam_badge)
        cam_bar.addStretch()
        layout.addLayout(cam_bar)

        self.manual_exposure = QCheckBox('Manual Exposure')
        self.manual_exposure.hide()
        self.exposure = QSpinBox()
        self.exposure.setRange(1, 10000)
        self.exposure.setValue(160)
        self.exposure.hide()

        status_bar = QHBoxLayout()
        status_bar.setSpacing(10)
        self.status = QLabel('Đang chờ')
        self.status.setStyleSheet('color: #f4f4f5; font-weight: 600; min-width: 200px;')
        self.metrics = QLabel('FPS: — | Xử lý: — | Thiết bị: —')
        self.metrics.setStyleSheet(
            'background-color: #121214; border: 1px solid #27272a; border-radius: 4px; '
            'padding: 4px 8px; color: #a1a1aa; font-family: monospace; font-size: 11px;'
        )
        status_bar.addWidget(self.status, 1)
        status_bar.addWidget(self.metrics, 2)
        layout.addLayout(status_bar)
        return deck

    def _connect_signals(self):
        self.start_button.clicked.connect(self.start_session)
        self.stop_button.clicked.connect(self.stop_session)
        self.snapshot_button.clicked.connect(self.take_snapshot)
        self.record_button.clicked.connect(self.toggle_recording)
        self.btn_process_image.clicked.connect(self.process_image_file)
        self.btn_process_video.clicked.connect(self.process_video_file)
        self.open_output_button.clicked.connect(self.open_output_folder)

        self.resolution.currentIndexChanged.connect(self.on_resolution_changed)
        self.mode.currentTextChanged.connect(self.on_mode_changed)

        for sig in (self.pixel_size.valueChanged, self.document_confidence.valueChanged,
                    self.check_face.stateChanged, self.check_plate.stateChanged, self.check_doc.stateChanged):
            sig.connect(self.apply_live_settings)
        self.virtual_cam_check.toggled.connect(self.on_virtual_cam_toggled)

    def _set_preview_frame(self, frame: np.ndarray):
        pixmap = QPixmap.fromImage(bgr_to_qimage(frame))
        self.preview.setPixmap(
            pixmap.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
        )

    def _build_detector_configs(self, conf: float, imgsz: int) -> tuple[list[DetectorConfig], DetectorConfig | None, bool]:
        has_doc = (
            self.checks.get('document', QCheckBox()).isChecked()
            and self.document_checkpoint is not None
            and self.document_checkpoint.is_file()
        )
        selected = [
            s for s, c in self.checks.items()
            if s in MODEL_FILES and c.isChecked() and not (has_doc and s in ('card', 'cccd'))
        ]
        detectors = [
            DetectorConfig(
                s, self.models_dir / MODEL_FILES[s],
                0.65 if s == 'face' else conf if s in ('card', 'cccd') else 0.25,
                imgsz if s in ('card', 'cccd') else 640,
            )
            for s in selected
        ]
        doc_cfg = (
            DetectorConfig('document', self.document_checkpoint, confidence=conf, imgsz=imgsz)
            if has_doc else None
        )
        return detectors, doc_cfg, has_doc

    def on_virtual_cam_toggled(self, checked: bool):
        if checked and not self.vcam_support.get('available', False):
            self.status.setText('Chưa có webcam ảo (v4l2loopback). Chạy lệnh: sudo modprobe v4l2loopback')
            self.virtual_cam_check.setChecked(False)
            return
        self.vcam_broadcaster.enabled = checked
        if checked:
            dev = self.vcam_broadcaster.device_name
            self.vcam_badge.setText(f'VCam: {dev}')
            self.vcam_badge.setStyleSheet('color: #22c55e; font-size: 11px; font-weight: bold;')
            self.status.setText(f'Đã bật Virtual Camera ({dev}) — Sẵn sàng cho Meet/Zoom!')
        else:
            self.vcam_badge.setText('VCam: Tắt')
            self.vcam_badge.setStyleSheet('color: #a1a1aa; font-size: 11px;')
            self.status.setText('Đã tắt Virtual Camera.')

    def on_mode_changed(self, mode_text):
        is_pixel = mode_text == 'pixelate'
        self.row_pixel_widget.setVisible(is_pixel)
        self.apply_live_settings()

    def on_resolution_changed(self):
        if self.worker is not None and not self.worker.isInterruptionRequested():
            self.status.setText(f'Đang đổi độ phân giải sang {self.resolution.currentText()}...')
            self.stop_session()
            QTimer.singleShot(250, self.start_session)

    def apply_live_settings(self):
        if self.worker is None or not getattr(self.worker, 'config', None):
            return
        cfg = self.worker.config
        cfg.mode = self.mode.currentText()
        cfg.pixel_size = self.pixel_size.value()
        cfg.whole_documents = self.document_mode.currentIndex() == 1
        detectors, doc_cfg, has_doc = self._build_detector_configs(
            self.document_confidence.value(), int(self.inference_size.currentText())
        )
        cfg.detectors = detectors
        cfg.document_detector_config = doc_cfg
        cfg.document_detection_strategy = 'detector' if has_doc else self.strategy.currentText()

    def editable(self, enabled):
        for w in (self.device, self.camera, self.camera_fps, self.manual_exposure,
                  self.exposure, self.start_button, self.checkpoint_button,
                  self.btn_process_image, self.btn_process_video):
            w.setEnabled(enabled)
        for w in (*self.checks.values(), self.mode, self.pixel_size, self.pixel_size_slider,
                  self.document_confidence, self.resolution,
                  self.show_boxes_check, self.virtual_cam_check):
            w.setEnabled(True)
        for btn in (self.stop_button, self.snapshot_button, self.record_button):
            btn.setEnabled(not enabled)

    def select_document_checkpoint(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Chọn mô hình giấy tờ', str(self.models_dir), 'YOLO (*.pt)')
        if path:
            self.document_checkpoint = Path(path)
            for i in (1, 2):
                self.strategy.model().item(i).setEnabled(True)
            self.strategy.setCurrentText('detector')
            self.checkpoint_button.setText(f'Model giấy tờ: {self.document_checkpoint.name}')
            self.apply_live_settings()

    def open_output_folder(self):
        outputs_dir = self.models_dir.parent / 'outputs'
        outputs_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(outputs_dir.resolve())))
        self.status.setText(f'Đã mở thư mục kết quả ({outputs_dir.name}/)')

    def take_snapshot(self):
        if self.last_frame is None:
            self.status.setText('Chưa có khung hình để chụp ảnh.')
            return
        snap_path = save_snapshot(self.last_frame, self.models_dir.parent / 'outputs')
        self.status.setText(f'Đã chụp và lưu ảnh: {snap_path.name}')

    def toggle_recording(self):
        if not self.recorder.is_recording:
            if self.last_frame is None:
                self.status.setText('Chưa có khung hình để ghi video.')
                return
            self.recorder.start(self.models_dir.parent / 'outputs', self.last_frame.shape, self.gui_fps)
            self.record_button.setIcon(get_icon('stop'))
            self.record_button.setText('Dừng ghi (00:00)')
            self.status.setText('Đang ghi video...')
        else:
            path, frames, dur = self.recorder.stop()
            self.record_button.setIcon(get_icon('record'))
            self.record_button.setText('Ghi video')
            if path is not None:
                self.status.setText(f'Đã lưu video: {path.name} ({frames}f, {dur:.1f}s)')

    def create_pipeline_config(self):
        detectors, doc_cfg, has_doc = self._build_detector_configs(
            self.document_confidence.value(), int(self.inference_size.currentText())
        )
        if not detectors and not has_doc:
            self.status.setText('Cần bật ít nhất một detector.')
            raise ValueError('Cần bật ít nhất một detector.')
        return PipelineConfig(
            detectors=detectors,
            device=self.device.currentText(),
            mode=self.mode.currentText(),
            document_rotations=(0, 90) if self.rotate.isChecked() else (0,),
            whole_documents=self.whole_documents.isChecked(),
            document_detection_strategy='detector' if has_doc else self.strategy.currentText(),
            strict_privacy_mode=self.strict.isChecked(),
            document_detector_config=doc_cfg,
            pixel_size=self.pixel_size.value(),
        )

    def start_session(self):
        if self.worker is not None or self.video_file_worker is not None:
            return
        if not any(c.isChecked() for c in self.checks.values()):
            self.status.setText('Cần bật ít nhất một detector.')
            return
        try:
            config = self.create_pipeline_config()
        except (ValueError, OSError):
            self.preview.clear()
            self.status.setText('Cần bật ít nhất một detector.')
            return

        self.last_preview_at = 0.0
        self.gui_frames, self.gui_tick, self.gui_fps = 0, perf_counter(), 0.0
        self.preview.clear()
        self.metrics.setText('FPS: — | Xử lý: — | Thiết bị: —')
        self.buffer.clear('Đang khởi động')
        self.editable(False)

        w, h = map(int, self.resolution.currentText().split('x'))
        self.vcam_broadcaster.enabled = self.virtual_cam_check.isChecked()
        self.worker = WebcamWorker(
            config, self.camera.value(), self.buffer, self,
            CameraOptions(self.camera_fps.value(), self.manual_exposure.isChecked(), self.exposure.value(), width=w, height=h),
            vcam_broadcaster=self.vcam_broadcaster,
            pipeline_factory=self._get_or_create_pipeline,
        )
        self.worker.finished.connect(self.session_finished)
        self.worker.start()

    def stop_session(self):
        if self.video_file_worker is not None and self.video_file_worker.isRunning():
            self.video_file_worker.requestInterruption()
            self.status.setText('Đang dừng xử lý file video...')
            return
        if self.recorder.is_recording:
            self.toggle_recording()
        if self.vcam_broadcaster is not None:
            self.vcam_broadcaster.stop()
        if self.worker:
            self.worker.requestInterruption()
        self.preview.clear()
        self.buffer.clear('Đang dừng')
        for btn in (self.stop_button, self.snapshot_button, self.record_button):
            btn.setEnabled(False)

    def session_finished(self):
        self.refresh()
        self.preview.clear()
        self.worker.deleteLater()
        self.worker = None
        self.editable(True)
        if self.closing:
            self.close()

    def process_image_file(self):
        if self.worker is not None or self.video_file_worker is not None:
            self.status.setText('Vui lòng dừng camera trước khi xử lý file ảnh.')
            return
        if not any(c.isChecked() for c in self.checks.values()):
            self.status.setText('Cần bật ít nhất một detector.')
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Chọn hình ảnh cần che', str(Path.home()), 'Hình ảnh (*.png *.jpg *.jpeg *.webp *.bmp)'
        )
        if not file_path:
            return
        img = cv2.imread(file_path)
        if img is None:
            self.status.setText(f'Không thể đọc file ảnh: {Path(file_path).name}')
            return

        try:
            from privacy_vision.pipeline import PrivacyPipeline
            t0 = perf_counter()
            result = PrivacyPipeline(self.create_pipeline_config()).process(img)
            elapsed_ms = (perf_counter() - t0) * 1000.0

            out_dir = self.models_dir.parent / 'outputs' / 'images'
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f'{Path(file_path).stem}_redacted_{datetime.now():%Y%m%d_%H%M%S}.png'
            cv2.imwrite(str(out_path), result.image)

            self.last_frame = result.image.copy()
            self._set_preview_frame(self.last_frame)

            counts = {}
            for d in result.detections:
                lbl = 'Mặt' if d.source == 'face' else 'Biển số' if d.source == 'plate' else 'Giấy tờ'
                counts[lbl] = counts.get(lbl, 0) + 1
            counts_str = ' | '.join(f'{k}: {v}' for k, v in counts.items()) or 'Không có đối tượng cần che'
            h, w = result.image.shape[:2]
            self.status.setText(f'Đã che và lưu ảnh: {out_path.name}')
            self.metrics.setText(
                f'File ảnh: {Path(file_path).name} ({w}x{h}) | Thời gian AI: {elapsed_ms:.1f} ms\n'
                f'Phát hiện: {counts_str}\nĐã lưu: {out_path}'
            )
        except Exception as e:
            self.status.setText(f'Lỗi khi xử lý ảnh: {e}')

    def process_video_file(self):
        if self.worker is not None or self.video_file_worker is not None:
            self.status.setText('Vui lòng dừng camera/tiến trình hiện tại trước.')
            return
        if not any(c.isChecked() for c in self.checks.values()):
            self.status.setText('Cần bật ít nhất một detector.')
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Chọn video cần che', str(Path.home()), 'Video (*.mp4 *.avi *.mov *.mkv *.webm)'
        )
        if not file_path:
            return
        try:
            from privacy_vision.pipeline import PrivacyPipeline
            from privacy_vision.processing.tracking import RegionTracker
            out_dir = self.models_dir.parent / 'outputs' / 'videos'
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f'{Path(file_path).stem}_redacted_{datetime.now():%Y%m%d_%H%M%S}.mp4'

            self.editable(False)
            self.stop_button.setEnabled(True)
            self.status.setText(f'Đang che video: {Path(file_path).name}...')
            self.video_file_worker = VideoFileWorker(
                file_path, out_path, PrivacyPipeline(self.create_pipeline_config()), RegionTracker(), self
            )
            self.video_file_worker.progress.connect(self._on_video_file_progress)
            self.video_file_worker.finished_signal.connect(self._on_video_file_finished)
            self.video_file_worker.error_signal.connect(self._on_video_file_error)
            self.video_file_worker.start()
        except Exception as e:
            self.editable(True)
            self.status.setText(f'Lỗi cấu hình xử lý video: {e}')

    def _on_video_file_progress(self, current, total, fps, elapsed, frame):
        pct = (current / total * 100.0) if total > 0 else 0.0
        self.status.setText(f'Đang che video: {current}/{total} frames ({pct:.1f}%) | {fps:.1f} FPS')
        if frame is not None:
            self.last_frame = frame.copy()
            self._set_preview_frame(self.last_frame)

    def _on_video_file_finished(self, report):
        self.video_file_worker = None
        self.editable(True)
        out_name = Path(report['output_path']).name
        self.status.setText(f'Hoàn thành che video! Đã lưu: {out_name}')
        self.metrics.setText(
            f'Xử lý: {report["frames_processed"]} frames ({report["total_time_seconds"]:.1f}s) | '
            f'Tốc độ: {report["processing_fps"]:.1f} FPS\nĐã lưu: {report["output_path"]}'
        )

    def _on_video_file_error(self, err_msg):
        self.video_file_worker = None
        self.editable(True)
        self.status.setText(f'Lỗi khi che video: {err_msg}')

    def refresh(self):
        item, status = self.buffer.take()
        if status != 'Đang xử lý':
            self.status.setText(status)
            self.preview.clear()
            self.metrics.setText('FPS: — | Xử lý: — | Thiết bị: —')
        elif item is not None and self.worker and not self.worker.isInterruptionRequested():
            if item.session_id != self.worker.session_id or perf_counter() - item.published_at > 2:
                self.preview.clear()
                self.status.setText('Đang chờ kết quả mới — preview đã hết hạn')
                return

            self.last_preview_at = item.published_at
            self.gui_frames += 1
            now = perf_counter()
            if now - self.gui_tick >= 1:
                self.gui_fps = self.gui_frames / (now - self.gui_tick)
                self.gui_frames, self.gui_tick = 0, now

            self.status.setText(
                'Strict blackout — ' + ', '.join(item.coverage_reasons) if item.strict_blackout
                else 'Coverage unverified — bảo vệ riêng tư'
            )

            bgr = np.ascontiguousarray(item.image)
            self.last_frame = bgr.copy()
            if self.recorder.write(bgr):
                m, s = divmod(int(self.recorder.elapsed_seconds), 60)
                self.record_button.setText(f'Dừng ghi ({m:02d}:{s:02d})')

            disp_bgr = bgr.copy()
            if self.show_boxes_check.isChecked() and getattr(item, 'detections', None):
                for d in item.detections:
                    if len(d.bbox) == 4:
                        x1, y1, x2, y2 = map(int, d.bbox)
                        color = (0, 255, 0) if d.source == 'face' else (0, 255, 255) if d.source == 'plate' else (255, 200, 0)
                        cv2.rectangle(disp_bgr, (x1, y1), (x2, y2), color, 2)
                        lbl = 'Mặt' if d.source == 'face' else 'Biển số' if d.source == 'plate' else 'Giấy tờ'
                        txt = f'{lbl} {d.confidence:.2f}' if d.confidence is not None else lbl
                        cv2.putText(disp_bgr, txt, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            self._set_preview_frame(disp_bgr)

            faces = item.detection_counts.get('face', 0)
            plates = item.detection_counts.get('plate', 0)
            docs = sum(item.detection_counts.get(k, 0) for k in ('document', 'card', 'cccd'))
            self.tbl_face.setText(str(faces))
            self.tbl_plate.setText(str(plates))
            self.tbl_doc.setText(str(docs))
            self.tbl_total.setText(str(faces + plates + docs))

            parts = [f'{n}: {v}' for n, v in (('Mặt', faces), ('Biển số', plates), ('Giấy tờ', docs)) if v > 0]
            counts_display = ' | '.join(parts) if parts else 'Không có đối tượng cần che'

            if getattr(item, 'vcam_active', False):
                dev_str = getattr(item, 'vcam_device', '') or self.vcam_broadcaster.device_name
                self.vcam_badge.setText(f'VCam: {dev_str} (Live)')
                self.vcam_badge.setStyleSheet('color: #22c55e; font-size: 11px; font-weight: bold;')
            elif not self.virtual_cam_check.isChecked():
                self.vcam_badge.setText('VCam: Tắt')
                self.vcam_badge.setStyleSheet('color: #a1a1aa; font-size: 11px;')

            vcam_active = getattr(item, 'vcam_active', False) or self.vcam_broadcaster.is_active
            vcam_stat = f' | VCam: Live ({getattr(item, "vcam_device", "") or self.vcam_broadcaster.device_name})' if vcam_active else ''
            ai_max_fps = (1000.0 / item.processing_ms) if item.processing_ms > 0 else 0.0
            self.metrics.setText(
                f'Camera: {item.capture_fps:.1f} FPS | Xử lý: {item.fps:.1f} FPS (AI Max: {ai_max_fps:.0f} FPS) | '
                f'Hiển thị: {self.gui_fps:.1f} FPS | Độ trễ: {item.processing_ms:.0f} ms{vcam_stat}\n'
                f'Đang che: {counts_display}'
            )

        if status == 'Đang xử lý' and self.last_preview_at and perf_counter() - self.last_preview_at > 2:
            self.preview.clear()
            self.status.setText('Đang chờ kết quả mới — preview đã hết hạn')

    def closeEvent(self, event):
        self._prewarm_stop.set()
        if self.timer.isActive():
            self.timer.stop()
        if self.recorder.is_recording:
            self.toggle_recording()
        if self.vcam_broadcaster is not None:
            self.vcam_broadcaster.stop()
        if self.video_file_worker is not None and self.video_file_worker.isRunning():
            self.video_file_worker.requestInterruption()
            self.video_file_worker.wait(1000)
        if self.worker is not None:
            self.closing = True
            self.stop_session()
            event.ignore()
        else:
            event.accept()


def main():
    """Điểm khởi chạy ứng dụng PrivacyVision Desktop."""
    import argparse
    parser = argparse.ArgumentParser(description='PrivacyVision PySide6 webcam')
    parser.add_argument('--models-dir', type=Path, default=Path(__file__).resolve().parents[3] / 'models')
    parser.add_argument('--camera', type=int, default=None, help='Chỉ số camera mặc định')
    args = parser.parse_args()
    app = QApplication([])
    window = WebcamWindow(args.models_dir, default_camera=args.camera)
    window.show()
    return app.exec()
