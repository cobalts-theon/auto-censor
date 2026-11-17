"""Offscreen Qt lifecycle tests; no camera, model, GPU or display required."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import threading
import time
from unittest.mock import Mock
import pytest
pytest.importorskip('PySide6')
from PySide6.QtWidgets import QApplication
from privacy_vision.desktop import window

@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_empty_selection_no_worker(qapp,tmp_path):
    w=window.WebcamWindow(tmp_path)
    for check in w.checks.values(): check.setChecked(False)
    w.start_session()
    assert w.worker is None
    assert 'ít nhất' in w.status.text()
    w.close()


def test_worker_load_does_not_block_gui_and_closes_cooperatively(qapp,tmp_path,monkeypatch):
    entered=threading.Event(); release=threading.Event()
    def session(config,camera,buffer,stopped,**kwargs):
        entered.set()
        release.wait(3)
        buffer.clear('Đã dừng')
    monkeypatch.setattr(window,'run_session',session)
    w=window.WebcamWindow(tmp_path)
    w.start_session()
    assert entered.wait(2)
    qapp.processEvents()
    assert w.worker.isRunning()
    assert not w.start_button.isEnabled()
    w.close()
    assert w.closing
    assert w.worker.isInterruptionRequested()
    release.set()
    deadline=time.monotonic()+3
    while w.worker is not None and time.monotonic()<deadline:
        qapp.processEvents()
        time.sleep(.005)
    assert w.worker is None
    w.close()


def test_error_blanks_previous_preview(qapp,tmp_path):
    import numpy as np
    from privacy_vision.desktop.session import Preview
    w=window.WebcamWindow(tmp_path)
    w.worker=Mock(); w.worker.isInterruptionRequested.return_value=False
    w.worker.session_id='test'
    w.buffer.publish(Preview(np.zeros((5,5,3),np.uint8),2,5,{'total':5},'CPU', published_at=time.perf_counter(), session_id='test'))
    w.refresh()
    assert not w.preview.pixmap().isNull()
    w.buffer.clear('Lỗi AI')
    w.refresh()
    assert w.preview.pixmap().isNull()
    assert w.status.text() == 'Lỗi AI'
    w.worker=None
    w.close()


def test_pipeline_cache_reuses_loaded_pipeline_and_updates_config(qapp, tmp_path, monkeypatch):
    import privacy_vision.pipeline as pmod
    created = []
    class FakePipeline:
        def __init__(self, cfg):
            self.config = cfg
            self.device = 'cpu'
            created.append(self)
    monkeypatch.setattr(pmod, 'PrivacyPipeline', FakePipeline)
    w = window.WebcamWindow(tmp_path)
    cfg1 = w.create_pipeline_config()
    p1 = w._get_or_create_pipeline(cfg1)
    cfg2 = w.create_pipeline_config()
    cfg2.mode = 'blur'
    p2 = w._get_or_create_pipeline(cfg2)
    assert p1 is p2
    assert len(created) == 1
    assert p2.config.mode == 'blur'
    w.close()


def test_document_quality_settings_do_not_upscale_plate(qapp,tmp_path,monkeypatch):
    factory=Mock()
    monkeypatch.setattr(window,'WebcamWorker',factory)
    w=window.WebcamWindow(tmp_path)
    w.inference_size.setCurrentText('960')
    w.document_confidence.setValue(.2)
    w.start_session()
    args=factory.call_args.args
    config=args[0]
    detectors={c.source:c for c in config.detectors}
    assert detectors['card'].imgsz==960 and detectors['cccd'].imgsz==960
    assert detectors['plate'].imgsz==640 and detectors['face'].imgsz==640
    assert detectors['card'].confidence==.2 and detectors['plate'].confidence==.25
    assert args[4].width==1280 and args[4].height==720
    w.worker=None
    w.close()

@pytest.mark.parametrize('session,age',[('previous',0),('current',3)])
def test_stale_or_wrong_session_preview_blocked(qapp,tmp_path,session,age):
    import numpy as np
    from privacy_vision.desktop.session import Preview
    w=window.WebcamWindow(tmp_path)
    w.worker=Mock(session_id='current'); w.worker.isInterruptionRequested.return_value=False
    w.buffer.publish(Preview(np.zeros((5,5,3),np.uint8),1,1,{},'cpu',
                             published_at=time.perf_counter()-age,session_id=session))
    w.refresh()
    assert w.preview.pixmap().isNull()
    w.worker=None; w.close()


def test_new_document_controls_and_defaults(qapp,tmp_path):
    w=window.WebcamWindow(tmp_path)
    assert w.document_mode.currentText()=='Full document'
    assert not w.strict.isChecked()
    assert not w.strategy.model().item(1).isEnabled()
    assert not w.strategy.model().item(2).isEnabled()
    w.document_mode.setCurrentIndex(0)
    assert not w.whole_documents.isChecked()
    w.close()


def test_coverage_status_persists_and_idle_preview_expires(qapp,tmp_path):
    import numpy as np
    from privacy_vision.desktop.session import Preview
    w=window.WebcamWindow(tmp_path)
    w.worker=Mock(session_id='current'); w.worker.isInterruptionRequested.return_value=False
    w.buffer.publish(Preview(np.zeros((5,5,3),np.uint8),1,1,{},'cpu',
                             published_at=time.perf_counter(),session_id='current'))
    w.refresh()
    assert 'Coverage unverified' in w.status.text()
    w.refresh()
    assert 'Coverage unverified' in w.status.text()
    w.last_preview_at=time.perf_counter()-3
    w.refresh()
    assert w.preview.pixmap().isNull()
    w.worker=None; w.close()


def test_snapshot_and_recording_controls(qapp, tmp_path):
    import numpy as np
    from privacy_vision.desktop.session import Preview
    w = window.WebcamWindow(tmp_path)
    assert w.pixel_size.value() == 16
    assert not w.snapshot_button.isEnabled()
    assert not w.record_button.isEnabled()

    w.worker = Mock(session_id='test')
    w.worker.isInterruptionRequested.return_value = False
    fake_frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    w.buffer.publish(Preview(fake_frame, 30.0, 5.0, {}, 'cpu', published_at=time.perf_counter(), session_id='test'))
    w.refresh()
    assert w.last_frame is not None

    w.take_snapshot()
    assert 'Đã chụp' in w.status.text()
    snap_dir = tmp_path.parent / 'outputs' / 'snapshots'
    assert snap_dir.is_dir()
    assert len(list(snap_dir.glob('snapshot_*.png'))) >= 1

    w.toggle_recording()
    assert w.is_recording is True
    assert 'Dừng ghi' in w.record_button.text()

    w.buffer.publish(Preview(fake_frame, 30.0, 5.0, {}, 'cpu', published_at=time.perf_counter(), session_id='test'))
    w.refresh()

    w.toggle_recording()
    assert w.is_recording is False
    assert 'Ghi video' in w.record_button.text()
    assert 'Đã lưu video' in w.status.text()
    rec_dir = tmp_path.parent / 'outputs' / 'recordings'
    assert rec_dir.is_dir()
    assert len(list(rec_dir.glob('record_*.mp4'))) >= 1

    w.worker = None
    w.close()


def test_desktop_action_tools_and_neutral_styles(qapp, tmp_path, monkeypatch):
    w = window.WebcamWindow(tmp_path)
    for btn in (w.start_button, w.stop_button, w.snapshot_button, w.record_button,
                w.btn_process_image, w.btn_process_video, w.open_output_button):
        assert 'background-color' not in btn.styleSheet()

    w.open_output_folder()
    assert (tmp_path.parent / 'outputs').is_dir()
    assert 'Đã mở thư mục' in w.status.text()

    w.editable(False)
    assert not w.btn_process_image.isEnabled()
    assert not w.btn_process_video.isEnabled()
    w.editable(True)
    assert w.btn_process_image.isEnabled()
    assert w.btn_process_video.isEnabled()

    w.close()


def test_desktop_live_settings_update(qapp, tmp_path):
    w = window.WebcamWindow(tmp_path)
    cfg = w.create_pipeline_config()
    w.worker = Mock(config=cfg)
    assert w.worker.config.pixel_size == 16
    assert w.worker.config.mode == 'pixelate'

    w.pixel_size.setValue(32)
    assert w.worker.config.pixel_size == 32

    w.mode.setCurrentText('blur')
    assert w.worker.config.mode == 'blur'

    w.document_confidence.setValue(0.45)
    doc_cfg = w.worker.config.document_detector_config
    if doc_cfg is not None:
        assert doc_cfg.confidence == 0.45

    # Check live document toggle
    w.check_doc.setChecked(False)
    assert w.worker.config.document_detector_config is None

    # Test resolution change handler when running
    w.worker.isInterruptionRequested.return_value = False
    w.resolution.setCurrentText('640x480')
    w.on_resolution_changed()
    assert 'Đang đổi độ phân giải' in w.status.text()

    w.worker = None
    w.close()


def test_desktop_virtual_cam_toggle(qapp, tmp_path):
    w = window.WebcamWindow(tmp_path)
    assert hasattr(w, 'virtual_cam_check')
    assert hasattr(w, 'vcam_badge')
    assert not w.virtual_cam_check.isChecked()

    # Toggle on
    w.virtual_cam_check.setChecked(True)
    if w.vcam_support.get('available', False):
        assert w.vcam_broadcaster.enabled is True
        assert 'VCam' in w.vcam_badge.text()

    # Toggle off
    w.virtual_cam_check.setChecked(False)
    assert w.vcam_broadcaster.enabled is False
    assert 'Tắt' in w.vcam_badge.text()

    w.close()

