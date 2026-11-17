# Kế hoạch Thực thi Dọn dẹp & Rút gọn Mã nguồn PrivacyVision

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dọn dẹp các thư mục/file thừa không còn dùng và rút gọn mã nguồn trong `desktop/window.py` cùng `scripts/test_camera.py` mà không làm thay đổi hành vi AI hay các lệnh `scripts/`.

**Architecture:** Giữ nguyên toàn bộ core AI (`PrivacyPipeline`, `detectors/`, `processing/`), các CLI module (`cli/`) và các wrapper trong `scripts/`. Tách logic media/snapshot/video recording ra `desktop/media.py`, gom các khối dựng UI lặp lại trong `window.py` thành helper theo bảng dữ liệu, và tái sử dụng `open_camera` / `PipelineConfig` trong `scripts/test_camera.py`.

**Tech Stack:** Python 3.12, PySide6, OpenCV (`cv2`), pytest.

**Spec:** [docs/superpowers/specs/2026-11-17-project-cleanup-and-refactor-design.md](../specs/2026-11-17-project-cleanup-and-refactor-design.md)

## Global Constraints
- Python >= 3.12; giữ nguyên dependencies trong `pyproject.toml`.
- Không thay đổi logic AI, ngưỡng nhận diện, `PrivacyPipeline`, `RegionTracker`, hoặc `detectors/`.
- Không xóa/đổi tên bất kỳ file nào trong `scripts/` hoặc `models/document_best.pt`.
- Không làm hỏng bất kỳ test nào trong `tests/core` và `tests/desktop` (118 tests đang pass).
- Giữ nguyên toàn bộ comment tiếng Việt rõ ràng, ngắn gọn.

## Review Focus
- `WebcamWindow` có giữ nguyên các thuộc tính mà `tests/desktop/test_desktop.py` truy cập (`checks`, `start_button`, `status`, `preview`, `inference_size`, `document_confidence`, `document_mode`, `strict`, `strategy`, `whole_documents`, `buffer`, `worker`, `closing`, `last_preview_at`) không.
- `WebcamWindow` có giữ nguyên các re-export ở đầu file (`get_icon`, `DARK_STYLESHEET`, `WebcamWorker`, `VideoFileWorker`, `run_session`, `open_camera`) không.
- `take_snapshot` và `toggle_recording` khi `last_frame is None` phải báo trạng thái an toàn, không crash.
- `bgr_to_qimage` phải sao chép buffer (`.copy()`) để tránh lỗi dangling pointer khi numpy array bị giải phóng.
- `scripts/test_camera.py --help` vẫn chạy sạch không lỗi import và giữ nguyên các cờ CLI.

---

### Task 1: Dọn dẹp thư mục và file thừa

**Files:**
- Delete: `examples/` (`examples/face_webcam/`)
- Delete: `tests/legacy/`
- Delete: `runs/`
- Delete: `configs/` (`configs/example.toml`)
- Delete: `models/pretrained/` (`models/pretrained/yolo26n.pt`), `models/card_verifier_best.pt`
- Delete: `outputs/cam_check.png`, `outputs/current_cam.jpg`, `outputs/meta.json`, `outputs/out.png`, `outputs/test_doc.png`, `outputs/test_redacted.png`, `outputs/test_redacted_v2.png`, `outputs/test_redacted_v3.png`, `outputs/test_v2.json`

**Interfaces:**
- Không thay đổi interface code Python.

- [ ] **Step 1: Xóa các thư mục và file thừa không còn được tham chiếu**

```bash
rm -rf examples tests/legacy runs configs models/pretrained models/card_verifier_best.pt
rm -f outputs/cam_check.png outputs/current_cam.jpg outputs/meta.json outputs/out.png outputs/test_doc.png outputs/test_redacted.png outputs/test_redacted_v2.png outputs/test_redacted_v3.png outputs/test_v2.json
```

- [ ] **Step 2: Chạy test suite để xác nhận không có module nào phụ thuộc vào file vừa xóa**

Run: `.venv/bin/python -m pytest tests/core tests/desktop -q`
Expected: `118 passed`

- [ ] **Step 3: Commit phần dọn dẹp**

```bash
git add -A
git commit -m "chore: dọn dẹp thư mục thử nghiệm, test legacy và file rác"
```

---

### Task 2: Tạo module helper `desktop/media.py` cho snapshot, ghi hình MP4 và chuyển đổi QImage

**Files:**
- Create: `src/privacy_vision/desktop/media.py`
- Test: `tests/desktop/test_media.py`

**Interfaces:**
- Produces:
  - `bgr_to_qimage(frame: np.ndarray) -> QImage`
  - `save_snapshot(frame: np.ndarray, outputs_dir: Path) -> Path`
  - `class VideoRecorder`:
    - `start(outputs_dir: Path, frame_shape: tuple[int, ...], fps: float) -> Path`
    - `write(frame: np.ndarray) -> bool`
    - `stop() -> tuple[Path | None, int, float]`
    - `is_recording: bool`

- [ ] **Step 1: Viết unit test cho `desktop/media.py`**

Tạo `tests/desktop/test_media.py` kiểm tra `bgr_to_qimage`, `save_snapshot` (tạo thư mục `snapshots/` và file PNG hợp lệ), và `VideoRecorder` (vòng đời `start` -> `write` -> `stop`).

- [ ] **Step 2: Chạy test mới để xác nhận fail (chưa có `media.py`)**

Run: `.venv/bin/python -m pytest tests/desktop/test_media.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'privacy_vision.desktop.media'`

- [ ] **Step 3: Triển khai `src/privacy_vision/desktop/media.py`**

Cài đặt `bgr_to_qimage`, `save_snapshot`, và `VideoRecorder` gọn nhẹ, dùng `cv2.cvtColor` + `QImage(...).copy()`, `cv2.imwrite`, `cv2.VideoWriter`.

- [ ] **Step 4: Chạy test mới để xác nhận pass**

Run: `.venv/bin/python -m pytest tests/desktop/test_media.py -v`
Expected: PASS

- [ ] **Step 5: Commit `desktop/media.py` và test**

```bash
git add src/privacy_vision/desktop/media.py tests/desktop/test_media.py
git commit -m "refactor: tách helper snapshot, ghi video và QImage sang desktop/media.py"
```

---

### Task 3: Rút gọn `src/privacy_vision/desktop/window.py`

**Files:**
- Modify: `src/privacy_vision/desktop/window.py`
- Test: `tests/desktop/test_desktop.py`, `tests/desktop/test_camera_options.py`, `tests/desktop/test_latest_capture.py`, `tests/desktop/test_webcam_session.py`

**Interfaces:**
- Consumes: `bgr_to_qimage`, `save_snapshot`, `VideoRecorder` từ `privacy_vision.desktop.media`
- Produces: Giữ nguyên toàn bộ API công khai và thuộc tính của `WebcamWindow` và `main()`.

- [ ] **Step 1: Tái cấu trúc `WebcamWindow` trong `src/privacy_vision/desktop/window.py`**
  - Tách phần dựng UI khỏi `__init__` thành các phương thức nhỏ theo từng vùng: `_build_preview_panel()`, `_build_settings_panel()`, `_build_controls_bar()`, `_build_status_bar()`.
  - Dùng vòng lặp/bảng cấu hình để tạo các detector checkboxes, slider/spinbox ngưỡng tin cậy và các nút hành động lặp lại.
  - Thay thế logic snapshot/recording/QImage inline bằng `save_snapshot`, `VideoRecorder`, `bgr_to_qimage` từ `.media`.
  - Giữ nguyên toàn bộ thuộc tính, signal/slot, và re-export (`get_icon`, `DARK_STYLESHEET`, `WebcamWorker`, `VideoFileWorker`, `run_session`, `open_camera`).

- [ ] **Step 2: Chạy toàn bộ test suite `core` và `desktop`**

Run: `.venv/bin/python -m pytest tests/core tests/desktop -q`
Expected: PASS toàn bộ (118+ tests)

- [ ] **Step 3: Kiểm tra khởi tạo import `main.py`**

Run: `.venv/bin/python -c "import main; import privacy_vision.desktop.window as w; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit `window.py`**

```bash
git add src/privacy_vision/desktop/window.py
git commit -m "refactor: rút gọn và tách cấu trúc UI trong desktop/window.py"
```

---

### Task 4: Rút gọn `scripts/test_camera.py`

**Files:**
- Modify: `scripts/test_camera.py`

**Interfaces:**
- Consumes: `open_camera`, `CameraOptions` từ `privacy_vision.desktop.camera`; `PipelineConfig`, `DetectorConfig`, `MODEL_FILES` từ `privacy_vision.config`.
- Produces: Giữ nguyên toàn bộ cờ CLI (`--camera`, `--virtual-cam`, `--mode`, `--device`,...) và hành vi phím tắt (`q`, `m`, `f`, `p`, `d`, `s`).

- [ ] **Step 1: Rút gọn `scripts/test_camera.py`**
  - Tối giản docstring, xóa code thừa/trùng lặp khi khởi tạo `DetectorConfig` bằng `MODEL_FILES`, giữ `ThreadedCamera` gọn nhẹ, và rút gọn vòng lặp xử lý phím/hiển thị OSD bằng bảng mapping gọn.

- [ ] **Step 2: Kiểm tra `--help` và syntax trên toàn bộ `scripts/`**

Run: `.venv/bin/python scripts/test_camera.py --help && .venv/bin/python -m py_compile scripts/*.py`
Expected: Exit code 0, hiển thị đầy đủ help.

- [ ] **Step 3: Commit `scripts/test_camera.py`**

```bash
git add scripts/test_camera.py
git commit -m "refactor: rút gọn scripts/test_camera.py"
```

---

### Task 5: Cập nhật `README.md` và kiểm chứng cuối cùng

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Cập nhật cây cấu trúc và mô tả trong `README.md`**
  - Bỏ các mục đã xóa (`examples/face_webcam/`, `tests/legacy/`, `configs/example.toml`, `models/pretrained/`) khỏi cây thư mục và ghi chú trong `README.md`.

- [ ] **Step 2: Chạy lại toàn bộ test suite và kiểm tra `git status`**

Run: `.venv/bin/python -m pytest tests/core tests/desktop -q && git status -s`
Expected: Tất cả unit tests PASS, không còn file rác.

- [ ] **Step 3: Commit `README.md`**

```bash
git add README.md
git commit -m "docs: cập nhật README.md theo cấu trúc dự án mới"
```
