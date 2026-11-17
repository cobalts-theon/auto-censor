# Thiết kế Dọn dẹp & Rút gọn Mã nguồn PrivacyVision (Phương án 2)

**Ngày:** 2026-11-17  
**Phạm vi:** Dọn dẹp thư mục/file thừa tại chỗ và rút gọn code lặp bên trong `src/privacy_vision/desktop/window.py` cùng `scripts/test_camera.py`, giữ nguyên 100% các lệnh gọi `scripts/` và hành vi core AI.

---

## 1. Mục tiêu & Ràng buộc
- **Mục tiêu (Goals):**
  - Loại bỏ các thư mục/file cũ, thử nghiệm hoặc không còn được tham chiếu (`examples/face_webcam/`, `tests/legacy/`, `runs/`, `models/pretrained/`, `models/card_verifier_best.pt`, `configs/example.toml`, các file test lẻ ở gốc `outputs/`).
  - Rút gọn `src/privacy_vision/desktop/window.py` (hiện 985 dòng, riêng `__init__` dài 432 dòng) bằng cách tách helper xây dựng UI/ghi hình-snapshot/xử lý file offline, giảm code lặp.
  - Rút gọn `scripts/test_camera.py` (hiện 364 dòng) bằng cách tái sử dụng `open_camera` / `PipelineConfig` sẵn có thay vì tự viết lại.
  - Cập nhật `README.md` phản ánh đúng cấu trúc sau khi dọn.
- **Không nằm trong phạm vi (Non-goals):**
  - Không thay đổi logic AI, ngưỡng nhận diện, `PrivacyPipeline`, `RegionTracker`, hay các detector.
  - Không xóa hoặc đổi tên các file entrypoint trong `scripts/` (`predict_image.py`, `predict_video.py`, `benchmark.py`, `benchmark_camera.py`, `benchmark_webcam.py`, `evaluate_documents.py`, `test_camera.py`, `webcam_desktop.py`).
  - Không xóa `models/document_best.pt` (đang được `window.py`, `cli/video.py`, và `test_camera.py` sử dụng).
- **Chống mục tiêu (Anti-goals):**
  - Không làm hỏng bất kỳ test nào trong `tests/core` và `tests/desktop` (118 tests hiện đang pass).
  - Không thay đổi giao diện hay hành vi người dùng trên Desktop GUI.

---

## 2. Các phương án đã cân nhắc
1. **Phương án 1 — Dọn sạch + Tách gọn `window.py` + Chuẩn hóa `scripts/`:** Gộp/chuẩn hóa lại `scripts/` và `cli/`, nhưng làm thay đổi lệnh gọi quen dùng.
2. **Phương án 2 — Dọn thư mục + Rút gọn code tại chỗ (Đã chọn):** Giữ nguyên toàn bộ file trong `scripts/` để bảo toàn workflow và lệnh cũ; chỉ dọn file thừa ở ngoài và tái cấu trúc nội bộ các file phình to (`window.py`, `test_camera.py`).
3. **Phương án 3 — Tái cấu trúc triệt để:** Xóa `scripts/`, gộp vào 1 CLI subcommands duy nhất. Gây đứt gãy toàn bộ cách gọi script cũ.

---

## 3. Chi tiết Thiết kế

### 3.1. Dọn dẹp thư mục & file thừa
- Xóa các thư mục/file không còn nằm trong luồng chạy chính:
  - `examples/face_webcam/` (bản thử nghiệm OpenCV cũ).
  - `tests/legacy/` (regression test của bản mặt cũ).
  - `runs/` (thư mục output tạm của Ultralytics CLI).
  - `configs/example.toml` (file minh họa không được CLI đọc).
  - `models/pretrained/yolo26n.pt` và `models/card_verifier_best.pt` (không được pipeline hay script nào tham chiếu).
  - Các file ảnh/JSON test lẻ ở gốc `outputs/` (`cam_check.png`, `current_cam.jpg`, `meta.json`, `out.png`, `test_doc.png`, `test_redacted*.png`, `test_v2.json`), giữ lại các thư mục chuẩn `outputs/images/`, `outputs/videos/`, `outputs/recordings/`, `outputs/snapshots/`.

### 3.2. Rút gọn `src/privacy_vision/desktop/window.py`
- Tách phần xây dựng giao diện (432 dòng trong `__init__`) thành các phương thức/hàm dựng UI theo từng nhóm rõ ràng (khu vực preview, bảng cấu hình detector theo cấu trúc dữ liệu/bảng tham số chung, thanh điều khiển, thanh trạng thái).
- Tách logic ghi video MP4, chụp snapshot và hiển thị khung hình (`QImage`/`QPixmap`) sang một module helper nhỏ trong `src/privacy_vision/desktop/` (ví dụ `media.py`) để `WebcamWindow` chỉ giữ vai trò điều phối UI.
- Giữ nguyên toàn bộ tên class (`WebcamWindow`), re-export (`get_icon`, `DARK_STYLESHEET`, `WebcamWorker`, `VideoFileWorker`), tên thuộc tính/signal/slot mà `tests/desktop/` đang kiểm tra.

### 3.3. Rút gọn `scripts/test_camera.py`
- Giữ nguyên các tham số CLI (`--camera`, `--virtual-cam`,...) và trải nghiệm phím bấm tương tác (`m`, `q`,...).
- Rút gọn phần mở camera / cấu hình `PipelineConfig` trùng lặp bằng cách tái sử dụng `open_camera` từ `privacy_vision.desktop.camera` và cấu hình chuẩn từ `privacy_vision.config`.

### 3.4. Kiểm chứng
- Chạy `.venv/bin/python -m pytest tests/core tests/desktop -q` sau mỗi bước thay đổi và trước khi hoàn tất, đảm bảo 118/118 test pass.
- Kiểm tra import của `main.py` và tất cả các script trong `scripts/` (`--help` / compile check).
