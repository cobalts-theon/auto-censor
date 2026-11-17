#!/usr/bin/env python3
"""Kiểm tra webcam HD 720p tương tác (Face + Plate + Document) với chế độ Pixelate."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
from threading import Condition, Thread
from time import perf_counter, sleep
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from privacy_vision.config import DetectorConfig, MODEL_FILES, PipelineConfig
from privacy_vision.desktop.camera import CameraOptions, open_camera
from privacy_vision.pipeline import PrivacyPipeline
from privacy_vision.processing.tracking import RegionTracker
from privacy_vision.virtualcam import VirtualCamBroadcaster, check_virtual_cam_support


class ThreadedCamera:
    """Đọc luồng camera nền non-blocking để tối đa hóa FPS."""

    def __init__(self, cap):
        self.cap = cap
        self.frame, self.ok, self.running, self.new_frame = None, False, True, False
        self.cond = Condition()
        self.thread = Thread(target=self._worker, name="camera-reader", daemon=True)
        self.thread.start()
        with self.cond:
            if not self.ok:
                self.cond.wait(timeout=1.5)

    def _worker(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                sleep(0.002)
                continue
            with self.cond:
                self.frame, self.ok, self.new_frame = frame, True, True
                self.cond.notify_all()

    def read(self, wait_new=True, timeout=0.04):
        with self.cond:
            if wait_new and not self.new_frame:
                self.cond.wait(timeout=timeout)
            self.new_frame = False
            return self.ok, self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=0.5)
        self.cap.release()


def build_pipeline(models_dir, enable_face, enable_plate, enable_doc, card_only, rotate,
                   conf_face, conf_plate, conf_doc, mode="pixelate", device="auto", max_area=0.95):
    """Khởi tạo PrivacyPipeline theo các tùy chọn detector hiện tại."""
    detectors = []
    if enable_face:
        detectors.append(DetectorConfig("face", models_dir / MODEL_FILES["face"], confidence=conf_face, imgsz=480))
    if enable_plate:
        detectors.append(DetectorConfig("plate", models_dir / MODEL_FILES["plate"], confidence=conf_plate))

    doc_ckpt = models_dir / "document_best.pt"
    doc_cfg = (
        DetectorConfig("document", doc_ckpt, confidence=conf_doc, classes=("card_document",) if card_only else None)
        if enable_doc and doc_ckpt.is_file() else None
    )
    return PrivacyPipeline(PipelineConfig(
        detectors=detectors,
        device=device,
        mode=mode,
        whole_documents=enable_doc,
        document_rotations=(0, 90) if rotate else (0,),
        document_detection_strategy="detector" if enable_doc else "heuristic",
        document_detector_config=doc_cfg,
        max_document_area_ratio=max_area,
    ))


def _put_shadow_text(img, text, pos, scale, color):
    x, y = pos
    cv2.putText(img, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def _draw_overlay(img, result, fps, latency_ms, state, broadcaster, rec_info):
    counts = {"face": 0, "plate": 0, "document": 0}
    for d in result.detections:
        src = d.source if d.source in counts else ("document" if d.class_name == "document_region" else None)
        if src:
            counts[src] += 1

    if state["show_boxes"]:
        colors = {"face": (0, 255, 0), "plate": (255, 200, 0), "document": (0, 0, 255)}
        for d in result.detections:
            color = colors.get(d.source if d.source in colors else "document", (255, 255, 255))
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            rot = d.metadata.get("rotation_degrees", 0)
            label = f"{d.class_name} ({d.confidence:.2f}){f' r={rot}°' if rot else ''} [{d.metadata.get('tracking_state', 'live')}]"
            cv2.putText(img, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    rot_str = "Adaptive 0° & 90°" if state["rotate"] else "1 GÓC (0°)"
    doc_str = "CHỈ THẺ" if state["card_only"] else "TẤT CẢ GIẤY TỜ + THẺ"
    vcam_str = f"LIVE ({broadcaster.device_name})" if broadcaster.is_active else ("BAT" if broadcaster.enabled else "OFF")
    huds = [
        (f"FPS: {fps:.1f} | Latency: {latency_ms:.0f}ms | Mode: [PIXELATE] | Res: {img.shape[1]}x{img.shape[0]}", 30, (0, 255, 0)),
        (f"Rotate (r): [{rot_str}] | Mode (c): [{doc_str}] | Plate (p): [{'ON' if state['plate'] else 'OFF'}] | Conf: {state['conf_doc']:.2f}", 60, (255, 255, 0)),
        (f"Detections: Face: {counts['face']} | Doc: {counts['document']} | Plate: {counts['plate']} | VCam (m): [{vcam_str}]", 90, (0, 255, 255)),
    ]
    for text, y, color in huds:
        _put_shadow_text(img, text, (10, y), 0.6, color)

    if rec_info["writer"] is not None:
        m, s = divmod(int(perf_counter() - rec_info["start"]), 60)
        rx = img.shape[1] - 250
        if int(perf_counter() * 2) % 2 == 0:
            cv2.circle(img, (rx - 15, 30), 8, (0, 0, 255), -1)
        _put_shadow_text(img, f"REC {m:02d}:{s:02d} ({rec_info['frames']}f)", (rx, 36), 0.7, (0, 0, 255))

    if perf_counter() < rec_info["banner_until"] and rec_info["banner_msg"]:
        _put_shadow_text(img, rec_info["banner_msg"], (20, img.shape[0] - 25), 0.7, rec_info["banner_color"])


def main():
    parser = argparse.ArgumentParser(description="Test webcam HD 720p Pixelate (Face + Plate + Document)")
    parser.add_argument("--camera", type=int, default=1, help="Chỉ số camera (mặc định: 1)")
    parser.add_argument("--device", default="auto", help="auto, cpu, hoặc CUDA index")
    parser.add_argument("--width", type=int, default=1280, help="Độ phân giải ngang (mặc định: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Độ phân giải dọc (mặc định: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Tốc độ khung hình yêu cầu (mặc định: 30)")
    parser.add_argument("--conf-face", type=float, default=0.65)
    parser.add_argument("--conf-plate", type=float, default=0.50)
    parser.add_argument("--conf-doc", type=float, default=0.20, help="Ngưỡng tin cậy giấy tờ (mặc định: 0.20)")
    parser.add_argument("--no-plate", action="store_true", help="Tắt detector biển số")
    parser.add_argument("--with-plate", dest="no_plate", action="store_false", help="Bật detector biển số (mặc định: BẬT)")
    parser.add_argument("--card-only", action="store_true", help="Chỉ nhận diện card_document")
    parser.add_argument("--no-rotate", action="store_true", help="Tắt xoay (chỉ chạy 1 góc 0°)")
    parser.add_argument("--no-tracking", action="store_true", help="Tắt tracking")
    parser.add_argument("--debug-boxes", action="store_true", help="Hiển thị viền và thông tin model")
    parser.add_argument("--max-area", type=float, default=0.98, help="Tỷ lệ diện tích tối đa (mặc định: 0.98)")
    parser.add_argument("--virtual-cam", action="store_true", help="Bật phát Virtual Camera cho Meet/Zoom")
    parser.add_argument("--vcam-device", default=None, help="Thiết bị webcam ảo")
    parser.add_argument("--manual-exposure", action="store_true", help="Bật Manual Exposure để giữ 30 FPS ổn định")
    parser.add_argument("--exposure", type=int, default=160, help="Giá trị exposure thủ công (mặc định: 160)")
    args = parser.parse_args()

    models_dir = PROJECT_ROOT / "models"
    state = {
        "plate": not args.no_plate,
        "card_only": args.card_only,
        "rotate": not args.no_rotate,
        "tracking": not args.no_tracking,
        "show_boxes": args.debug_boxes,
        "conf_doc": args.conf_doc,
    }
    def make_pipeline():
        return build_pipeline(
            models_dir, True, state["plate"], True, state["card_only"], state["rotate"],
            args.conf_face, args.conf_plate, state["conf_doc"], "pixelate", args.device, args.max_area,
        )

    vcam_support = check_virtual_cam_support()
    broadcaster = VirtualCamBroadcaster(
        device=args.vcam_device or vcam_support.get("device"), fps=args.fps, enabled=args.virtual_cam
    )
    cap = ThreadedCamera(open_camera(
        args.camera, CameraOptions(
            fps=args.fps, width=args.width, height=args.height, fourcc="MJPG",
            manual_exposure=args.manual_exposure, exposure=args.exposure, buffers=4,
        )
    ))
    pipeline = make_pipeline()
    dummy = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    pipeline.process(dummy)
    pipeline.process(dummy)
    tracker = RegionTracker(hold_seconds=0.8, document_hold_seconds=1.0) if state["tracking"] else None

    rec = {"writer": None, "path": None, "frames": 0, "start": 0.0,
           "banner_msg": "", "banner_until": 0.0, "banner_color": (0, 255, 0)}

    def set_banner(msg, color=(0, 255, 0), duration=2.5):
        rec["banner_msg"], rec["banner_color"], rec["banner_until"] = msg, color, perf_counter() + duration

    print("Phím tắt: [s] Snapshot | [v] Ghi video | [m] VirtualCam | [p] Plate | [c] Card-only | [r] Xoay | [b] Boxes | [t] Tracking | [+/-] Conf | [q] Thoát")
    window_name = "PrivacyVision HD 720p - Pixelate"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    cv2.waitKey(1)

    fps, frames, tick = 0.0, 0, perf_counter()
    try:
        while True:
            ok, frame = cap.read(wait_new=True)
            if not ok or frame is None:
                sleep(0.005)
                continue
            t0 = perf_counter()
            result = pipeline.process(frame, tracker=tracker if state["tracking"] else None)
            latency_ms = (perf_counter() - t0) * 1000
            broadcaster.broadcast_frame(result.image, fps=int(fps) if fps > 0 else args.fps)

            if rec["writer"] is not None:
                rec["writer"].write(result.image)
                rec["frames"] += 1

            frames += 1
            if (now := perf_counter()) - tick >= 1.0:
                fps, frames, tick = frames / (now - tick), 0, now

            disp = result.image.copy()
            _draw_overlay(disp, result, fps, latency_ms, state, broadcaster, rec)
            cv2.imshow(window_name, disp)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("s"), ord("S")):
                snap_dir = PROJECT_ROOT / "outputs" / "snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                snap_path = snap_dir / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.png"
                cv2.imwrite(str(snap_path), result.image)
                set_banner(f"DA LUU SNAPSHOT: {snap_path.name}")
            elif key in (ord("v"), ord("V")):
                if rec["writer"] is None:
                    rec_dir = PROJECT_ROOT / "outputs" / "recordings"
                    rec_dir.mkdir(parents=True, exist_ok=True)
                    rec["path"] = rec_dir / f"record_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    rec_fps = max(15.0, fps) if fps > 5.0 else float(args.fps)
                    rec["writer"] = cv2.VideoWriter(str(rec["path"]), cv2.VideoWriter_fourcc(*"mp4v"), rec_fps, (frame.shape[1], frame.shape[0]))
                    rec["frames"], rec["start"] = 0, perf_counter()
                    set_banner("BAT DAU GHI VIDEO...", (0, 0, 255), 2.0)
                else:
                    rec["writer"].release()
                    rec["writer"] = None
                    dur = perf_counter() - rec["start"]
                    set_banner(f"DA LUU VIDEO: {rec['path'].name} ({rec['frames']}f, {dur:.1f}s)", (0, 255, 255), 3.0)
            elif key in (ord("m"), ord("M")):
                broadcaster.enabled = not broadcaster.enabled
                set_banner(f"BAT VIRTUAL CAM: {broadcaster.device_name}" if broadcaster.enabled else "DA TAT VIRTUAL CAM",
                           (0, 255, 0) if broadcaster.enabled else (0, 0, 255))
            elif key in (ord("b"), ord("B")):
                state["show_boxes"] = not state["show_boxes"]
            elif key in (ord("t"), ord("T")):
                state["tracking"] = not state["tracking"]
                if not state["tracking"] and tracker is not None:
                    tracker.reset()
            elif key in (ord("p"), ord("P"), ord("r"), ord("R"), ord("c"), ord("C"), ord("+"), ord("="), ord("-"), ord("_")):
                if key in (ord("p"), ord("P")):
                    state["plate"] = not state["plate"]
                elif key in (ord("r"), ord("R")):
                    state["rotate"] = not state["rotate"]
                elif key in (ord("c"), ord("C")):
                    state["card_only"] = not state["card_only"]
                elif key in (ord("+"), ord("=")):
                    state["conf_doc"] = min(0.95, round(state["conf_doc"] + 0.05, 2))
                else:
                    state["conf_doc"] = max(0.10, round(state["conf_doc"] - 0.05, 2))
                pipeline = make_pipeline()
    finally:
        broadcaster.stop()
        if rec["writer"] is not None:
            rec["writer"].release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
