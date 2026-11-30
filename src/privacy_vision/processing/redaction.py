"""Xử lý làm mờ, che đen hoặc pixelate các vùng bảo mật trên khung hình."""
import cv2
import numpy as np


def _apply_roi_effect(roi: np.ndarray, mode: str, pixel_size: int) -> np.ndarray:
    """Áp dụng hiệu ứng pixelate hoặc blur lên một vùng chữ nhật ROI."""
    h, w = roi.shape[:2]
    src = roi[::2, ::2] if (mode == "pixelate" and h > 64 and w > 64) else roi
    small = cv2.resize(src, (max(1, w // pixel_size), max(1, h // pixel_size)), interpolation=cv2.INTER_LINEAR)
    if mode == "blur":
        small = cv2.GaussianBlur(small, (0, 0), 3)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST if mode == "pixelate" else cv2.INTER_LINEAR)


def redact(image: np.ndarray, detections, mode: str = "black", pixel_size: int = 16) -> np.ndarray:
    """Áp dụng hiệu ứng che mờ (black, blur, pixelate) hoặc giữ nguyên (none) lên các vùng phát hiện trên ảnh.

    Xử lý theo các thành phần liên thông của mặt nạ (connected components),
    luôn lấy mẫu từ ảnh gốc để tránh hiện tượng làm mờ lặp tích lũy.
    """
    if mode not in ("black", "blur", "pixelate", "none"):
        raise ValueError("Chế độ che mờ không hợp lệ")
    if mode == "none" or not detections:
        return image.copy()
    if pixel_size < 2:
        pixel_size = 16

    h_img, w_img = image.shape[:2]
    boxes = []
    for d in detections:
        x1, y1, x2, y2 = int(d.bbox[0]), int(d.bbox[1]), int(d.bbox[2]), int(d.bbox[3])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

    output = image.copy()
    if not boxes:
        return output
    boxes = list(dict.fromkeys(boxes))

    if mode == "black":
        for x1, y1, x2, y2 in boxes:
            output[y1:y2, x1:x2] = 0
        return output

    # Luôn lấy mẫu từ ảnh gốc `image` để không bao giờ bị làm mờ chồng lặp
    for x1, y1, x2, y2 in boxes:
        output[y1:y2, x1:x2] = _apply_roi_effect(image[y1:y2, x1:x2], mode, pixel_size)
    return output
