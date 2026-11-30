"""Giao diện và biểu tượng đồ họa (Theme & Icons) cho PrivacyVision Desktop.

Cung cấp bảng mã định kiểu giao diện Sáng / Tối (Light & Dark Theme QSS) hiện đại
và bộ biểu tượng vector đơn sắc tự vẽ bằng QPainter thích ứng theo chủ đề.
"""
import math

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import (
    QIcon, QPixmap, QPainter, QColor, QPen, QPolygonF, QPainterPath
)


_ICON_COLORS = {
    'dark': '#e4e4e7',
    'light': '#27272a',
}


def get_icon(name: str, theme: str = 'dark') -> QIcon:
    """Vẽ biểu tượng vector đơn sắc theo đúng màu chữ của chủ đề hiện tại."""
    fg = QColor(_ICON_COLORS.get(theme, _ICON_COLORS['dark']))
    pix = QPixmap(32, 32)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(fg, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)

    if name == 'camera':
        p.drawRoundedRect(QRectF(4, 9, 24, 17), 3, 3)
        p.drawRoundedRect(QRectF(11, 5, 10, 4), 1.5, 1.5)
        p.drawEllipse(QRectF(11, 12.5, 10, 10))
    elif name == 'folder':
        p.drawRoundedRect(QRectF(4, 9, 24, 17), 2.5, 2.5)
        p.drawRoundedRect(QRectF(4, 6, 11, 4), 1.5, 1.5)
    elif name == 'image':
        p.drawRoundedRect(QRectF(4, 6, 24, 20), 3, 3)
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(8.5, 10, 4, 4))
        p.drawPolygon(QPolygonF([QPointF(6.5, 23.5), QPointF(13.5, 15.5), QPointF(18.5, 20.5), QPointF(22.5, 16.5), QPointF(25.5, 23.5)]))
    elif name == 'video':
        p.drawRoundedRect(QRectF(4, 7, 17, 18), 3, 3)
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF([QPointF(22, 11.5), QPointF(28, 7.5), QPointF(28, 24.5), QPointF(22, 20.5)]))
    elif name == 'start':
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF([QPointF(9, 6), QPointF(25, 16), QPointF(9, 26)]))
    elif name == 'stop':
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(8, 8, 16, 16), 2.5, 2.5)
    elif name == 'record':
        p.drawEllipse(QRectF(6, 6, 20, 20))
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(11, 11, 10, 10))
    elif name == 'sun':
        p.drawEllipse(QRectF(11, 11, 10, 10))
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            x1 = 16.0 + math.cos(rad) * 8.2
            y1 = 16.0 + math.sin(rad) * 8.2
            x2 = 16.0 + math.cos(rad) * 11.5
            y2 = 16.0 + math.sin(rad) * 11.5
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
    elif name == 'moon':
        outer = QPainterPath()
        outer.addEllipse(QRectF(6.5, 6.5, 19, 19))
        cutout = QPainterPath()
        cutout.addEllipse(QRectF(12.5, 4.5, 16, 16))
        crescent = outer.subtracted(cutout)
        p.setBrush(fg)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(crescent)
    p.end()
    return QIcon(pix)


def _build_stylesheet(palette: dict[str, str]) -> str:
    return f"""
QMainWindow {{
    background-color: {palette['window_bg']};
    color: {palette['text_strong']};
}}
QWidget {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    color: {palette['text']};
}}
QGroupBox {{
    border: 1px solid {palette['border_subtle']};
    border-radius: 8px;
    margin-top: 8px;
    padding-top: 10px;
    font-weight: 600;
    color: {palette['text_strong']};
    background-color: {palette['card_bg']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: {palette['card_bg']};
    color: {palette['text_strong']};
}}
QLabel {{
    color: {palette['text_label']};
}}
QLabel#previewLabel {{
    background-color: {palette['preview_bg']};
    color: {palette['text_muted']};
    border: 2px solid {palette['preview_border']};
    border-radius: 8px;
    font-size: 14px;
    font-weight: 500;
}}
QFrame#statsFrame {{
    background-color: {palette['recessed_bg']};
    border: 1px solid {palette['border_subtle']};
    border-radius: 6px;
}}
QLabel#statValue {{
    font-weight: bold;
    color: {palette['text_strong']};
}}
QLabel#statTotal {{
    font-weight: bold;
    color: {palette['accent_green']};
}}
QLabel#statusLabel {{
    color: {palette['text_strong']};
    font-weight: 600;
    min-width: 200px;
}}
QLabel#metricsLabel {{
    background-color: {palette['recessed_bg']};
    border: 1px solid {palette['border_subtle']};
    border-radius: 4px;
    padding: 4px 8px;
    color: {palette['text_muted']};
    font-family: monospace;
    font-size: 11px;
}}
QLabel#vcamBadge {{
    color: {palette['text_muted']};
    font-size: 11px;
}}
QLabel#vcamBadge[active="true"] {{
    color: {palette['accent_green']};
    font-size: 11px;
    font-weight: bold;
}}
QFrame#vSeparator {{
    color: {palette['border']};
    max-height: 24px;
}}
QCheckBox {{
    color: {palette['text_strong']};
    spacing: 7px;
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid {palette['checkbox_border']};
    background: {palette['checkbox_bg']};
}}
QCheckBox::indicator:checked {{
    background: {palette['checkbox_checked_bg']};
    border-color: {palette['checkbox_checked_border']};
}}
QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {palette['input_bg']};
    color: {palette['text_strong']};
    border: 1px solid {palette['border']};
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {palette['border_focus']};
}}
QComboBox::drop-down {{
    border: none;
    padding-right: 6px;
}}
QComboBox QAbstractItemView {{
    background-color: {palette['card_bg']};
    color: {palette['text_strong']};
    border: 1px solid {palette['border']};
    selection-background-color: {palette['btn_hover_bg']};
    selection-color: {palette['text_strong']};
}}
QPushButton {{
    background-color: {palette['btn_bg']};
    color: {palette['text_strong']};
    border: 1px solid {palette['border']};
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
    min-height: 26px;
}}
QPushButton:hover {{
    background-color: {palette['btn_hover_bg']};
    border-color: {palette['btn_hover_border']};
}}
QPushButton:pressed {{
    background-color: {palette['btn_pressed_bg']};
}}
QPushButton:disabled {{
    background-color: {palette['btn_disabled_bg']};
    color: {palette['btn_disabled_text']};
    border-color: {palette['border_subtle']};
}}
QPushButton#themeButton {{
    background-color: {palette['recessed_bg']};
    border: 1px solid {palette['border_subtle']};
    border-radius: 6px;
    padding: 0px;
    min-height: 0px;
}}
QPushButton#themeButton:hover {{
    background-color: {palette['btn_hover_bg']};
    border-color: {palette['border']};
}}
QPushButton#themeButton:pressed {{
    background-color: {palette['btn_pressed_bg']};
}}
QSlider::groove:horizontal {{
    border: 1px solid {palette['border']};
    height: 6px;
    background: {palette['slider_groove']};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {palette['slider_sub']};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {palette['slider_handle']};
    border: 1px solid {palette['border_focus']};
    width: 14px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {palette['slider_handle_hover']};
}}
QProgressBar#fileProgress {{
    background-color: {palette['progress_track']};
    border: 1px solid {palette['border_subtle']};
    border-radius: 6px;
    color: {palette['text_strong']};
    text-align: center;
    font-size: 11px;
    font-weight: 600;
    min-height: 18px;
    max-height: 18px;
}}
QProgressBar#fileProgress::chunk {{
    background-color: {palette['progress_chunk']};
    border-radius: 5px;
}}
QToolTip {{
    background-color: {palette['card_bg']};
    color: {palette['text_strong']};
    border: 1px solid {palette['border']};
    padding: 4px 6px;
    border-radius: 4px;
}}
"""


DARK_STYLESHEET = _build_stylesheet({
    'window_bg': '#121214',
    'card_bg': '#18181b',
    'recessed_bg': '#121214',
    'preview_bg': '#09090b',
    'preview_border': '#27272a',
    'text': '#e4e4e7',
    'text_strong': '#f4f4f5',
    'text_label': '#d4d4d8',
    'text_muted': '#a1a1aa',
    'border_subtle': '#27272a',
    'border': '#3f3f46',
    'border_focus': '#71717a',
    'checkbox_bg': '#27272a',
    'checkbox_border': '#52525b',
    'checkbox_checked_bg': '#e4e4e7',
    'checkbox_checked_border': '#f4f4f5',
    'input_bg': '#27272a',
    'btn_bg': '#27272a',
    'btn_hover_bg': '#3f3f46',
    'btn_hover_border': '#52525b',
    'btn_pressed_bg': '#18181b',
    'btn_disabled_bg': '#18181b',
    'btn_disabled_text': '#52525b',
    'slider_groove': '#27272a',
    'slider_sub': '#71717a',
    'slider_handle': '#f4f4f5',
    'slider_handle_hover': '#ffffff',
    'accent_green': '#22c55e',
    'progress_track': '#121214',
    'progress_chunk': '#15803d',
})


LIGHT_STYLESHEET = _build_stylesheet({
    'window_bg': '#f4f4f5',
    'card_bg': '#ffffff',
    'recessed_bg': '#f4f4f5',
    'preview_bg': '#e4e4e7',
    'preview_border': '#d4d4d8',
    'text': '#27272a',
    'text_strong': '#18181b',
    'text_label': '#3f3f46',
    'text_muted': '#52525b',
    'border_subtle': '#e4e4e7',
    'border': '#d4d4d8',
    'border_focus': '#71717a',
    'checkbox_bg': '#ffffff',
    'checkbox_border': '#a1a1aa',
    'checkbox_checked_bg': '#18181b',
    'checkbox_checked_border': '#18181b',
    'input_bg': '#ffffff',
    'btn_bg': '#f4f4f5',
    'btn_hover_bg': '#e4e4e7',
    'btn_hover_border': '#a1a1aa',
    'btn_pressed_bg': '#d4d4d8',
    'btn_disabled_bg': '#f4f4f5',
    'btn_disabled_text': '#a1a1aa',
    'slider_groove': '#e4e4e7',
    'slider_sub': '#52525b',
    'slider_handle': '#18181b',
    'slider_handle_hover': '#09090b',
    'accent_green': '#16a34a',
    'progress_track': '#e4e4e7',
    'progress_chunk': '#4ade80',
})


def get_stylesheet(theme: str = 'dark') -> str:
    """Trả về chuỗi QSS tương ứng với chủ đề 'dark' hoặc 'light'."""
    return LIGHT_STYLESHEET if theme == 'light' else DARK_STYLESHEET
