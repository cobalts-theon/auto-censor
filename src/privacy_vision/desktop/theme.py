"""Giao diện và biểu tượng đồ họa (Theme & Icons) cho PrivacyVision Desktop.

Cung cấp bảng mã định kiểu nền tối hiện đại (Dark Theme QSS) và cơ chế tải biểu tượng thông minh:
ưu tiên biểu tượng chủ đề hệ điều hành, fallback sang chuẩn QStyle và tự vẽ vector với QPainter.
"""
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import (
    QIcon, QPixmap, QPainter, QColor, QPen, QBrush, QPolygonF
)
from PySide6.QtWidgets import QApplication, QStyle


def get_icon(name: str) -> QIcon:
    """Vẽ biểu tượng vector đơn sắc theo đúng màu chữ giao diện (#e4e4e7)."""
    fg = QColor('#e4e4e7')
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
    p.end()
    return QIcon(pix)


DARK_STYLESHEET = """
QMainWindow {
    background-color: #121214;
    color: #f4f4f5;
}
QWidget {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    color: #e4e4e7;
}
QGroupBox {
    border: 1px solid #27272a;
    border-radius: 8px;
    margin-top: 8px;
    padding-top: 10px;
    font-weight: 600;
    color: #f4f4f5;
    background-color: #18181b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: #18181b;
    color: #f4f4f5;
}
QLabel {
    color: #d4d4d8;
}
QCheckBox {
    color: #f4f4f5;
    spacing: 7px;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid #52525b;
    background: #27272a;
}
QCheckBox::indicator:checked {
    background: #e4e4e7;
    border-color: #f4f4f5;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #27272a;
    color: #f4f4f5;
    border: 1px solid #3f3f46;
    border-radius: 6px;
    padding: 4px 8px;
    min-height: 24px;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #71717a;
}
QComboBox::drop-down {
    border: none;
    padding-right: 6px;
}
QPushButton {
    background-color: #27272a;
    color: #f4f4f5;
    border: 1px solid #3f3f46;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
    min-height: 26px;
}
QPushButton:hover {
    background-color: #3f3f46;
    border-color: #52525b;
}
QPushButton:pressed {
    background-color: #18181b;
}
QPushButton:disabled {
    background-color: #18181b;
    color: #52525b;
    border-color: #27272a;
}
QSlider::groove:horizontal {
    border: 1px solid #3f3f46;
    height: 6px;
    background: #27272a;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #71717a;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f4f4f5;
    border: 1px solid #71717a;
    width: 14px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
}
"""
