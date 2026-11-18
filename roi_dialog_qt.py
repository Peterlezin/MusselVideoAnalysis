"""Диалог выбора ROI по образцу редактора разметки мидий (PySide6)."""
import numpy as np
import cv2
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication, QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QWidget


class RoiCanvas(QWidget):
    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.setMouseTracking(True)
        self.drag = None
        self.anchor = None
        self.original = None
        self.new_start = None
        self.new_end = None

    def mapping(self):
        h, w = self.dialog.frame.shape[:2]
        scale = min(self.width() / w, self.height() / h)
        return scale, (self.width() - w * scale) / 2, (self.height() - h * scale) / 2

    def to_image(self, p):
        scale, ox, oy = self.mapping()
        h, w = self.dialog.frame.shape[:2]
        return np.array([np.clip((p.x() - ox) / scale, 0, w),
                         np.clip((p.y() - oy) / scale, 0, h)], dtype=float)

    def to_screen(self, x, y):
        scale, ox, oy = self.mapping()
        return QPointF(ox + x * scale, oy + y * scale)

    def handle(self, p):
        x, y, w, h = self.dialog.roi
        l, r, t, b = x, x+w, y, y+h
        scale, _, _ = self.mapping()
        tol = 9 / scale
        L, R, T, B = abs(p[0]-l) <= tol, abs(p[0]-r) <= tol, abs(p[1]-t) <= tol, abs(p[1]-b) <= tol
        if L and T: return 'tl'
        if R and T: return 'tr'
        if L and B: return 'bl'
        if R and B: return 'br'
        if L and t-tol <= p[1] <= b+tol: return 'l'
        if R and t-tol <= p[1] <= b+tol: return 'r'
        if T and l-tol <= p[0] <= r+tol: return 't'
        if B and l-tol <= p[0] <= r+tol: return 'b'
        return None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#202020'))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = self.dialog.frame
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
        painter.drawImage(QRectF(self.to_screen(0, 0), self.to_screen(w, h)), image)
        x, y, rw, rh = self.dialog.roi
        painter.setPen(QPen(QColor('#ffe34d'), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(self.to_screen(x, y), self.to_screen(x+rw, y+rh)))
        for px, py in ((x,y), (x+rw,y), (x,y+rh), (x+rw,y+rh)):
            p = self.to_screen(px, py)
            painter.fillRect(QRectF(p.x()-4, p.y()-4, 8, 8), QColor('#ffe34d'))
        if self.new_start is not None and self.new_end is not None:
            painter.setPen(QPen(QColor('#00e5df'), 2, Qt.PenStyle.DashLine))
            a, b = self.new_start, self.new_end
            painter.drawRect(QRectF(self.to_screen(*a), self.to_screen(*b)).normalized())
        painter.end()

    def mousePressEvent(self, event):
        p = self.to_image(event.position())
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.handle(p)
            if handle:
                self.drag, self.anchor, self.original = handle, p, self.dialog.roi.copy()
        elif event.button() == Qt.MouseButton.RightButton:
            self.new_start = p
            self.new_end = p

    def mouseMoveEvent(self, event):
        p = self.to_image(event.position())
        if self.drag:
            x, y, w, h = self.original
            l, r, t, b = float(x), float(x+w), float(y), float(y+h)
            dx, dy = p - self.anchor
            H, W = self.dialog.frame.shape[:2]
            if 'l' in self.drag: l = np.clip(l+dx, 0, r-1)
            if 'r' in self.drag: r = np.clip(r+dx, l+1, W)
            if 't' in self.drag: t = np.clip(t+dy, 0, b-1)
            if 'b' in self.drag: b = np.clip(b+dy, t+1, H)
            self.dialog.roi = [round(l), round(t), max(1,round(r)-round(l)), max(1,round(b)-round(t))]
            self.update()
        elif self.new_start is not None:
            self.new_end = p
            self.update()
        else:
            cursors = {'l':Qt.CursorShape.SizeHorCursor,'r':Qt.CursorShape.SizeHorCursor,
                       't':Qt.CursorShape.SizeVerCursor,'b':Qt.CursorShape.SizeVerCursor,
                       'tl':Qt.CursorShape.SizeFDiagCursor,'br':Qt.CursorShape.SizeFDiagCursor,
                       'tr':Qt.CursorShape.SizeBDiagCursor,'bl':Qt.CursorShape.SizeBDiagCursor}
            self.setCursor(QCursor(cursors.get(self.handle(p), Qt.CursorShape.ArrowCursor)))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = None
            self.anchor = None
            self.original = None
        elif event.button() == Qt.MouseButton.RightButton and self.new_start is not None:
            a, b = self.new_start, self.to_image(event.position())
            l, r = sorted((round(a[0]), round(b[0])))
            t, bottom = sorted((round(a[1]), round(b[1])))
            if r-l >= 10 and bottom-t >= 10:
                self.dialog.roi = [l, t, r-l, bottom-t]
            self.new_start = self.new_end = None
            self.update()


class RoiDialog(QDialog):
    def __init__(self, frame, roi):
        super().__init__()
        self.frame = frame
        self.roi = list(roi)
        self.setWindowTitle('Select ROI')
        self.resize(1200, 850)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Drag yellow edges/corners to resize. Right-drag to draw a new ROI.'))
        self.canvas = RoiCanvas(self)
        layout.addWidget(self.canvas, 1)
        buttons = QHBoxLayout()
        reset = QPushButton('Full Frame')
        reset.clicked.connect(self.reset)
        buttons.addWidget(reset)
        buttons.addStretch()
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        confirm = QPushButton('Confirm ROI')
        confirm.clicked.connect(self.accept)
        confirm.setDefault(True)
        buttons.addWidget(confirm)
        layout.addLayout(buttons)

    def reset(self):
        h, w = self.frame.shape[:2]
        self.roi = [0, 0, w, h]
        self.canvas.update()


def choose_roi_qt(frame, initial_roi):
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication([])
    dialog = RoiDialog(frame, initial_roi)
    result = dialog.exec()
    roi = tuple(dialog.roi) if result == QDialog.DialogCode.Accepted else None
    dialog.close()
    if owns_app:
        app.quit()
    return roi
