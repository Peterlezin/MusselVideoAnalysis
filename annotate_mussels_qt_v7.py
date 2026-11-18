"""Редактор разметки мидий на PySide6. Интерфейс — только на английском."""
import json
import sys
import shutil
import re
import random
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal, QTimer
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget, QSizePolicy,
    QFileDialog, QSpinBox, QRadioButton, QButtonGroup, QTableWidget,
    QTableWidgetItem, QHeaderView, QDialogButtonBox, QAbstractItemView,
)

BASE = Path(__file__).resolve().parent
IMAGE_DIR = BASE / 'dataset' / 'images'
LABEL_DIR = BASE / 'dataset' / 'labels'
STATE_DIR = BASE / 'dataset' / 'annotation_state'
POOL_DIR = BASE / 'dataset' / 'training_pool'
POOL_IMAGES = POOL_DIR / 'images'
POOL_LABELS = POOL_DIR / 'labels'
POOL_MANIFEST = POOL_DIR / 'manifest.json'
IMPORT_MANIFEST = BASE / 'dataset' / 'import_manifest.json'
# Параметры обученной модели и тайлового распознавания.
MODEL_PATH = BASE / 'runs' / 'segment' / 'runs' / 'mussels' / 'tiles_v1' / 'weights' / 'best.pt'
TILE_SIZE = 640
TILE_OVERLAP = 128
CONFIDENCE = 0.25
DEVICE = '0'


def make_object(points, manual=False, excluded=False, edited=False):
    pts = np.asarray(points, dtype=np.int32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    contour = pts.reshape(-1, 1, 2)
    moments = cv2.moments(contour)
    if moments['m00']:
        center = [int(moments['m10'] / moments['m00']), int(moments['m01'] / moments['m00'])]
    else:
        center = np.mean(pts, axis=0).astype(int).tolist()
    return {'contour': pts, 'center': center, 'manual': manual,
            'excluded': excluded, 'edited': edited}


def tile_positions(length, tile=TILE_SIZE, overlap=TILE_OVERLAP):
    # Покрываем весь кадр, включая правую и нижнюю границы.
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return inter/(aa+bb-inter+1e-9)


def overlap_smaller(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return inter/(min(aa,bb)+1e-9)


class MusselDetector:
    """Один экземпляр YOLO на весь сеанс работы редактора."""
    def __init__(self):
        self.model = None

    def detect(self, image, roi):
        if self.model is None:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f'Model weights not found: {MODEL_PATH}')
            from ultralytics import YOLO
            self.model = YOLO(str(MODEL_PATH))
        h, w = image.shape[:2]
        rx, ry, rw, rh = [int(v) for v in roi]
        left, top = max(0,rx), max(0,ry)
        right, bottom = min(w,rx+rw), min(h,ry+rh)
        detections = []
        # Отбрасываем тайлы, не пересекающие ROI. Остальные подаются целиком:
        # обрезка по ROI до нейросети ухудшила бы распознавание у границ.
        for y in tile_positions(h):
            for x in tile_positions(w):
                cw, ch = min(TILE_SIZE,w-x), min(TILE_SIZE,h-y)
                if x >= right or y >= bottom or x+cw <= left or y+ch <= top:
                    continue
                crop = image[y:y+ch, x:x+cw]
                result = self.model.predict(crop, imgsz=TILE_SIZE, conf=CONFIDENCE,
                                            device=DEVICE, verbose=False)[0]
                if result.masks is None or result.boxes is None:
                    continue
                for polygon, conf in zip(result.masks.xy, result.boxes.conf.cpu().numpy()):
                    if len(polygon) < 3:
                        continue
                    points = polygon.astype(np.float32)+np.array([x,y],dtype=np.float32)
                    points[:,0] = np.clip(points[:,0],0,w-1)
                    points[:,1] = np.clip(points[:,1],0,h-1)
                    xmin,ymin = points.min(axis=0)
                    xmax,ymax = points.max(axis=0)
                    if xmax-xmin < 2 or ymax-ymin < 2:
                        continue
                    local = polygon
                    margin = 3
                    edge = bool(np.any(local[:,0]<=margin) or np.any(local[:,1]<=margin)
                                or np.any(local[:,0]>=cw-1-margin) or np.any(local[:,1]>=ch-1-margin))
                    detections.append({'points':points,'box':(float(xmin),float(ymin),float(xmax),float(ymax)),
                                       'confidence':float(conf),'edge':edge})
        # Сохраняем логику объединения из проверенного predict_mussels_tiled.py.
        detections.sort(key=lambda d:(not d['edge'],d['confidence']),reverse=True)
        kept=[]
        for det in detections:
            if not any(box_iou(det['box'], old['box'])>=0.5 or
                       overlap_smaller(det['box'],old['box'])>=0.75 for old in kept):
                kept.append(det)
        objects=[]
        for det in kept:
            obj=make_object(np.rint(det['points']).astype(np.int32))
            if obj is None:
                continue
            # ROI — фильтр по центру объекта, без искажения его контура.
            cx,cy=obj['center']
            if left <= cx < right and top <= cy < bottom:
                objects.append(obj)
        return sorted(objects,key=lambda o:(o['center'][1],o['center'][0]))


def qimage(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def poly_path(painter, points, color, width=2, fill=None):
    if len(points) < 3:
        return
    polygon = QPolygonF([QPointF(float(x), float(y)) for x, y in points])
    painter.setPen(QPen(QColor(color), width))
    painter.setBrush(QColor(fill) if fill else Qt.BrushStyle.NoBrush)
    painter.drawPolygon(polygon)


def near_segment(point, a, b):
    a, b, point = np.asarray(a, float), np.asarray(b, float), np.asarray(point, float)
    v = b - a
    t = float(np.clip(np.dot(point - a, v) / max(np.dot(v, v), 1e-9), 0, 1))
    return float(np.linalg.norm(point - (a + t * v)))


class ContourEditor(QDialog):
    """Отдельный редактор: вершины полигона и разрез по линии."""
    def __init__(self, image, obj, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Contour Editor')
        self.setMinimumSize(850, 650)
        self.image = image
        self.original = np.asarray(obj['contour'], np.int32).copy()
        self.points = self.original.copy()
        self.result = None
        self.mode = 'edit'
        self.cut_start = None
        self.drag_vertex = None
        self.selected_vertices = set()
        self.selection_start = None
        self.selection_end = None
        self.pan_start = None
        self.scale = 4.0
        self.center = np.mean(self.points, axis=0).astype(float)

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.edit_btn = QPushButton('Edit')
        self.split_btn = QPushButton('Split')
        self.reset_btn = QPushButton('Reset')
        self.apply_btn = QPushButton('Apply')
        self.cancel_btn = QPushButton('Cancel')
        for button in (self.edit_btn, self.split_btn, self.reset_btn, self.apply_btn, self.cancel_btn):
            bar.addWidget(button)
        layout.addLayout(bar)
        self.help = QLabel('Edit: drag points; Shift+drag: select points; Delete: remove selected; Esc: clear selection. Wheel: zoom; middle-drag: pan.')
        layout.addWidget(self.help)
        self.view = EditorCanvas(self)
        layout.addWidget(self.view, 1)
        self.view.setFocus()
        self.edit_btn.clicked.connect(lambda: self.set_mode('edit'))
        self.split_btn.clicked.connect(lambda: self.set_mode('split'))
        self.reset_btn.clicked.connect(self.reset)
        self.apply_btn.clicked.connect(self.apply)
        self.cancel_btn.clicked.connect(self.reject)

    def set_mode(self, mode):
        self.mode = mode
        self.cut_start = None
        self.selected_vertices.clear()
        self.selection_start = None
        self.selection_end = None
        self.help.setText('Split: click two boundary points across the joined object.' if mode == 'split'
                          else 'Edit: drag points; Shift+drag: select points; Delete: remove selected; Esc: clear selection. Wheel: zoom; middle-drag: pan.')
        self.view.update()

    def reset(self):
        self.points = self.original.copy()
        self.result = None
        self.cut_start = None
        self.selected_vertices.clear()
        self.selection_start = None
        self.selection_end = None
        self.view.update()

    def delete_selected_vertices(self):
        # Не допускаем вырождения замкнутого полигона.
        selected = sorted(self.selected_vertices)
        if not selected:
            return
        if len(self.points) - len(selected) < 3:
            QMessageBox.warning(self, 'Cannot delete', 'A contour must have at least three points.')
            return
        self.points = np.delete(self.points, selected, axis=0)
        self.selected_vertices.clear()
        self.result = None
        self.view.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete and self.mode == 'edit':
            self.delete_selected_vertices()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.selected_vertices:
            self.selected_vertices.clear()
            self.selection_start = None
            self.selection_end = None
            self.view.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def split(self, a, b):
        # Маска создаётся в локальном прямоугольнике для ускорения обработки.
        pts = np.asarray(self.points, np.int32)
        minx, miny = np.min(pts, axis=0) - 8
        maxx, maxy = np.max(pts, axis=0) + 9
        width, height = int(maxx - minx), int(maxy - miny)
        if width < 3 or height < 3:
            return
        mask = np.zeros((height, width), np.uint8)
        local = pts - [minx, miny]
        cv2.fillPoly(mask, [local], 255)
        p1 = tuple((np.asarray(a, int) - [minx, miny]).tolist())
        p2 = tuple((np.asarray(b, int) - [minx, miny]).tolist())
        # Продлеваем разрез на 10 пикселей за границы указанных точек.
        vec = np.asarray(p2, float) - np.asarray(p1, float)
        length = np.linalg.norm(vec)
        if length < 3:
            return
        vec /= length
        pa = tuple(np.rint(np.asarray(p1) - vec * 10).astype(int))
        pb = tuple(np.rint(np.asarray(p2) + vec * 10).astype(int))
        cv2.line(mask, pa, pb, 0, 2)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        components = sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
        if len(components) < 2 or stats[components[1], cv2.CC_STAT_AREA] < 15:
            QMessageBox.warning(self, 'Split failed', 'The cut did not divide the contour into two regions. Try boundary-to-boundary.')
            return
        result = []
        for component in components[:2]:
            part = np.uint8(labels == component) * 255
            contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea).reshape(-1, 2) + [minx, miny]
            if len(contour) < 3:
                return
            result.append(contour.astype(np.int32))
        self.result = result
        self.view.update()

    def apply(self):
        if self.mode == 'split':
            if self.result is None:
                QMessageBox.information(self, 'Split', 'Draw a successful split before applying.')
                return
        else:
            if len(self.points) < 3:
                return
            self.result = [self.points.copy()]
        self.accept()


class EditorCanvas(QWidget):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def to_screen(self, p):
        e = self.editor
        return QPointF((p[0] - e.center[0]) * e.scale + self.width() / 2,
                       (p[1] - e.center[1]) * e.scale + self.height() / 2)

    def to_image(self, p):
        e = self.editor
        return np.array([(p.x() - self.width() / 2) / e.scale + e.center[0],
                         (p.y() - self.height() / 2) / e.scale + e.center[1]])

    def paintEvent(self, event):
        e = self.editor
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#252525'))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        h, w = e.image.shape[:2]
        top_left = self.to_screen((0, 0))
        painter.drawImage(QRectF(top_left.x(), top_left.y(), w * e.scale, h * e.scale), qimage(e.image))
        painter.setPen(QPen(QColor('#00e5df'), 2))
        if e.result is not None and e.mode == 'split':
            for i, poly in enumerate(e.result):
                painter.setPen(QPen(QColor('#00e5df' if i == 0 else '#ffcc55'), 3))
                painter.drawPolygon(QPolygonF([self.to_screen(p) for p in poly]))
        else:
            painter.drawPolygon(QPolygonF([self.to_screen(p) for p in e.points]))
            if e.mode == 'edit':
                for i, p in enumerate(e.points):
                    pos = self.to_screen(p)
                    color = QColor('#ffcc55') if i in e.selected_vertices else QColor('white')
                    painter.fillRect(QRectF(pos.x()-5, pos.y()-5, 10, 10), color)
                if e.selection_start is not None and e.selection_end is not None:
                    a, b = e.selection_start, e.selection_end
                    rect = QRectF(QPointF(a.x(), a.y()), QPointF(b.x(), b.y())).normalized()
                    painter.setPen(QPen(QColor('#ffcc55'), 2, Qt.PenStyle.DashLine))
                    painter.setBrush(QColor(255, 204, 85, 35))
                    painter.drawRect(rect)
        if e.cut_start is not None:
            pos = self.to_screen(e.cut_start)
            painter.setPen(QPen(QColor('#ffcc55'), 2))
            painter.drawEllipse(pos, 5, 5)
        painter.end()

    def nearest_vertex(self, point):
        pts = self.editor.points
        d = np.linalg.norm(pts - point, axis=1)
        i = int(np.argmin(d))
        return i if d[i] * self.editor.scale < 13 else None

    def mousePressEvent(self, event):
        e = self.editor
        point = self.to_image(event.position())
        if event.button() == Qt.MouseButton.MiddleButton:
            e.pan_start = (event.position(), e.center.copy())
        elif e.mode == 'edit' and event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                e.selection_start = event.position()
                e.selection_end = event.position()
                e.drag_vertex = None
            else:
                e.drag_vertex = self.nearest_vertex(point)
                e.selected_vertices.clear()
                self.update()
        elif e.mode == 'edit' and event.button() == Qt.MouseButton.RightButton:
            i = self.nearest_vertex(point)
            if i is not None and len(e.points) > 3:
                e.points = np.delete(e.points, i, axis=0)
                self.update()
        elif e.mode == 'split' and event.button() == Qt.MouseButton.LeftButton:
            if e.cut_start is None:
                e.cut_start = point
                e.result = None
            else:
                e.split(e.cut_start, point)
                e.cut_start = None
            self.update()

    def mouseMoveEvent(self, event):
        e = self.editor
        if e.pan_start is not None:
            start, center = e.pan_start
            delta = event.position() - start
            e.center = center - np.array([delta.x(), delta.y()]) / e.scale
            self.update()
        elif e.selection_start is not None:
            e.selection_end = event.position()
            self.update()
        elif e.drag_vertex is not None:
            point = self.to_image(event.position())
            h, w = e.image.shape[:2]
            e.points[e.drag_vertex] = np.rint(np.clip(point, [0, 0], [w - 1, h - 1])).astype(int)
            self.update()

    def mouseReleaseEvent(self, event):
        e = self.editor
        if e.selection_start is not None and event.button() == Qt.MouseButton.LeftButton:
            e.selection_end = event.position()
            a, b = e.selection_start, e.selection_end
            xmin, xmax = sorted((a.x(), b.x()))
            ymin, ymax = sorted((a.y(), b.y()))
            e.selected_vertices = {
                i for i, p in enumerate(e.points)
                if xmin <= self.to_screen(p).x() <= xmax
                and ymin <= self.to_screen(p).y() <= ymax
            }
            e.selection_start = None
            e.selection_end = None
            self.setFocus()
            self.update()
        e.pan_start = None
        e.drag_vertex = None

    def mouseDoubleClickEvent(self, event):
        e = self.editor
        if e.mode != 'edit' or event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.to_image(event.position())
        distances = [near_segment(point, e.points[i], e.points[(i+1) % len(e.points)])
                     for i in range(len(e.points))]
        i = int(np.argmin(distances))
        if distances[i] * e.scale < 18:
            e.points = np.insert(e.points, i + 1, np.rint(point).astype(int), axis=0)
            self.update()

    def wheelEvent(self, event):
        e = self.editor
        anchor = self.to_image(event.position())
        e.scale = float(np.clip(e.scale * (1.2 if event.angleDelta().y() > 0 else 1 / 1.2), 0.5, 20))
        e.center = anchor - np.array([(event.position().x() - self.width()/2) / e.scale,
                                       (event.position().y() - self.height()/2) / e.scale])
        self.update()


class MainCanvas(QWidget):
    changed = Signal()
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.drag = None
        self.start = None
        self.old_roi = None
        self.add_start = None
        self.add_end = None
        self.pending_click = None
        self.zoom = 1.0
        self.pan = np.zeros(2, dtype=float)
        self.pan_start = None
        self.click_timer = QTimer(self)
        self.click_timer.setSingleShot(True)
        self.click_timer.timeout.connect(self.finish_single_click)

    def finish_single_click(self):
        i = self.pending_click
        self.pending_click = None
        if i is None or i >= len(self.owner.objects):
            return
        if not self.owner.objects[i]["manual"]:
            self.owner.objects[i]["excluded"] = not self.owner.objects[i]["excluded"]
        self.owner.selected = i
        self.owner.mark_modified()
        self.update()

    @property
    def fit_scale(self):
        if self.owner.image is None:
            return 1.0
        h, w = self.owner.image.shape[:2]
        return min(self.width() / w, self.height() / h, 1.0)

    @property
    def scale(self):
        return self.fit_scale * self.zoom

    def offset(self):
        h, w = self.owner.image.shape[:2]
        s = self.scale
        return ((self.width() - w*s)/2 + self.pan[0],
                (self.height() - h*s)/2 + self.pan[1])

    def image_pos(self, pos):
        ox, oy = self.offset()
        s = self.scale
        return np.array([(pos.x()-ox)/s, (pos.y()-oy)/s])

    def screen_pos(self, point):
        ox, oy = self.offset()
        return QPointF(float(point[0])*self.scale+ox, float(point[1])*self.scale+oy)

    def set_zoom(self, factor, anchor=None):
        # Удерживаем выбранную точку изображения на месте при изменении масштаба.
        if self.owner.image is None:
            return
        if anchor is None:
            anchor = QPointF(self.width()/2, self.height()/2)
        image_point = self.image_pos(anchor)
        new_zoom = float(np.clip(self.zoom * factor, 1.0, 12.0))
        self.zoom = new_zoom
        h, w = self.owner.image.shape[:2]
        s = self.scale
        self.pan = np.array([
            anchor.x() - image_point[0]*s - (self.width()-w*s)/2,
            anchor.y() - image_point[1]*s - (self.height()-h*s)/2
        ], dtype=float)
        if self.zoom <= 1.000001:
            self.pan[:] = 0
        self.update()

    def reset_view(self):
        self.zoom = 1.0
        self.pan[:] = 0
        self.update()

    def wheelEvent(self, event):
        if self.owner.image is None:
            return
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        self.set_zoom(factor, event.position())
        event.accept()

    def handle(self, p):
        x, y, w, h = self.owner.roi
        l, r, t, b = x, x+w, y, y+h
        tol = 7/self.scale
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

    def set_handle_cursor(self, handle):
        cursors = {
            'l': Qt.CursorShape.SizeHorCursor, 'r': Qt.CursorShape.SizeHorCursor,
            't': Qt.CursorShape.SizeVerCursor, 'b': Qt.CursorShape.SizeVerCursor,
            'tl': Qt.CursorShape.SizeFDiagCursor, 'br': Qt.CursorShape.SizeFDiagCursor,
            'tr': Qt.CursorShape.SizeBDiagCursor, 'bl': Qt.CursorShape.SizeBDiagCursor,
        }
        self.setCursor(QCursor(cursors.get(handle, Qt.CursorShape.ArrowCursor)))

    def paintEvent(self, event):
        o = self.owner
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#202020'))
        if o.image is None:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        h, w = o.image.shape[:2]
        ox, oy = self.offset()
        painter.drawImage(QRectF(ox, oy, w*self.scale, h*self.scale), qimage(o.image))
        for i, obj in enumerate(o.objects):
            color = '#ff4545' if obj['excluded'] else ('#00e5df' if obj['manual'] else '#48e46d')
            painter.setPen(QPen(QColor(color), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([self.screen_pos(p) for p in obj['contour']]))
            if i == o.selected:
                painter.setPen(QPen(QColor('white'), 2, Qt.PenStyle.DashLine))
                painter.drawPolygon(QPolygonF([self.screen_pos(p) for p in obj['contour']]))
            pos = self.screen_pos(obj['center']) + QPointF(7, -7)
            painter.setPen(QPen(QColor('black'), 4))
            painter.drawText(pos, str(i+1))
            painter.setPen(QPen(QColor(color), 1))
            painter.drawText(pos, str(i+1))
        x, y, rw, rh = o.roi
        p1, p2 = self.screen_pos((x, y)), self.screen_pos((x+rw, y+rh))
        painter.setPen(QPen(QColor('#ffe34d'), 2))
        painter.drawRect(QRectF(p1, p2))
        for px, py in ((x, y), (x+rw, y), (x, y+rh), (x+rw, y+rh)):
            p = self.screen_pos((px, py))
            painter.fillRect(QRectF(p.x()-4, p.y()-4, 8, 8), QColor('#ffe34d'))
        if self.add_start is not None and self.add_end is not None:
            painter.setPen(QPen(QColor('#00e5df'), 2))
            painter.drawRect(QRectF(self.screen_pos(self.add_start), self.screen_pos(self.add_end)).normalized())
        painter.end()

    def object_at(self, p):
        for i in reversed(range(len(self.owner.objects))):
            c = self.owner.objects[i]['contour'].reshape(-1, 1, 2)
            if cv2.pointPolygonTest(c, tuple(map(float, p)), False) >= 0:
                return i
        return None

    def mousePressEvent(self, event):
        if self.owner.image is None:
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan_start = (event.position(), self.pan.copy())
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            return
        p = self.image_pos(event.position())
        handle = self.handle(p)
        if event.button() == Qt.MouseButton.LeftButton:
            if handle:
                self.drag, self.start, self.old_roi = handle, p, self.owner.roi.copy()
            else:
                i = self.object_at(p)
                if i is not None:
                    self.pending_click = i
                    self.click_timer.start(QApplication.doubleClickInterval())
                else:
                    self.click_timer.stop()
                    self.pending_click = None
                    self.owner.selected = None
                    self.update()
        elif event.button() == Qt.MouseButton.RightButton and not handle:
            self.add_start = p
            self.add_end = p

    def mouseMoveEvent(self, event):
        if self.owner.image is None:
            return
        if self.pan_start is not None:
            start, initial_pan = self.pan_start
            delta = event.position() - start
            self.pan = initial_pan + np.array([delta.x(), delta.y()])
            self.update()
            return
        p = self.image_pos(event.position())
        if self.drag:
            x, y, w, h = self.old_roi
            l, r, t, b = x, x+w, y, y+h
            dx, dy = p-self.start
            H, W = self.owner.image.shape[:2]
            if 'l' in self.drag: l = np.clip(l+dx, 0, r-1)
            if 'r' in self.drag: r = np.clip(r+dx, l+1, W)
            if 't' in self.drag: t = np.clip(t+dy, 0, b-1)
            if 'b' in self.drag: b = np.clip(b+dy, t+1, H)
            self.owner.roi = [int(l), int(t), int(r-l), int(b-t)]
            self.update()
        elif self.add_start is not None:
            self.add_end = p
            self.update()
        else:
            self.set_handle_cursor(self.handle(p))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan_start = None
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
            return
        if self.drag:
            changed = self.old_roi != self.owner.roi
            self.drag = None
            if changed:
                self.owner.roi_changed()
            self.update()
        elif self.add_start is not None and event.button() == Qt.MouseButton.RightButton:
            self.add_end = self.image_pos(event.position())
            self.owner.add_rectangle(self.add_start, self.add_end)
            self.add_start = self.add_end = None
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.owner.image is None:
            return
        p = self.image_pos(event.position())
        if self.handle(p):
            return
        self.click_timer.stop()
        self.pending_click = None
        i = self.object_at(p)
        if i is not None:
            self.owner.selected = i
            self.owner.open_editor()


class VideoImportDialog(QDialog):
    """Выбор исходных роликов и количества кадров для каждой плотности."""
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Import Videos')
        self.resize(850, 620)
        self.root_dir = None
        self.groups = {}
        self.selection = []
        layout = QVBoxLayout(self)
        browse = QHBoxLayout()
        self.path_label = QLabel('Select archive root folder')
        choose = QPushButton('Browse...')
        choose.clicked.connect(self.browse)
        browse.addWidget(choose)
        browse.addWidget(self.path_label, 1)
        layout.addLayout(browse)
        opts = QHBoxLayout()
        opts.addWidget(QLabel('Videos per density:'))
        self.video_count = QSpinBox()
        self.video_count.setRange(1, 100)
        self.video_count.setValue(2)
        opts.addWidget(self.video_count)
        opts.addWidget(QLabel('Frames per video:'))
        self.frame_count = QSpinBox()
        self.frame_count.setRange(1, 30)
        self.frame_count.setValue(3)
        opts.addWidget(self.frame_count)
        self.random_radio = QRadioButton('Random')
        self.manual_radio = QRadioButton('Manual')
        self.random_radio.setChecked(True)
        opts.addWidget(self.random_radio)
        opts.addWidget(self.manual_radio)
        opts.addStretch()
        layout.addLayout(opts)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Density', 'Available videos', 'Previously imported', 'Selected'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table)
        self.details = QLabel('No videos selected')
        layout.addWidget(self.details)
        self.video_count.valueChanged.connect(self.refresh)
        self.frame_count.valueChanged.connect(self.refresh)
        self.random_radio.toggled.connect(self.refresh)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.prepare)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, 'Select archive root')
        if not folder:
            return
        self.root_dir = Path(folder)
        self.path_label.setText(str(self.root_dir))
        self.groups = {}
        for path in sorted(self.root_dir.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ('.mp4', '.mov', '.avi', '.mkv'):
                continue
            try:
                rel = path.relative_to(self.root_dir)
            except ValueError:
                continue
            if len(rel.parts) < 2:
                continue
            # Плотность берётся из первой папки внутри корня архива.
            match = re.match(r'^\s*0*(\d+)', rel.parts[0])
            if match:
                density = int(match.group(1))
                self.groups.setdefault(density, []).append(path)
        self.refresh()

    def refresh(self, *args):
        imported = read_import_manifest().get('videos', {})
        self.table.setRowCount(len(self.groups))
        total = 0
        for row, (density, paths) in enumerate(sorted(self.groups.items())):
            unseen = [p for p in paths if str(p.resolve()) not in imported]
            count = min(len(unseen), self.video_count.value())
            total += count
            for col, value in enumerate((density, len(paths), len(paths)-len(unseen), count)):
                self.table.setItem(row, col, QTableWidgetItem(str(value)))
        self.details.setText(f'New videos: {total} | Frames to extract: {total*self.frame_count.value()}')

    def prepare(self):
        if not self.groups:
            QMessageBox.warning(self, 'No videos', 'Select an archive folder containing density subfolders.')
            return
        imported = read_import_manifest().get('videos', {})
        selected = []
        for density, paths in sorted(self.groups.items()):
            candidates = [p for p in paths if str(p.resolve()) not in imported]
            limit = min(len(candidates), self.video_count.value())
            if self.manual_radio.isChecked() and candidates:
                # Ручной выбор из списка имён, без переименования исходников.
                dialog = ManualVideoDialog(self, density, candidates, limit)
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return
                chosen = dialog.chosen()
            else:
                # Воспроизводимая случайная выборка для конкретной плотности.
                rng = random.Random(20261114 + density)
                chosen = rng.sample(candidates, limit) if limit else []
            selected.extend((density, p) for p in chosen)
        if not selected:
            QMessageBox.information(self, 'Nothing to import', 'No new videos available.')
            return
        frames = len(selected)*self.frame_count.value()
        answer = QMessageBox.question(self, 'Confirm import',
            f'Import {len(selected)} videos and extract up to {frames} frames?')
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.selection = selected
        self.accept()


class ManualVideoDialog(QDialog):
    def __init__(self, parent, density, paths, limit):
        super().__init__(parent)
        self.setWindowTitle(f'Select videos - density {density}')
        self.resize(650, 420)
        self.limit = limit
        self.paths = paths
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f'Select up to {limit} videos (Ctrl+click for multiple):'))
        from PySide6.QtWidgets import QListWidget
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for path in paths:
            self.list_widget.addItem(str(path))
        layout.addWidget(self.list_widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def validate(self):
        if len(self.list_widget.selectedItems()) > self.limit:
            QMessageBox.warning(self, 'Too many videos', f'Select no more than {self.limit} videos.')
            return
        self.accept()

    def chosen(self):
        return [Path(item.text()) for item in self.list_widget.selectedItems()]


def read_import_manifest():
    if not IMPORT_MANIFEST.exists():
        return {'version': 1, 'videos': {}, 'frames': {}}
    data = json.loads(IMPORT_MANIFEST.read_text(encoding='utf-8'))
    if not isinstance(data.get('videos'), dict) or not isinstance(data.get('frames'), dict):
        raise ValueError('Invalid import manifest')
    return data


def extract_video_frames(density, video_path, count, manifest):
    """Извлечение кадров без изменения видео, с записью происхождения."""
    source = str(video_path.resolve())
    if source in manifest['videos']:
        return 0
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise OSError(f'Cannot open video: {source}')
    written = []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if total <= 0 or fps <= 0:
            raise ValueError(f'Invalid video metadata: {video_path.name}')
        # Точки в центрах равных временных интервалов.
        positions = sorted(set(min(total-1, int(total*(i+0.5)/count)) for i in range(count)))
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        # Хэш пути защищает от совпадения имён в разных папках.
        source_id = hashlib.sha1(source.lower().encode('utf-8')).hexdigest()[:10]
        for frame_no in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, image = capture.read()
            if not ok:
                raise OSError(f'Cannot read frame {frame_no} from {video_path.name}')
            name = f'{video_path.stem}_{source_id}_frame_{frame_no:07d}.png'
            destination = IMAGE_DIR / name
            if not destination.exists():
                if not cv2.imwrite(str(destination), image):
                    raise OSError(f'Cannot write image: {destination}')
            written.append(name)
            manifest['frames'][name] = {
                'source_video': video_path.name,
                'source_path': source,
                'source_folder': video_path.parent.name,
                'density': density,
                'frame_index': frame_no,
                'time_seconds': frame_no/fps,
                'fps': fps,
            }
        manifest['videos'][source] = {
            'source_video': video_path.name,
            'source_folder': video_path.parent.name,
            'density': density,
            'frames': written,
        }
    finally:
        capture.release()
    return len(written)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Mussel Annotation - YOLO')
        self.images = sorted(IMAGE_DIR.glob('*.png'))
        self.index = 0
        self.image = None
        self.roi = None
        self.last_roi = None
        self.objects = []
        self.selected = None
        self.modified = False
        self.save_message = None
        self.detector = MusselDetector()
        self.setMinimumSize(950, 750)
        self.resize(1280, 960)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        bar = QHBoxLayout()
        for name, fn in [('Previous', lambda: self.change_frame(-1)),
                         ('Next', lambda: self.change_frame(1)),
                         ('Edit selected', self.open_editor),
                         ('Delete manual', self.delete_manual),
                         ('Detect YOLO', self.detect_yolo),
                         ('Save', self.save_all),
                         ('Import Videos', self.import_videos)]:
            btn = QPushButton(name)
            btn.setFixedHeight(28)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(fn)
            bar.addWidget(btn)
        bar.addStretch(1)
        for label, callback in [
            ('+', lambda: self.canvas.set_zoom(1.25)),
            ('-', lambda: self.canvas.set_zoom(1/1.25)),
            ('Fit', lambda: self.canvas.reset_view())
        ]:
            button = QPushButton(label)
            button.setFixedSize(42, 28)
            button.clicked.connect(callback)
            bar.addWidget(button)
        layout.addLayout(bar)
        self.canvas = MainCanvas(self)
        layout.addWidget(self.canvas, 1)
        self.info = QLabel('Left click: exclude / select | Double click: edit | Right drag: add | Wheel: zoom | Middle drag: pan | Fit: reset | Ctrl+S: save | Arrows: frames')
        layout.addWidget(self.info)
        self.statusBar().showMessage('Ready')
        if self.images:
            self.load_frame()
        else:
            QMessageBox.warning(self, 'No images', f'No PNG files found in {IMAGE_DIR}')

    def import_videos(self):
        dialog = VideoImportDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            manifest = read_import_manifest()
            imported_frames = 0
            errors = []
            for density, path in dialog.selection:
                try:
                    imported_frames += extract_video_frames(density, path, dialog.frame_count.value(), manifest)
                    # Записываем после каждого успешного ролика, чтобы не потерять прогресс.
                    IMPORT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
                    temp = IMPORT_MANIFEST.with_suffix('.json.tmp')
                    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
                    temp.replace(IMPORT_MANIFEST)
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
            self.images = sorted(IMAGE_DIR.glob('*.png'))
            if self.image is None and self.images:
                self.index = 0
                self.load_frame()
            elif self.image is not None:
                self.update_status()
            message = f'Imported {imported_frames} frames. Total images: {len(self.images)}.'
            if errors:
                message += '\n\nErrors:\n' + '\n'.join(errors[:10])
            QMessageBox.information(self, 'Import completed', message)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, 'Import failed', str(exc))

    def state_path(self):
        return STATE_DIR / (self.images[self.index].stem + '.json')

    def label_path(self):
        return LABEL_DIR / (self.images[self.index].stem + '.txt')

    def load_frame(self):
        self.image = cv2.imread(str(self.images[self.index]))
        if self.image is None:
            QMessageBox.warning(self, 'Read error', self.images[self.index].name)
            return
        H, W = self.image.shape[:2]
        self.roi = self.last_roi.copy() if self.last_roi else [0, 0, W, H]
        x, y, w, h = self.roi
        x, y = max(0, min(x, W-1)), max(0, min(y, H-1))
        self.roi = [x, y, max(1, min(w, W-x)), max(1, min(h, H-y))]
        self.objects = []
        path = self.state_path()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                self.roi = data['roi']
                for entry in data['objects']:
                    obj = make_object(entry['contour'], entry.get('manual', False),
                                      entry.get('excluded', False), entry.get('edited', False))
                    if obj:
                        self.objects.append(obj)
            except (OSError, KeyError, TypeError, ValueError) as ex:
                QMessageBox.warning(self, 'State error', str(ex))
                self.objects = []
        else:
            self.objects = []
        # Только новые кадры распознаём автоматически. Сохранённая ручная
        # разметка всегда имеет приоритет, даже если в ней ноль объектов.
        needs_detection = not path.exists()
        self.last_roi = self.roi.copy()
        self.selected = None
        self.modified = False
        self.save_message = None
        self.update_status()
        self.canvas.update()
        if needs_detection:
            self.detect_yolo(confirm=False)

    def mark_modified(self):
        self.modified = True
        self.save_message = None
        self.update_status()

    def update_status(self):
        accepted = sum(not obj['excluded'] for obj in self.objects)
        prefix = self.save_message if self.save_message else ('Unsaved changes | ' if self.modified else '')
        self.statusBar().showMessage(
            f'{prefix}{self.images[self.index].name} | Frame {self.index+1}/{len(self.images)} | '
            f'Objects {len(self.objects)} | Accepted {accepted} | Selected {self.selected+1 if self.selected is not None else "none"}'
        )

    def save_state(self):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        data = {'image': self.images[self.index].name, 'roi': self.roi,
                'objects': [{'contour': o['contour'].tolist(), 'center': o['center'],
                             'excluded': o['excluded'], 'manual': o['manual'], 'edited': o['edited']}
                            for o in self.objects]}
        self.state_path().write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    def register_training_frame(self, count):
        """Подтверждённый кадр: изображение, YOLO-разметка и запись в реестре."""
        POOL_IMAGES.mkdir(parents=True, exist_ok=True)
        POOL_LABELS.mkdir(parents=True, exist_ok=True)
        image_name = self.images[self.index].name
        stem = self.images[self.index].stem
        source_video = stem.split('_frame_')[0] if '_frame_' in stem else stem

        # Реестр хранит исходный ролик для последующего разделения train/val.
        if POOL_MANIFEST.exists():
            manifest = json.loads(POOL_MANIFEST.read_text(encoding='utf-8'))
        else:
            manifest = {'version': 1, 'frames': {}}
        if not isinstance(manifest.get('frames'), dict):
            raise ValueError('Invalid training pool manifest')

        destination_image = POOL_IMAGES / image_name
        destination_label = POOL_LABELS / (stem + '.txt')
        # Изображение копируем только один раз; разметку обновляем при каждом Save.
        if not destination_image.exists():
            shutil.copy2(self.images[self.index], destination_image)
        shutil.copy2(self.label_path(), destination_label)

        import_info = read_import_manifest().get('frames', {}).get(image_name, {})
        manifest['frames'][image_name] = {
            'source_video': import_info.get('source_video', source_video),
            'source_path': import_info.get('source_path'),
            'density': import_info.get('density'),
            'frame_index': import_info.get('frame_index'),
            'time_seconds': import_info.get('time_seconds'),
            'image': f'images/{image_name}',
            'label': f'labels/{destination_label.name}',
            'objects': count,
            'updated_utc': datetime.now(timezone.utc).isoformat(),
        }
        # Сначала пишем временный реестр, затем заменяем основной.
        temporary = POOL_MANIFEST.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(POOL_MANIFEST)
        return len(manifest['frames'])

    def save_all(self):
        if self.image is None:
            return
        try:
            self.save_state()
            LABEL_DIR.mkdir(parents=True, exist_ok=True)
            H, W = self.image.shape[:2]
            lines = []
            for o in self.objects:
                if o['excluded']:
                    continue
                contour = o['contour'].reshape(-1, 1, 2)
                eps = 0.002 * cv2.arcLength(contour, True)
                poly = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
                if len(poly) < 3:
                    continue
                coords = ' '.join(f'{float(v):.6f}' for p in poly for v in (p[0]/W, p[1]/H))
                lines.append('0 ' + coords)
            self.label_path().write_text('\n'.join(lines), encoding='utf-8')
            pool_count = self.register_training_frame(len(lines))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as ex:
            QMessageBox.critical(self, 'Save failed', str(ex))
            self.statusBar().showMessage('Save failed')
            return False
        self.modified = False
        self.save_message = (f'Saved {len(lines)} objects | Training pool: {pool_count} frames | '
                             f'JSON: {self.state_path().name} | YOLO: {self.label_path().name} | ')
        self.update_status()
        return True

    def confirm_unsaved(self):
        # Save сохраняет разметку; Discard ничего не записывает; Cancel отменяет действие.
        if not self.modified:
            return True
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle('Unsaved changes')
        dialog.setText('Save changes to this frame before continuing?')
        dialog.setStandardButtons(
            QMessageBox.StandardButton.Save |
            QMessageBox.StandardButton.Discard |
            QMessageBox.StandardButton.Cancel
        )
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        choice = dialog.exec()
        if choice == QMessageBox.StandardButton.Cancel:
            return False
        if choice == QMessageBox.StandardButton.Save:
            return self.save_all() is True
        return choice == QMessageBox.StandardButton.Discard

    def change_frame(self, step):
        next_index = self.index + step
        if not 0 <= next_index < len(self.images):
            return
        if not self.confirm_unsaved():
            return
        self.last_roi = self.roi.copy()
        self.index = next_index
        self.load_frame()
        self.canvas.reset_view()

    def roi_changed(self):
        # Не уничтожаем ручные исправления при изменении рамки ROI.
        # Пересчёт запускается отдельно кнопкой Detect YOLO.
        self.last_roi = self.roi.copy()
        self.mark_modified()
        self.statusBar().showMessage('ROI updated. Click Detect YOLO to refresh detections.')
        self.canvas.update()

    def detect_yolo(self, confirm=True):
        if self.image is None:
            return
        if confirm and self.objects:
            reply = QMessageBox.question(
                self, 'Replace detections',
                'Replace ALL contours on this frame with new YOLO detections? Manual edits will be lost. Saved training labels will not change until Save.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes:
                return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.statusBar().showMessage('YOLO detection in progress...')
        QApplication.processEvents()
        try:
            found = self.detector.detect(self.image, self.roi)
        except Exception as exc:
            QMessageBox.critical(self, 'YOLO detection failed', str(exc))
            self.statusBar().showMessage('YOLO detection failed')
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.objects = found
        self.selected = None
        self.mark_modified()
        self.statusBar().showMessage(f'YOLO detected {len(found)} objects. Review and Save to confirm.')
        self.canvas.update()

    def add_rectangle(self, a, b):
        H, W = self.image.shape[:2]
        x, y, rw, rh = self.roi
        x1 = max(x, int(min(a[0], b[0])), 0)
        y1 = max(y, int(min(a[1], b[1])), 0)
        x2 = min(x+rw, int(max(a[0], b[0])), W)
        y2 = min(y+rh, int(max(a[1], b[1])), H)
        if x2-x1 < 5 or y2-y1 < 5:
            return
        # Ручное добавление без порогового алгоритма: прямоугольник можно
        # затем точно подогнать в Contour Editor, добавляя вершины.
        contour = np.array([[x1,y1],[x2-1,y1],[x2-1,y2-1],[x1,y2-1]], dtype=np.int32)
        obj = make_object(contour, manual=True)
        if obj is None:
            return
        for existing in self.objects:
            if cv2.pointPolygonTest(existing['contour'].reshape(-1, 1, 2),
                                    tuple(map(float, obj['center'])), False) >= 0:
                QMessageBox.information(self, 'Add object', 'An object already exists here.')
                return
        self.objects.append(obj)
        self.selected = len(self.objects)-1
        self.mark_modified()
        self.canvas.update()

    def delete_manual(self):
        i = self.selected
        if i is not None and self.objects[i]['manual']:
            del self.objects[i]
            self.selected = None
            self.mark_modified()
            self.canvas.update()

    def open_editor(self):
        i = self.selected
        if i is None or i >= len(self.objects):
            return
        original = self.objects[i]
        editor = ContourEditor(self.image, original, self)
        if editor.exec() != QDialog.DialogCode.Accepted or editor.result is None:
            return
        replacement = []
        for poly in editor.result:
            obj = make_object(poly, manual=original['manual'],
                              excluded=original['excluded'], edited=True)
            if obj:
                replacement.append(obj)
        if not replacement:
            return
        if len(replacement) == 2:
            # Результат Split — две независимые вручную исправленные маски.
            for obj in replacement:
                obj['edited'] = True
        self.objects[i:i+1] = replacement
        self.selected = i
        self.mark_modified()
        self.canvas.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_S and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.save_all()
        elif event.key() == Qt.Key.Key_Delete:
            self.delete_manual()
        elif event.key() == Qt.Key.Key_Right:
            self.change_frame(1)
        elif event.key() == Qt.Key.Key_Left:
            self.change_frame(-1)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.confirm_unsaved():
            event.accept()
        else:
            event.ignore()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
