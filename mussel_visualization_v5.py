"""Просмотр видеозаписей и результатов трекинга мидий.

Интерфейс на английском; комментарии на русском.
Это прототип: контуры объектов пока не сохраняются трекером, поэтому
слой Objects показывает центры и ID, а не полигональные контуры.
"""
import csv
import json
import math
from collections import defaultdict

from mussel_postprocessing_v5 import link_extras
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSlider, QVBoxLayout, QWidget, QGroupBox,
)

BACKGROUNDS = {
    "Light Gray": "#D3D3D3",
    "Dark Gray": "#606060",
    "Black": "#000000",
    "White": "#FFFFFF",
}
# Оттенки фона исключены из палитры треков.
PALETTE = [
    "#E53935", "#1E88E5", "#43A047", "#FB8C00", "#8E24AA",
    "#00897B", "#D81B60", "#3949AB", "#7CB342", "#F4511E",
    "#00ACC1", "#C0A000", "#6D4C41", "#AD1457", "#5E35B1",
]


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_experiment(folder):
    folder = Path(folder)
    metadata_path = folder / f"{folder.name} metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Experiment metadata not found:\n{metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    video = Path(metadata["video_path"])
    if not video.is_file():
        raise FileNotFoundError(f"Original video not found:\n{video}")
    tracks_path = folder / f"{folder.name}_edt.csv"
    if not tracks_path.is_file():
        tracks_path = folder / f"{folder.name} tracks.csv"
    summary_path = folder / f"{folder.name} frame_summary.csv"
    if not tracks_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Tracks or frame summary CSV not found.")
    tracks = defaultdict(dict)
    ids = set()
    for row in load_csv(tracks_path):
        frame = int(row["frame"])
        tid = int(row["track_id"])
        tracks[frame][tid] = (float(row["center_x_px"]), float(row["center_y_px"]))
        ids.add(tid)
    summaries = load_csv(summary_path)
    if not summaries:
        raise ValueError("Frame summary is empty.")
    frames = [int(row["frame"]) for row in summaries]
    if frames != list(range(frames[0], frames[0] + len(frames))):
        raise ValueError("Non-consecutive frame summary is not supported.")
    # В исправленном представлении обнаружения, получившие ID, уже не EXTRA.
    recovered_positions = defaultdict(list)
    if tracks_path.name.endswith('_edt.csv'):
        for row in load_csv(tracks_path):
            if row.get('id_source') == 'recovered':
                recovered_positions[int(row['frame'])].append(
                    (float(row['center_x_px']), float(row['center_y_px'])))
    extras = defaultdict(list)
    extra_path = folder / f"{folder.name} extra_detections.csv"
    if extra_path.is_file():
        # Используем ТОТ ЖЕ алгоритм нумерации E, что и постпроцессор v7.
        # Важно: нумеруем полный набор обнаружений до исключения восстановленных.
        all_extras = load_csv(extra_path)
        sequences = link_extras(all_extras, max_step=40.)
        for eid, sequence in sequences.items():
            for row in sequence:
                frame = int(row["frame"])
                x, y = float(row["center_x_px"]), float(row["center_y_px"])
                if any(abs(x-rx) < .011 and abs(y-ry) < .011
                       for rx, ry in recovered_positions.get(frame, [])):
                    continue
                extras[frame].append((x, y, f"E{eid}"))
    return metadata, video, tracks, frames, ids, extras, summaries


class VideoCanvas(QWidget):
    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.setMinimumSize(500, 370)

    def paintEvent(self, event):
        v = self.viewer
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#303030"))
        if v.frame_image is None:
            painter.end()
            return
        width, height = v.frame_width, v.frame_height
        scale = min(self.width() / width, self.height() / height)
        left = (self.width() - width * scale) / 2
        top = (self.height() - height * scale) / 2
        painter.save()
        painter.translate(left, top)
        painter.scale(scale, scale)
        if v.original.isChecked():
            painter.drawImage(0, 0, v.frame_image)
        else:
            painter.fillRect(0, 0, width, height, QColor(BACKGROUNDS[v.background.currentText()]))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        frame = v.frames[v.index]
        # Траектории строятся только по реально наблюдавшимся позициям.
        # Пропущенные кадры соединяются пунктиром между соседними наблюдениями.
        if v.trails.isChecked():
            for tid in sorted(v.ids):
                points = v.history[tid]
                color = QColor(PALETTE[(tid - 1) % len(PALETTE)])
                prev = None
                for f, point in points:
                    if f > frame:
                        break
                    if prev is not None:
                        previous_frame, previous_point = prev
                        pen = QPen(color, 2.5 / scale)
                        if f - previous_frame > 1:
                            pen.setStyle(Qt.PenStyle.DashLine)
                            pen.setDashPattern([5, 4])
                        painter.setPen(pen)
                        painter.drawLine(round(previous_point[0]), round(previous_point[1]),
                                         round(point[0]), round(point[1]))
                    prev = (f, point)
        current = v.tracks.get(frame, {})
        radius = max(5, round(5 / scale))
        groups = v.groups.get(frame, [])
        for g in groups:
            permanent = g['permanent'].lower() == 'true'
            if not (v.permanent_layer if permanent else v.temporary_layer).isChecked(): continue
            pts = [current[int(i)] for i in g['members'].split(';') if int(i) in current]
            if not pts: continue
            color = QColor('#00BFFF' if permanent else '#FFB000')
            painter.setPen(QPen(color, 3 / scale)); painter.setBrush(Qt.BrushStyle.NoBrush)
            xs,ys=zip(*pts); pad=radius*2
            painter.drawRoundedRect(round(min(xs)-pad),round(min(ys)-pad),round(max(xs)-min(xs)+2*pad),round(max(ys)-min(ys)+2*pad),pad,pad)
            painter.drawText(round(min(xs)-pad),round(min(ys)-pad-3),g['aggregate_id'])
        if v.meeting_layer.isChecked():
            painter.setPen(QPen(QColor('#E040FB'),2 / scale,Qt.PenStyle.DashLine))
            for m in v.meetings:
                if not int(m['start_frame']) <= frame <= int(m['end_frame']): continue
                a=int(float(m['id_a'])); point=current.get(a)
                if point is None: continue
                targets=[]
                if m['id_b'] and m['id_b'].lower()!='nan': targets=[int(float(m['id_b']))]
                else:
                    for g in groups:
                        if g['aggregate_id']==m['aggregate_id']: targets=[int(i) for i in g['members'].split(';')]
                visible=[current[i] for i in targets if i in current and i!=a]
                if visible:
                    target=min(visible,key=lambda q:math.dist(point,q))
                    painter.drawLine(round(point[0]),round(point[1]),round(target[0]),round(target[1]))
        if v.objects.isChecked():
            for tid, (x, y) in current.items():
                color = QColor(PALETTE[(tid - 1) % len(PALETTE)])
                painter.setPen(QPen(color, 2 / scale))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(round(x - radius), round(y - radius), radius * 2, radius * 2)
                font = QFont()
                font.setPixelSize(max(14, round(16 / scale)))
                font.setBold(True)
                painter.setFont(font)
                painter.drawText(round(x + radius + 3), round(y - radius - 3), str(tid))
        if v.extras_missing.isChecked():
            painter.setPen(QPen(QColor("#FF7F00"), 2.5 / scale))
            for x, y, extra_id in v.extras.get(frame, []):
                r = radius * 1.4
                painter.drawEllipse(round(x - r), round(y - r), round(2*r), round(2*r))
                painter.drawLine(round(x-r), round(y-r), round(x+r), round(y+r))
                painter.drawLine(round(x-r), round(y+r), round(x+r), round(y-r))
                if v.extra_labels.isChecked():
                    font = QFont()
                    font.setPixelSize(max(14, round(16 / scale)))
                    font.setBold(True)
                    painter.setFont(font)
                    painter.drawText(round(x + r + 3), round(y - r - 3), extra_id)
            # Для Missing показываем последнюю подтверждённую позицию ID.
            missing_ids = v.ids - current.keys()
            painter.setPen(QPen(QColor("#E53935"), 2 / scale, Qt.PenStyle.DashLine))
            for tid in sorted(missing_ids):
                last = v.last_position(tid, frame)
                if last is not None:
                    x, y = last
                    painter.drawEllipse(round(x-radius*1.5), round(y-radius*1.5),
                                        round(radius*3), round(radius*3))
        painter.restore()
        painter.end()


class VisualizationDialog(QDialog):
    def __init__(self, folder, parent=None):
        super().__init__(parent)
        self.folder = Path(folder)
        (self.metadata, self.video_path, self.tracks, self.frames,
         self.ids, self.extras, self.summaries) = read_experiment(folder)
        self.groups = defaultdict(list); self.meetings = []
        completed = sorted((self.folder/'Analysis').glob('*/summary.json'))
        if completed:
            analysis = completed[-1].parent
            for r in load_csv(analysis/'lifecycle/timeline.csv'):
                self.groups[int(r['frame'])].append(r)
            path = analysis/'patterns/meetings.csv'
            if path.exists(): self.meetings = load_csv(path)
        self.history = defaultdict(list)
        for frame in self.frames:
            for tid, point in self.tracks.get(frame, {}).items():
                self.history[tid].append((frame, point))
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise OSError(f"Cannot open original video:\n{self.video_path}")
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        profile = self.metadata.get("profile", {})
        if profile.get("mode", "Time-lapse") == "Time-lapse":
            self.interval = float(profile.get("capture_interval_s", 5))
        else:
            self.interval = 1 / self.fps if self.fps > 0 else 0
        self.frame_image = None
        self.index = 0
        self.playing = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self.setWindowTitle(f"Visualization — {self.folder.name}")
        self.resize(1250, 850)
        self.build_ui()
        self.seek(0)

    def build_ui(self):
        outer = QVBoxLayout(self)
        row = QHBoxLayout()
        self.canvas = VideoCanvas(self)
        row.addWidget(self.canvas, 1)
        right = QVBoxLayout()
        layers = QGroupBox("Display Layers")
        layer_layout = QVBoxLayout(layers)
        self.original = QCheckBox("Original video")
        self.original.setChecked(True)
        self.objects = QCheckBox("Objects")
        self.objects.setChecked(True)
        self.extras_missing = QCheckBox("Extras & Missing")
        self.extra_labels = QCheckBox("Show EXTRA IDs")
        self.extra_labels.setChecked(True)
        self.extra_labels.toggled.connect(self.canvas.update)
        self.trails = QCheckBox("Movement tracks")
        self.trails.setChecked(True)
        for checkbox in (self.original, self.objects, self.extras_missing, self.trails):
            checkbox.toggled.connect(self.canvas.update)
            layer_layout.addWidget(checkbox)
        layer_layout.addWidget(self.extra_labels)
        for attr,title,available in [('meeting_layer','Meetings',bool(self.meetings)),('temporary_layer','Temporary aggregates',bool(self.groups)),('permanent_layer','Permanent aggregates',bool(self.groups))]:
            checkbox = QCheckBox(title); setattr(self,attr,checkbox)
            checkbox.setEnabled(available); checkbox.toggled.connect(self.canvas.update)
            layer_layout.addWidget(checkbox)
        right.addWidget(layers)
        backgrounds = QGroupBox("Background Color")
        background_layout = QVBoxLayout(backgrounds)
        self.background = QComboBox()
        self.background.addItems(BACKGROUNDS.keys())
        self.background.setCurrentText("Light Gray")
        self.background.currentTextChanged.connect(self.canvas.update)
        background_layout.addWidget(self.background)
        right.addWidget(backgrounds)
        right.addWidget(QLabel(f"Experiment: {self.folder.name}"))
        right.addWidget(QLabel(f"Mussels: {self.metadata.get('mussel_count', '?')}"))
        right.addStretch()
        row.addLayout(right)
        outer.addLayout(row, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, len(self.frames) - 1)
        self.slider.valueChanged.connect(self.seek)
        outer.addWidget(self.slider)
        controls = QHBoxLayout()
        self.prev_button = QPushButton("◀ Frame")
        self.prev_button.clicked.connect(lambda: self.seek(self.index - 1))
        controls.addWidget(self.prev_button)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        self.next_button = QPushButton("Frame ▶")
        self.next_button.clicked.connect(lambda: self.seek(self.index + 1))
        controls.addWidget(self.next_button)
        controls.addWidget(QLabel("Speed"))
        self.speed = QComboBox()
        self.speed.addItems(["0.25×", "0.5×", "1×", "2×", "4×"])
        self.speed.setCurrentText("1×")
        self.speed.currentTextChanged.connect(self.update_timer)
        controls.addWidget(self.speed)
        controls.addStretch()
        self.position_label = QLabel()
        controls.addWidget(self.position_label)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        controls.addWidget(close)
        outer.addLayout(controls)

    def last_position(self, tid, frame):
        points = self.history[tid]
        for f, point in reversed(points):
            if f <= frame:
                return point
        return None

    def seek(self, index):
        index = max(0, min(int(index), len(self.frames)-1))
        frame = self.frames[index]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = self.cap.read()
        if not ok:
            self.pause()
            QMessageBox.warning(self, "Visualization", f"Cannot read frame {frame}.")
            return
        self.index = index
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        self.frame_image = QImage(image.data, w, h, image.strides[0],
                                  QImage.Format.Format_RGB888).copy()
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        t = frame * self.interval
        end = self.frames[-1] * self.interval
        self.position_label.setText(
            f"Frame {frame}  |  Experimental time: {t:g} / {end:g} s")
        self.canvas.update()

    def next_frame(self):
        if self.index >= len(self.frames)-1:
            self.pause()
            return
        self.seek(self.index+1)

    def update_timer(self, *_):
        if self.playing:
            speed = float(self.speed.currentText().replace("×", ""))
            # Частота предпросмотра не изменяет экспериментальную шкалу времени.
            self.timer.start(max(20, round(200 / speed)))

    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            if self.index >= len(self.frames)-1:
                self.seek(0)
            self.playing = True
            self.play_button.setText("Pause")
            self.update_timer()

    def pause(self):
        self.playing = False
        self.timer.stop()
        self.play_button.setText("Play")

    def closeEvent(self, event):
        self.pause()
        self.cap.release()
        super().closeEvent(event)

    def done(self, result):
        self.pause()
        self.cap.release()
        super().done(result)


def open_visualization(folder, parent=None):
    try:
        dialog = VisualizationDialog(folder, parent)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        QMessageBox.warning(parent, "Visualization", str(exc))
        return
    dialog.exec()
