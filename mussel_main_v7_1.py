"""Главное окно MusselVideoAnalysis, версия 0.4 (PySide6).

Главный модуль с запуском трекера, обработкой прерываний и таблицей Tracks Viewer.
Комментарии в коде на русском; весь интерфейс — на английском.
"""
import json
import csv
import shutil
import os
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QProcess, QTimer
from PySide6.QtGui import QAction, QDoubleValidator
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView, QProgressBar, QInputDialog,
)

APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = APP_DIR / 'mussel_main_settings.json'
INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def read_json(path, fallback=None):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else (fallback or {})
    except (OSError, ValueError):
        return fallback or {}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def safe_name(text):
    text = text.strip()
    return bool(text and text not in ('.', '..') and not INVALID.search(text) and not text.endswith(('.', ' ')))


def discover_series(root):
    root = Path(root)
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def discover_experiments(root):
    """Реестр не используется: каждый вызов перечитывает диск."""
    result = []
    root = Path(root)
    if not root.is_dir():
        return result
    for series in sorted(root.iterdir()):
        if not series.is_dir():
            continue
        for folder in sorted(series.iterdir()):
            if not folder.is_dir():
                continue
            metadata = folder / f'{folder.name} metadata.json'
            if metadata.is_file():
                record = read_json(metadata)
                if record:
                    result.append((folder, record))
    return result


class SettingsDialog(QDialog):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Settings')
        self.setMinimumWidth(550)
        profile = config.get('profile', {})
        layout = QVBoxLayout(self)
        folder_group = QGroupBox('Working Data Directory')
        folder_row = QHBoxLayout(folder_group)
        self.folder = QLineEdit(config.get('data_directory', ''))
        folder_row.addWidget(self.folder)
        browse = QPushButton('Browse...')
        browse.clicked.connect(self.browse)
        folder_row.addWidget(browse)
        layout.addWidget(folder_group)

        group = QGroupBox('Experiment Profile')
        form = QFormLayout(group)
        self.mode = QComboBox()
        self.mode.addItems(['Time-lapse', 'Continuous'])
        self.mode.setCurrentText(profile.get('mode', 'Time-lapse'))
        form.addRow('Video mode', self.mode)
        self.interval = QLineEdit(str(profile.get('capture_interval_s', 5)))
        self.interval.setValidator(QDoubleValidator(0.000001, 1e12, 6, self))
        form.addRow('Capture interval (s)', self.interval)
        self.width = QLineEdit(str(profile.get('aquarium_width_mm', 1000)))
        self.height = QLineEdit(str(profile.get('aquarium_height_mm', 1000)))
        self.shell = QLineEdit(str(profile.get('mean_shell_length_mm', 22)))
        for label, widget in [('Aquarium width (mm)', self.width), ('Aquarium height (mm)', self.height), ('Mean shell length (mm)', self.shell)]:
            widget.setValidator(QDoubleValidator(0.000001, 1e12, 6, self))
            form.addRow(label, widget)
        layout.addWidget(group)
        self.mode.currentTextChanged.connect(self.sync_mode)
        self.sync_mode()

        row = QHBoxLayout()
        load = QPushButton('Load Profile...')
        load.clicked.connect(self.load_profile)
        row.addWidget(load)
        save = QPushButton('Save Profile...')
        save.clicked.connect(self.save_profile)
        row.addWidget(save)
        calibrate = QPushButton('Calibrate')
        calibrate.setEnabled(False)
        row.addWidget(calibrate)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.profile = profile
        options = QFormLayout()
        self.language = QComboBox(); self.language.addItems(["English", "Russian"]); self.language.setCurrentText(config.get("results_language", "English"))
        options.addRow("Results language", self.language)
        self.diagnostics = QCheckBox("Save diagnostic files"); self.diagnostics.setChecked(config.get("save_diagnostics", False))
        options.addRow(self.diagnostics); layout.insertLayout(layout.count()-1, options)

    def sync_mode(self, *_):
        self.interval.setEnabled(self.mode.currentText() == 'Time-lapse')

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, 'Select Working Data Directory', self.folder.text())
        if path:
            self.folder.setText(path)

    def values(self):
        result = {'mode': self.mode.currentText(),
                  'aquarium_width_mm': float(self.width.text().replace(',', '.')),
                  'aquarium_height_mm': float(self.height.text().replace(',', '.')),
                  'mean_shell_length_mm': float(self.shell.text().replace(',', '.'))}
        if result['mode'] == 'Time-lapse':
            result['capture_interval_s'] = float(self.interval.text().replace(',', '.'))
        else:
            result['capture_interval_s'] = None
        if any(not math.isfinite(v) or v <= 0 for v in result.values() if isinstance(v, (int, float))):
            raise ValueError('All numeric parameters must be positive.')
        return result

    def load_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load Profile', self.folder.text(), 'JSON files (*.json)')
        if not path:
            return
        profile = read_json(path)
        if profile.get('mode') not in ('Time-lapse', 'Continuous'):
            QMessageBox.warning(self, 'Invalid Profile', 'Invalid experiment profile.')
            return
        self.mode.setCurrentText(profile['mode'])
        for widget, key, default in [(self.interval, 'capture_interval_s', 5), (self.width, 'aquarium_width_mm', 1000), (self.height, 'aquarium_height_mm', 1000), (self.shell, 'mean_shell_length_mm', 22)]:
            value = profile.get(key, default)
            widget.setText(str(value if value is not None else default))

    def save_profile(self):
        try:
            values = self.values()
        except (ValueError, OverflowError):
            QMessageBox.warning(self, 'Invalid Settings', 'Check numeric parameters.')
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save Profile', self.folder.text(), 'JSON files (*.json)')
        if path:
            try:
                write_json(path, values)
            except OSError as error:
                QMessageBox.warning(self, 'Save Error', str(error))

    def accept(self):
        if not Path(self.folder.text().strip()).is_dir():
            QMessageBox.warning(self, 'Invalid Directory', 'Select an existing working data directory.')
            return
        try:
            self.profile = self.values()
        except (ValueError, OverflowError):
            QMessageBox.warning(self, 'Invalid Settings', 'Check numeric parameters.')
            return
        super().accept()


class DetailsDialog(QDialog):
    def __init__(self, series, initial=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Experiment Details')
        self.setMinimumWidth(410)
        initial = initial or {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.count = QSpinBox()
        self.count.setRange(1, 100000)
        self.count.setValue(initial.get('mussel_count', 30))
        form.addRow('Number of mussels', self.count)
        self.year = QSpinBox()
        self.year.setRange(1900, 2200)
        self.year.setValue(initial.get('year', datetime.now().year))
        form.addRow('Experiment year', self.year)
        self.series = QComboBox()
        self.series.setEditable(True)
        self.series.addItems(series)
        self.series.setCurrentText(initial.get('series', ''))
        form.addRow('Series', self.series)
        self.number = QLineEdit(str(initial.get('number', '')))
        form.addRow('Experiment number', self.number)
        layout.addLayout(form)

        duration_group = QGroupBox('Import Duration')
        duration_form = QFormLayout(duration_group)
        self.entire = QCheckBox('Import entire video')
        self.entire.setChecked(initial.get('import_entire_video', True))
        duration_form.addRow(self.entire)
        self.duration = QLineEdit(str(initial.get('duration_s') or '10'))
        self.duration.setValidator(QDoubleValidator(0.000001, 1e12, 6, self))
        duration_form.addRow('Duration (s)', self.duration)
        self.entire.toggled.connect(lambda checked: self.duration.setEnabled(not checked))
        self.duration.setEnabled(not self.entire.isChecked())
        layout.addWidget(duration_group)
        self.create_preview = QCheckBox('Create tracking preview')
        self.create_preview.setChecked(bool(initial.get('create_tracking_preview', False)))
        layout.addWidget(self.create_preview)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        return {'mussel_count': self.count.value(), 'year': self.year.value(),
                'series': self.series.currentText().strip(), 'number': self.number.text().strip(),
                'import_entire_video': self.entire.isChecked(),
                'create_tracking_preview': self.create_preview.isChecked(),
                'duration_s': None if self.entire.isChecked() else float(self.duration.text().replace(',', '.'))}

    def accept(self):
        try:
            data = self.values()
            if not safe_name(data['series']) or not safe_name(data['number']):
                raise ValueError('Enter valid series and experiment number.')
            if data['duration_s'] is not None and (not math.isfinite(data['duration_s']) or data['duration_s'] <= 0):
                raise ValueError('Duration must be greater than zero.')
        except (ValueError, OverflowError) as error:
            QMessageBox.warning(self, 'Invalid Attributes', str(error) or 'Check duration.')
            return
        super().accept()


class ExistingDialog(QDialog):
    def __init__(self, experiments, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(680, 360)
        self.experiments = experiments
        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(experiments), 5)
        self.table.setHorizontalHeaderLabels(['Experiment', 'Year', 'Mussels', 'Status', 'Video'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i, (folder, record) in enumerate(experiments):
            values = [folder.name, record.get('year', ''), record.get('mussel_count', ''), record.get('processing_status', ''), record.get('video_name', '')]
            for j, value in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(str(value)))
        self.table.doubleClicked.connect(self.accept)
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if experiments:
            self.table.selectRow(0)

    def selected(self):
        row = self.table.currentRow()
        return self.experiments[row] if 0 <= row < len(self.experiments) else None

    def accept(self):
        if self.selected() is not None:
            super().accept()


class TracksViewerDialog(QDialog):
    """Покадровая сводка; строки Min/Max не прокручиваются."""
    COLUMNS = ('Frame', 'Detected', 'Extra', 'Missing')

    def __init__(self, summary_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Tracks Viewer')
        self.resize(620, 640)
        with Path(summary_path).open('r', newline='', encoding='utf-8-sig') as file:
            reader = csv.DictReader(file)
            required = {'frame', 'detected', 'extras', 'missing'}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError('Frame summary CSV has missing columns.')
            rows = []
            for line in reader:
                rows.append((int(line['frame']), int(line['detected']),
                             int(line['extras']), int(line['missing'])))
        if not rows:
            raise ValueError('Frame summary CSV is empty.')
        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(rows), 4)
        self.configure_table(self.table)
        for i, values in enumerate(rows):
            for j, value in enumerate(values):
                self.table.setItem(i, j, self.make_item(value))
        layout.addWidget(self.table, 1)
        self.summary = QTableWidget(2, 4)
        self.configure_table(self.summary)
        self.summary.verticalHeader().setVisible(False)
        self.summary.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.summary.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.summary.horizontalHeader().setVisible(False)
        for row_index, (label, func) in enumerate((('Min', min), ('Max', max))):
            for col in range(4):
                value = label if col == 0 else func(row[col] for row in rows)
                item = self.make_item(value)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                self.summary.setItem(row_index, col, item)
        self.summary.setFixedHeight(self.summary.horizontalHeader().height() * 0 +
                                    self.summary.rowHeight(0) + self.summary.rowHeight(1) + 4)
        layout.addWidget(self.summary)
        # Ширина столбцов основной таблицы и неподвижной сводки совпадает.
        self.table.horizontalHeader().sectionResized.connect(self.sync_column_width)
        self.table.verticalScrollBar().rangeChanged.connect(self.align_summary)
        QTimer.singleShot(0, self.align_summary)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def make_item(value):
        item = QTableWidgetItem(str(value))
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        return item

    @classmethod
    def configure_table(cls, table):
        table.setHorizontalHeaderLabels(cls.COLUMNS)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def sync_column_width(self, index, old_size, new_size):
        self.summary.setColumnWidth(index, new_size)

    def align_summary(self, *_):
        for i in range(4):
            self.summary.setColumnWidth(i, self.table.columnWidth(i))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('MusselVideoAnalysis 7.1')
        self.resize(1050, 680)
        self.config = read_json(CONFIG_FILE, {'data_directory': '', 'profile': {}})
        # Поддержка настроек первой версии без переноса старого реестра.
        if 'data_directory' not in self.config:
            self.config['data_directory'] = self.config.get('series_directory', '')
        self.current_folder = None
        self.current = None
        self.worker = None
        self.work_dir = None
        self.processed_frames = 0
        self.expected_frames = 0
        self.abort_requested = False
        self.process_error = False
        self.stdout_buffer = ""
        self.build_ui()
        self.refresh_state()

    def build_ui(self):
        file_menu = self.menuBar().addMenu('File')
        self.import_action = file_menu.addAction('Import Video...', self.import_video)
        file_menu.addAction('Settings...', self.open_settings)
        self.edit_action = file_menu.addAction('Edit Video Attributes...', self.edit_details)
        file_menu.addSeparator()
        file_menu.addAction('Exit', self.close)
        processing_menu = self.menuBar().addMenu('Processing')
        self.process_action = processing_menu.addAction('Start Processing', self.start_processing)
        self.tracks_action = processing_menu.addAction('Tracks Viewer', self.tracks_viewer)
        view_menu = self.menuBar().addMenu('View')
        view_menu.addAction('Visualization...', self.visualization_placeholder)
        analysis_menu = self.menuBar().addMenu('Analysis')
        self.current_action = analysis_menu.addAction('Analyze Current', self.analyze_current)
        self.existing_analysis_action = analysis_menu.addAction('Analyze Existing...', self.analyze_existing)
        analysis_menu.addAction('View Results...', self.view_analysis_results)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        toolbar = QHBoxLayout()
        for name, callback, attr in [
            ('Import Video', self.import_video, 'import_button'),
            ('Settings', self.open_settings, 'settings_button'),
            ('Processing', self.start_processing, 'process_button'),
            ('Edit Video Attributes', self.edit_details, 'edit_button'),
            ('Tracks Viewer', self.tracks_viewer, 'tracks_button'),
            ('Visualization', self.visualization_placeholder, 'visualization_button'),
            ('Analyze', self.analyze_from_button, 'analyze_button'),
        ]:
            button = QPushButton(name)
            button.clicked.connect(callback)
            toolbar.addWidget(button)
            setattr(self, attr, button)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)
        self.center = QLabel('No video loaded')
        self.center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.center, 1)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.abort_button = QPushButton('Abort')
        self.abort_button.clicked.connect(self.abort_processing)
        self.abort_button.setVisible(False)
        self.abort_button.setFixedWidth(110)
        layout.addWidget(self.abort_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.status_label = QLabel('READY')
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.status_label)
        self.info = QLabel('No experiment selected')
        self.info.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.info)

    def data_root(self):
        return Path(self.config.get('data_directory', '')).expanduser()

    def require_root(self):
        if self.config.get('data_directory') and self.data_root().is_dir():
            return True
        QMessageBox.information(self, 'Working Directory', 'Select a working data directory in Settings.')
        self.open_settings()
        return bool(self.config.get('data_directory')) and self.data_root().is_dir()

    def open_settings(self):
        if self.worker is not None: return
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.config['data_directory'] = dialog.folder.text().strip()
        self.config['profile'] = dialog.profile
        self.config['results_language'] = dialog.language.currentText()
        self.config['save_diagnostics'] = dialog.diagnostics.isChecked()
        try:
            write_json(CONFIG_FILE, self.config)
        except OSError as error:
            QMessageBox.warning(self, 'Save Error', str(error))
            return
        self.current_folder = None
        self.current = None
        self.refresh_state()

    def metadata_path(self, folder=None):
        folder = folder or self.current_folder
        return folder / f'{folder.name} metadata.json'

    def save_current(self):
        write_json(self.metadata_path(), self.current)

    def pick_folder(self, series, number):
        base = f'{series}_{number}'
        series_folder = self.data_root() / series
        target = series_folder / base
        if not target.exists():
            return target
        index = 1
        while (series_folder / f'{base}-{index}').exists():
            index += 1
        proposed = series_folder / f'{base}-{index}'
        answer = QMessageBox.question(self, 'Folder already exists',
            f'Experiment folder "{base}" already exists.\nSave the new processing results as "{proposed.name}"?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        return proposed if answer == QMessageBox.StandardButton.Yes else None

    def import_video(self):
        if self.worker is not None: return
        if not self.require_root():
            return
        video, _ = QFileDialog.getOpenFileName(self, 'Import Video', '',
            'Video files (*.mp4 *.MP4 *.avi *.mov *.mkv);;All files (*)')
        if not video:
            return
        # Новый импорт наследует последние значения, кроме номера и длительности.
        defaults = dict(self.config.get('last_experiment_details', {}))
        defaults['number'] = ''
        defaults['import_entire_video'] = True
        defaults['duration_s'] = None
        defaults['create_tracking_preview'] = False
        dialog = DetailsDialog(discover_series(self.data_root()), defaults, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        data = dialog.values()
        folder = self.pick_folder(data['series'], data['number'])
        if folder is None:
            return
        data.update({'video_path': str(Path(video).resolve()), 'video_name': Path(video).name,
                     'profile': dict(self.config.get('profile', {})),
                     'processing_status': 'not_started',
                     'created_at': datetime.now().isoformat(timespec='seconds')})
        try:
            folder.mkdir(parents=True, exist_ok=False)
            write_json(self.metadata_path(folder), data)
        except OSError as error:
            QMessageBox.warning(self, 'Import Error', str(error))
            return
        self.current_folder, self.current = folder, data
        self.remember_details(data)
        self.refresh_state()
        self.process_button.setFocus()

    def remember_details(self, data):
        # Запоминаем значения между запусками, не меняя старые эксперименты.
        self.config['last_experiment_details'] = {
            'mussel_count': data['mussel_count'],
            'year': data['year'],
            'series': data['series'],
        }
        try:
            write_json(CONFIG_FILE, self.config)
        except OSError as error:
            QMessageBox.warning(self, 'Save Error',
                                f'Cannot remember last experiment details:\n{error}')

    def edit_details(self):
        if not self.current:
            return
        dialog = DetailsDialog(discover_series(self.data_root()), self.current, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new = dialog.values()
        # Смена идентификатора требует перемещения каталога и переименования файлов.
        # Пока защищаем целостность существующего эксперимента.
        if new['series'] != self.current['series'] or new['number'] != self.current['number']:
            QMessageBox.warning(self, 'Experiment ID',
                'Changing series or experiment number after import is not supported in this version.')
            return
        old = dict(self.current)
        self.current.update(new)
        try:
            self.save_current()
        except OSError as error:
            self.current = old
            QMessageBox.warning(self, 'Save Error', str(error))
            return
        self.remember_details(new)
        self.refresh_state()

    def refresh_state(self):
        loaded = self.current is not None and self.current_folder is not None
        # Определяем наличие результатов по файлам, а не по статусу текущего сеанса.
        has_tracks = bool(loaded and (
            (self.current_folder / f'{self.current_folder.name} tracks.csv').is_file()
            or (self.current_folder / f'{self.current_folder.name}_raw.csv').is_file()))
        processed = has_tracks
        for widget in (self.process_button, self.edit_button, self.process_action, self.edit_action):
            widget.setEnabled(loaded and self.worker is None)
        for widget in (self.tracks_button, self.tracks_action):
            widget.setEnabled(processed and self.worker is None)
        has_edited = bool(loaded and (self.current_folder / f'{self.current_folder.name}_edt.csv').is_file())
        self.current_action.setEnabled(has_edited and self.worker is None)
        self.analyze_button.setEnabled(self.worker is None)
        self.existing_analysis_action.setEnabled(self.worker is None)
        if loaded:
            r = self.current
            self.info.setText(f"Experiment: {self.current_folder.name}  |  Year: {r['year']}  |  Mussels: {r['mussel_count']}  |  Video: {r['video_name']}  |  Profile: {r.get('profile', {}).get('mode', 'Not set')}")
            self.center.setText(r['video_name'])
        else:
            self.info.setText('No experiment selected')
            self.center.setText('No video loaded')
        elapsed = self.current.get('processing_seconds') if processed else None
        stamp = f' | Processing time: {int(elapsed)//3600:02d}:{int(elapsed)%3600//60:02d}:{int(elapsed)%60:02d}' if elapsed is not None else ''
        self.status_label.setText('PROCESSING' if self.worker is not None else (('DONE' if self.current.get('processing_status') == 'done' else 'TRACKING SAVED') + stamp if processed else 'READY'))
        # Постпроцессинг выбирает уже обработанный эксперимент с диска.
        # Импортировать видео или загружать его в текущий сеанс не требуется.

    def start_processing(self):
        # Трекер запускается отдельно, чтобы интерфейс оставался отзывчивым.
        if self.worker is not None or not self.current_folder:
            return
        video = Path(self.current['video_path'])
        tracker = APP_DIR / 'mussel_tracker_v4_contours.py'
        detector = APP_DIR / 'predict_mussels_tiled.py'
        roi_dialog = APP_DIR / 'roi_dialog_qt.py'
        model = APP_DIR / 'runs/segment/runs/mussels/tiles_v2/weights/best.pt'
        for file in (video, tracker, detector, roi_dialog, model):
            if not file.is_file():
                QMessageBox.warning(self, 'Processing', f'Required file not found:\n{file}')
                return
        try:
            import cv2
            cap = cv2.VideoCapture(str(video))
            frames_available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            if frames_available < 1 or fps <= 0:
                raise ValueError('Cannot determine video length or FPS.')
            profile = self.current.get('profile', {})
            mode = profile.get('mode', 'Time-lapse')
            interval = float(profile.get('capture_interval_s', 5)) if mode == 'Time-lapse' else 1.0 / fps
            duration = frames_available * interval
            if self.current.get('import_entire_video', True):
                target = frames_available
            else:
                seconds = float(self.current['duration_s'])
                if seconds > duration:
                    raise ValueError(f'Requested duration {seconds:g} s exceeds video duration {duration:g} s.')
                target = min(frames_available, max(1, int(seconds / interval + 1e-9)))
            if target < 1:
                raise ValueError('Selected duration contains no complete source frames.')
        except (ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, 'Processing', str(exc))
            return
        # Не запускаем долгую обработку, если итоговые файлы уже существуют.
        outputs = [f'{self.current_folder.name} {name}' for name in
                   ('tracks.csv', 'frame_summary.csv', 'extra_detections.csv')]
        outputs.extend([f'{self.current_folder.name}_raw.csv', f'{self.current_folder.name}_edt.csv', 'contours.jsonl'])
        if self.current.get('create_tracking_preview', False):
            outputs.append('tracking_preview.mp4')
        existing = [name for name in outputs if (self.current_folder / name).exists()]
        if existing:
            QMessageBox.warning(self, 'Processing',
                'Existing processing results will not be overwritten:\n' + '\n'.join(existing))
            return
        self.work_dir = self.current_folder / '.processing_tmp'
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True)
        self.processing_started_at = time.monotonic()
        self.expected_frames = target
        self.processed_frames = 0
        self.abort_requested = False
        self.process_error = False
        self.stdout_buffer = ''
        self.progress.setRange(0, target)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.abort_button.setVisible(True)
        args = [str(tracker), '--video', str(video), '--count', str(self.current['mussel_count']),
                '--frames', str(target), '--capture-interval', str(interval),
                '--output', str(self.work_dir), '--model', str(model),
                '--detector-script', str(detector),
                '--roi-settings', str(APP_DIR / 'last_roi.json'), '--save-contours']
        if self.current.get('create_tracking_preview', False):
            args.append('--create-preview')
        worker = QProcess(self)
        worker.setWorkingDirectory(str(APP_DIR))
        worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        worker.readyReadStandardOutput.connect(self.read_processing_output)
        worker.finished.connect(self.processing_finished)
        worker.errorOccurred.connect(self.processing_process_error)
        self.worker = worker
        self.refresh_state()
        worker.start(sys.executable, ['-u'] + args)

    def read_processing_output(self):
        if self.worker is None:
            return
        self.stdout_buffer += bytes(self.worker.readAllStandardOutput()).decode('utf-8', errors='replace')
        lines = self.stdout_buffer.split('\n')
        self.stdout_buffer = lines.pop()
        for line in lines:
            match = re.match(r'Frame (\d+): detected=', line.strip())
            if match:
                self.processed_frames += 1
                self.progress.setValue(min(self.processed_frames, self.expected_frames))
            if 'Traceback' in line or line.startswith('ERROR:'):
                self.process_error = True
            if line.strip():
                print(line, flush=True)

    def abort_processing(self):
        if self.worker is None:
            return
        self.abort_requested = True
        self.abort_button.setEnabled(False)
        self.worker.terminate()
        QTimer.singleShot(2500, self.kill_if_running)

    def kill_if_running(self):
        if self.worker is not None and self.worker.state() != QProcess.ProcessState.NotRunning:
            self.worker.kill()

    def processing_process_error(self, error):
        self.process_error = True

    def processing_finished(self, exit_code, exit_status):
        self.read_processing_output()
        success = (not self.abort_requested and not self.process_error and exit_code == 0
                   and exit_status == QProcess.ExitStatus.NormalExit
                   and self.processed_frames == self.expected_frames)
        required = ['tracks.csv', 'frame_summary.csv', 'extra_detections.csv', 'contours.jsonl']
        if self.current.get('create_tracking_preview', False):
            required.append('tracking_preview.mp4')
        if success:
            success = all((self.work_dir / name).is_file() for name in required)
        if success:
            # Перемещаем только завершённые файлы; до этого каталог эксперимента не меняем.
            try:
                for name in required:
                    destination = self.current_folder / (f'{self.current_folder.name} {name}' if name.endswith('.csv') else name)
                    if destination.exists():
                        raise FileExistsError(f'Result already exists: {destination}')
                for name in required:
                    destination = self.current_folder / (f'{self.current_folder.name} {name}' if name.endswith('.csv') else name)
                    (self.work_dir / name).replace(destination)
                raw_path = self.current_folder / f'{self.current_folder.name}_raw.csv'
                shutil.copy2(self.current_folder / f'{self.current_folder.name} tracks.csv', raw_path)
                self.current['processing_seconds'] = round(time.monotonic() - self.processing_started_at, 1)
                self.current['processing_status'] = 'tracking_done'
                self.current['analysis_roi'] = read_json(APP_DIR / 'last_roi.json').get('roi')
                self.save_current()
            except OSError as exc:
                success = False
                QMessageBox.warning(self, 'Processing', f'Cannot save results:\n{exc}')
        # После завершения дочернего процесса удаляем и файлы, и временный каталог.
        # Ошибку удаления не скрываем: пользователь должен знать об остатках.
        cleanup_error = None
        if self.work_dir is not None and self.work_dir.exists():
            try:
                shutil.rmtree(self.work_dir)
            except OSError as error:
                cleanup_error = str(error)
        self.worker.deleteLater()
        self.worker = None
        self.progress.setVisible(False)
        self.abort_button.setVisible(False)
        self.abort_button.setEnabled(True)
        self.refresh_state()
        if cleanup_error:
            QMessageBox.warning(self, 'Cleanup Error',
                                f'Cannot remove temporary processing folder:\n{self.work_dir}\n\n{cleanup_error}')
        if not success and not self.abort_requested:
            QMessageBox.warning(self, 'Processing', 'Processing failed or stopped before all frames were completed.\nCheck the console output for details.')
        if success:
            # Запускаем весь постпроцессинг автоматически после сохранения треков.
            self.start_automatic_postprocessing(self.current_folder)

    def start_automatic_postprocessing(self, folder):
        # Отдельный процесс не блокирует окно при длительной постобработке.
        if self.worker is not None:
            return
        worker = QProcess(self)
        worker.setWorkingDirectory(str(APP_DIR))
        worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.worker = worker
        self.postprocess_folder = Path(folder)
        self.status_label.setText('POST-PROCESSING')
        worker.finished.connect(self.automatic_postprocessing_finished)
        worker.errorOccurred.connect(self.automatic_postprocessing_error)
        worker.start(sys.executable, ['-u', str(APP_DIR / 'mussel_postprocessing_v9.py'), str(folder)])
        self.refresh_state()
        self.status_label.setText('POST-PROCESSING')

    def automatic_postprocessing_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.automatic_postprocessing_finished(-1, QProcess.ExitStatus.CrashExit)

    def automatic_postprocessing_finished(self, code, status):
        worker = self.worker
        if worker is None:
            return
        output = bytes(worker.readAllStandardOutput()).decode('utf-8', errors='replace')
        if output.strip():
            print(output, flush=True)
        ok = code == 0 and status == QProcess.ExitStatus.NormalExit
        worker.deleteLater()
        self.worker = None
        self.current['processing_status'] = 'done' if ok else 'postprocessing_failed'
        self.current['processing_seconds'] = round(time.monotonic() - self.processing_started_at, 1)
        self.save_current()
        self.refresh_state()
        if not ok:
            QMessageBox.warning(self, 'Post-processing',
                                'Automatic post-processing failed. Tracking results are preserved.\n'
                                'Check the console for details.')
        else:
            QMessageBox.information(self, 'Post-processing',
                'Tracking and post-processing completed.\n'
                'Edited tracks, recovery log and quality checks are saved.')

    def tracks_viewer(self):
        if not self.current_folder:
            return
        path = self.current_folder / f'{self.current_folder.name} frame_summary.csv'
        if not path.is_file():
            QMessageBox.warning(self, 'Tracks Viewer', 'Frame summary CSV not found.')
            return
        try:
            viewer = TracksViewerDialog(path, self)
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.warning(self, 'Tracks Viewer', f'Cannot open frame summary:\n{error}')
            return
        viewer.exec()

    def visualization_placeholder(self):
        # Визуализация работает независимо от текущего импортированного видео.
        if not self.require_root():
            return
        experiments = discover_experiments(self.data_root())
        experiments = [(folder, data) for folder, data in experiments
                       if (folder / f'{folder.name} tracks.csv').is_file()
                       and (folder / f'{folder.name} frame_summary.csv').is_file()]
        if not experiments:
            QMessageBox.information(self, 'Visualization',
                                    'No experiments with tracking results found.')
            return
        dialog = ExistingDialog(experiments, 'Select Experiment for Visualization', self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder, _ = dialog.selected()
        from mussel_visualization_v5 import open_visualization
        open_visualization(folder, self)

    def analyze_from_button(self):
        # Если текущий эксперимент не готов, предлагаем выбрать обработанный.
        if self.worker is not None:
            return
        if self.current_folder and (self.current_folder / f'{self.current_folder.name}_edt.csv').is_file():
            self.analyze_current()
        else:
            self.analyze_existing()

    def analyze_current(self):
        if self.current_folder and self.worker is None:
            self.start_analysis(self.current_folder, self.current)

    def analyze_existing(self):
        if self.worker is not None or not self.require_root():
            return
        experiments = [(f, d) for f, d in discover_experiments(self.data_root())
                       if (f / f'{f.name}_edt.csv').is_file()]
        if not experiments:
            QMessageBox.information(self, 'Analysis', 'No edited tracks found.')
            return
        dialog = ExistingDialog(experiments, 'Select Experiment for Analysis', self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.start_analysis(*dialog.selected())

    def start_analysis(self, folder, metadata):
        if self.worker is not None:
            return
        source = folder / f'{folder.name}_edt.csv'
        if not source.is_file():
            QMessageBox.warning(self, 'Analysis', 'Edited tracks not found. Complete processing first.')
            return
        completed=sorted((folder/'Analysis').glob('*/summary.json'))
        if completed:
            box=QMessageBox(self); box.setWindowTitle('Analysis already completed'); box.setText('Analysis already completed')
            opened=box.addButton('Open Results',QMessageBox.ButtonRole.AcceptRole); again=box.addButton('Reanalyze',QMessageBox.ButtonRole.ActionRole); box.addButton(QMessageBox.StandardButton.Cancel); box.exec()
            if box.clickedButton()==opened:
                self.open_analysis_results(completed[-1].parent); return
            if box.clickedButton()!=again: return
        # Используем только индивидуальную калибровку эксперимента.
        saved = read_json(folder / 'analysis_calibration.json')
        roi = metadata.get('analysis_roi')
        def dimensions(w, h):
            try:
                w, h = float(w), float(h)
                return (int(w), int(h)) if all(math.isfinite(v) and v >= 1 and v.is_integer() for v in (w,h)) else None
            except (ValueError, TypeError, OverflowError):
                return None
        dims = dimensions(saved.get('roi_width_px'), saved.get('roi_height_px'))
        if dims is None and isinstance(roi, (list, tuple)) and len(roi) == 4:
            dims = dimensions(roi[2], roi[3])
        if dims is None:
            # Старые треки содержат абсолютные координаты, но не границы ROI.
            # Восстанавливаем границы визуально по исходному кадру один раз.
            import cv2
            from roi_dialog_qt import choose_roi_qt
            video = metadata.get('video_path', '')
            if not video or not Path(video).is_file():
                video, _ = QFileDialog.getOpenFileName(self, 'Locate Original Video', '', 'Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)')
                if not video:
                    return
            cap = cv2.VideoCapture(str(video))
            try:
                ok, frame = cap.read()
            finally:
                cap.release()
            if not ok:
                QMessageBox.warning(self, 'Analysis', 'Cannot read the original video.'); return
            QMessageBox.information(self, 'Analysis Calibration', 'Select the original aquarium ROI on the first frame. This is required only once for this experiment.')
            h, w = frame.shape[:2]
            roi = choose_roi_qt(frame, (0, 0, w, h))
            if roi is None:
                return
            dims = dimensions(roi[2], roi[3])
            if dims is None:
                return
            saved = {'roi': list(roi), 'source': 'manual_original_frame'}
        rw, rh = dims
        try:
            saved.update({'roi_width_px': rw, 'roi_height_px': rh})
            if isinstance(roi, (list, tuple)) and len(roi) == 4 and dimensions(roi[2], roi[3]) == dims:
                saved.setdefault('roi', list(roi))
            write_json(folder / 'analysis_calibration.json', saved)
        except OSError as exc:
            QMessageBox.warning(self, 'Analysis', str(exc)); return
        self.analysis_out = folder / 'Analysis' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        worker = QProcess(self); self.worker = worker
        worker.setWorkingDirectory(str(APP_DIR))
        worker.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.analysis_log = ''
        worker.readyReadStandardOutput.connect(self.read_analysis_output)
        worker.finished.connect(self.analysis_finished)
        worker.errorOccurred.connect(self.analysis_error)
        self.abort_requested = False
        self.refresh_state(); self.status_label.setText('ANALYSIS')
        self.progress.setRange(0,0); self.progress.setVisible(True)
        self.abort_button.setEnabled(True); self.abort_button.setVisible(True)
        worker.start(sys.executable, ['-u',str(APP_DIR/'mussel_analysis_run_v71.py'),str(folder),str(self.analysis_out),'--rw',str(rw),'--rh',str(rh)]+(['--diagnostics'] if self.config.get('save_diagnostics',False) else []))

    def read_analysis_output(self):
        if self.worker is not None:
            chunk = bytes(self.worker.readAllStandardOutput()).decode('utf-8',errors='replace')
            self.analysis_log += chunk
            print(chunk,end='',flush=True)

    def analysis_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.analysis_finished(-1,QProcess.ExitStatus.CrashExit)

    def view_analysis_results(self):
        path = QFileDialog.getExistingDirectory(self, 'Select Analysis Results Folder', str(getattr(self, 'analysis_out', APP_DIR)))
        if path:
            self.open_analysis_results(Path(path))

    def open_analysis_results(self, folder):
        try:
            from mussel_analysis_results_v71 import AnalysisResults
            AnalysisResults(folder, self,self.config.get("results_language","English")).exec()
        except Exception as exc:
            QMessageBox.warning(self, 'Analysis Results', str(exc))

    def analysis_finished(self, code, status):
        if self.worker is None: return
        self.read_analysis_output()
        self.worker.deleteLater(); self.worker = None
        self.progress.setVisible(False); self.progress.setRange(0,100)
        self.abort_button.setVisible(False); self.abort_button.setEnabled(True)
        self.refresh_state()
        result = read_json(self.analysis_out/'summary.json')
        if code != 0 or status != QProcess.ExitStatus.NormalExit or self.abort_requested or not result:
            QMessageBox.warning(self,'Analysis','Analysis stopped or failed. Tracking data are unchanged.\n'+self.analysis_log[-1200:]); return
        QMessageBox.information(self,'Analysis Complete',
            f"Final aggregates: {result['final']}\nAggregated individuals: {result['aggregated']}\n"
            f"Members: {' | '.join(result['members'])}\n\nResults: {self.analysis_out}")

        self.open_analysis_results(self.analysis_out)

    def closeEvent(self, event):
        if self.worker is not None:
            QMessageBox.warning(self,'Busy','Stop or finish the current operation before closing.')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
