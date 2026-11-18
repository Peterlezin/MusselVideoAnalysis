"""MusselVideoAnalysis — прототип главного окна (PySide6)."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMenu, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = APP_DIR / 'mussel_main_settings.json'


def load_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default if default is not None else {}


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def video_signature(path):
    # Быстрая идентификация: размер и контрольная сумма начала/конца файла.
    p = Path(path)
    h = hashlib.sha256()
    size = p.stat().st_size
    h.update(str(size).encode())
    with p.open('rb') as f:
        h.update(f.read(1024 * 1024))
        if size > 1024 * 1024:
            f.seek(max(0, size - 1024 * 1024))
            h.update(f.read(1024 * 1024))
    return h.hexdigest()


class SettingsDialog(QDialog):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Settings')
        self.setMinimumWidth(570)
        self.profile = dict(config.get('profile', {}))
        layout = QVBoxLayout(self)
        group = QGroupBox('Series Working Directory')
        row = QHBoxLayout(group)
        self.directory = QLineEdit(config.get('series_directory', ''))
        row.addWidget(self.directory)
        browse = QPushButton('Browse...')
        browse.clicked.connect(self.browse)
        row.addWidget(browse)
        layout.addWidget(group)

        form_group = QGroupBox('Experiment Settings')
        form = QFormLayout(form_group)
        self.mode = QComboBox()
        self.mode.addItems(['Time-lapse', 'Continuous'])
        self.mode.setCurrentText(self.profile.get('mode', 'Time-lapse'))
        form.addRow('Video mode', self.mode)
        self.interval = QLineEdit(str(self.profile.get('capture_interval_s', 5)))
        form.addRow('Capture interval (s)', self.interval)
        self.width = QLineEdit(str(self.profile.get('aquarium_width_mm', 1000)))
        self.height = QLineEdit(str(self.profile.get('aquarium_height_mm', 1000)))
        self.shell = QLineEdit(str(self.profile.get('mean_shell_length_mm', 22)))
        form.addRow('Aquarium width (mm)', self.width)
        form.addRow('Aquarium height (mm)', self.height)
        form.addRow('Mean shell length (mm)', self.shell)
        layout.addWidget(form_group)
        self.mode.currentTextChanged.connect(lambda mode: self.interval.setEnabled(mode == 'Time-lapse'))
        self.interval.setEnabled(self.mode.currentText() == 'Time-lapse')

        buttons_row = QHBoxLayout()
        load = QPushButton('Load Profile...')
        load.clicked.connect(self.load_profile)
        buttons_row.addWidget(load)
        save = QPushButton('Save Profile...')
        save.clicked.connect(self.save_profile)
        buttons_row.addWidget(save)
        calibrate = QPushButton('Calibrate')
        calibrate.clicked.connect(lambda: QMessageBox.information(self, 'Calibrate', 'Calibration module is planned for a later version.'))
        buttons_row.addWidget(calibrate)
        layout.addLayout(buttons_row)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        controls.accepted.connect(self.accept)
        controls.rejected.connect(self.reject)
        layout.addWidget(controls)

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, 'Select Series Working Directory', self.directory.text())
        if folder:
            self.directory.setText(folder)

    def get_profile(self):
        # Значения хранятся в физических единицах; параметры файла читаются отдельно.
        try:
            result = {
                'mode': self.mode.currentText(),
                'capture_interval_s': float(self.interval.text()),
                'aquarium_width_mm': float(self.width.text()),
                'aquarium_height_mm': float(self.height.text()),
                'mean_shell_length_mm': float(self.shell.text()),
            }
            if any(v <= 0 for k, v in result.items() if isinstance(v, float)):
                raise ValueError
            return result
        except ValueError:
            raise ValueError('Enter positive numeric values in all experiment fields.')

    def load_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load Profile', self.directory.text(), 'JSON files (*.json)')
        if not path:
            return
        data = load_json(Path(path), {})
        if not isinstance(data, dict) or 'mode' not in data:
            QMessageBox.warning(self, 'Invalid Profile', 'The selected file is not a valid experiment profile.')
            return
        self.mode.setCurrentText(data.get('mode', 'Time-lapse'))
        for widget, key, default in [(self.interval, 'capture_interval_s', 5), (self.width, 'aquarium_width_mm', 1000), (self.height, 'aquarium_height_mm', 1000), (self.shell, 'mean_shell_length_mm', 22)]:
            widget.setText(str(data.get(key, default)))

    def save_profile(self):
        try:
            data = self.get_profile()
        except ValueError as error:
            QMessageBox.warning(self, 'Invalid Settings', str(error))
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save Profile', self.directory.text(), 'JSON files (*.json)')
        if path:
            save_json(Path(path), data)

    def accept(self):
        try:
            self.profile = self.get_profile()
        except ValueError as error:
            QMessageBox.warning(self, 'Invalid Settings', str(error))
            return
        folder = Path(self.directory.text().strip())
        if not self.directory.text().strip() or not folder.is_dir():
            QMessageBox.warning(self, 'Invalid Directory', 'Select an existing series working directory.')
            return
        super().accept()


class DetailsDialog(QDialog):
    def __init__(self, series_names, initial=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Experiment Details')
        self.setMinimumWidth(380)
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
        self.series.addItems(sorted(set(series_names)))
        self.series.setCurrentText(initial.get('series', ''))
        form.addRow('Series', self.series)
        self.number = QLineEdit(str(initial.get('number', '')))
        form.addRow('Experiment number', self.number)
        layout.addLayout(form)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        controls.accepted.connect(self.accept)
        controls.rejected.connect(self.reject)
        layout.addWidget(controls)

    def values(self):
        return {'mussel_count': self.count.value(), 'year': self.year.value(), 'series': self.series.currentText().strip(), 'number': self.number.text().strip()}

    def accept(self):
        data = self.values()
        if not data['series'] or not data['number'] or any(c in data['series'] + data['number'] for c in '/\\:*?"<>|'):
            QMessageBox.warning(self, 'Invalid Attributes', 'Enter a valid series name and experiment number.')
            return
        super().accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('MusselVideoAnalysis — Prototype')
        self.resize(1050, 680)
        self.config = load_json(CONFIG_FILE, {'series_directory': '', 'profile': {}})
        self.current = None
        self.records = {}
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
        self.process_action = processing_menu.addAction('Start Processing', self.process_placeholder)
        self.tracks_action = processing_menu.addAction('Tracks Viewer', self.tracks_placeholder)
        view_menu = self.menuBar().addMenu('View')
        view_menu.addAction('Visualization...', self.visualization_placeholder)
        analysis_menu = self.menuBar().addMenu('Analysis')
        self.current_action = analysis_menu.addAction('Analyze Current', self.analyze_placeholder)
        analysis_menu.addAction('Analyze Existing...', self.existing_placeholder)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        bar = QHBoxLayout()
        for name, callback, attr in [
            ('Import Video', self.import_video, 'import_button'),
            ('Settings', self.open_settings, 'settings_button'),
            ('Processing', self.process_placeholder, 'process_button'),
            ('Edit Video Attributes', self.edit_details, 'edit_button'),
            ('Tracks Viewer', self.tracks_placeholder, 'tracks_button'),
            ('Visualization', self.visualization_placeholder, 'visualization_button'),
            ('Analyze', self.analyze_placeholder, 'analyze_button'),
        ]:
            button = QPushButton(name)
            button.clicked.connect(callback)
            bar.addWidget(button)
            setattr(self, attr, button)
        layout.addLayout(bar)
        self.info = QLabel('No experiment selected')
        self.info.setStyleSheet('padding: 10px; background: #e9edf2; color: #202a35;')
        layout.addWidget(self.info)
        self.center = QLabel('No video loaded')
        self.center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.center.setStyleSheet('background: #20252b; color: #b8c2cc; font-size: 22px;')
        layout.addWidget(self.center, 1)
        self.status_label = QLabel('READY')
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet('font-size: 25px; font-weight: bold; padding: 8px;')
        layout.addWidget(self.status_label)
        self.statusBar().showMessage('Prototype shell — no video processing is performed')

    def index_path(self):
        folder = self.config.get('series_directory', '')
        return Path(folder) / 'experiments_index.json' if folder else None

    def load_index(self):
        path = self.index_path()
        self.records = load_json(path, {}) if path else {}
        if not isinstance(self.records, dict):
            self.records = {}

    def save_index(self):
        save_json(self.index_path(), self.records)

    def open_settings(self):
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config['series_directory'] = dialog.directory.text().strip()
            self.config['profile'] = dialog.profile
            try:
                save_json(CONFIG_FILE, self.config)
                self.load_index()
            except OSError as error:
                QMessageBox.warning(self, 'Save Error', str(error))
            self.current = None
            self.refresh_state()

    def require_directory(self):
        folder = self.config.get('series_directory', '')
        if folder and Path(folder).is_dir():
            return True
        QMessageBox.information(self, 'Working Directory', 'Select a series working directory in Settings first.')
        self.open_settings()
        return bool(self.config.get('series_directory', '')) and Path(self.config['series_directory']).is_dir()

    def import_video(self):
        if not self.require_directory():
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Import Video', '', 'Video files (*.mp4 *.MP4 *.avi *.mov *.mkv);;All files (*)')
        if not path:
            return
        try:
            signature = video_signature(path)
        except OSError as error:
            QMessageBox.warning(self, 'Video Error', str(error))
            return
        self.load_index()
        for record in self.records.values():
            if record.get('video_signature') == signature:
                QMessageBox.information(self, 'Already Imported', f"This video has already been imported as {record.get('series')}-{record.get('number')}.\nUse the existing experiment record.")
                return
        dialog = DetailsDialog([v.get('series', '') for v in self.records.values()], parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        record = dialog.values()
        key = f"{record['year']}::{record['series']}::{record['number']}"
        if key in self.records:
            QMessageBox.warning(self, 'Duplicate Experiment', 'This experiment ID already exists in the working directory.')
            return
        record.update({'video_path': str(Path(path).resolve()), 'video_name': Path(path).name, 'video_signature': signature, 'profile': dict(self.config.get('profile', {})), 'processing_status': 'not_started', 'created_at': datetime.now().isoformat(timespec='seconds')})
        self.records[key] = record
        try:
            self.save_index()
        except OSError as error:
            del self.records[key]
            QMessageBox.warning(self, 'Save Error', str(error))
            return
        self.current = key
        self.refresh_state()
        self.process_button.setFocus()

    def edit_details(self):
        if not self.current:
            return
        old = self.records[self.current]
        dialog = DetailsDialog([v.get('series', '') for v in self.records.values()], old, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        new_key = f"{values['year']}::{values['series']}::{values['number']}"
        if new_key != self.current and new_key in self.records:
            QMessageBox.warning(self, 'Duplicate Experiment', 'This experiment ID already exists.')
            return
        updated = dict(old)
        updated.update(values)
        original = dict(self.records)
        del self.records[self.current]
        self.records[new_key] = updated
        try:
            self.save_index()
        except OSError as error:
            self.records = original
            QMessageBox.warning(self, 'Save Error', str(error))
            return
        self.current = new_key
        self.refresh_state()

    def refresh_state(self):
        loaded = self.current is not None and self.current in self.records
        processed = loaded and self.records[self.current].get('processing_status') == 'done'
        for widget in (self.process_button, self.edit_button, self.process_action, self.edit_action):
            widget.setEnabled(loaded)
        for widget in (self.tracks_button, self.tracks_action, self.analyze_button, self.current_action):
            widget.setEnabled(bool(processed))
        if loaded:
            r = self.records[self.current]
            self.info.setText(f"Experiment: {r['series']}-{r['number']}  |  Year: {r['year']}  |  Mussels: {r['mussel_count']}  |  Video: {r['video_name']}  |  Profile: {r['profile'].get('mode', 'Not set')}")
            self.center.setText(f"{r['video_name']}\n\nReady for Processing")
        else:
            self.info.setText('No experiment selected')
            self.center.setText('No video loaded')
        self.status_label.setText('DONE' if processed else 'READY')

    def process_placeholder(self):
        QMessageBox.information(self, 'Processing', 'ROI editing and segmentation will be connected in the next development stage.\nNo processing was performed.')

    def tracks_placeholder(self):
        QMessageBox.information(self, 'Tracks Viewer', 'Tracks Viewer will be connected after the tracking module.')

    def visualization_placeholder(self):
        QMessageBox.information(self, 'Visualization', 'Independent Visualization module is planned for a later version.')

    def analyze_placeholder(self):
        QMessageBox.information(self, 'Analyze Current', 'Behavior and aggregate analysis modules are planned for a later version.')

    def existing_placeholder(self):
        QMessageBox.information(self, 'Analyze Existing', 'The existing-experiment selector will be added in a later version.')


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
