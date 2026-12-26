"""
TopoCardio Lab — Main Application Window.
Desktop Scientific Workstation for Topological Data Analysis of ECG signals.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from pyqtgraph.opengl import GLScatterPlotItem, GLViewWidget
from PySide6.QtCore import QByteArray, QRectF, QThread, QThreadPool, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.datasets import (
    ROIPreset,
    discover_sample_scans,
    get_default_ecg_configs,
    get_demo_presets,
    list_mitbih_records,
    load_ecg_image,
    load_mitbih_record,
    load_roi_presets,
    load_user_presets,
    resource_path,
    save_roi_presets,
    save_user_preset,
)
from core.digitizer import (
    CalibrationParams,
    evaluate_digitization,
    extract_signal_columnwise,
    extract_signal_viterbi,
    generate_synthetic_ecg,
    remove_baseline_wander,
)
from core.embedding import compute_ami, compute_fnn, takens_embedding
from core.hrv_metrics import compute_hrv_metrics
from core.tda_engine import (
    compute_metric,
    compute_persistence,
    get_all_metrics,
)
from ui.export_utils import (
    export_figure_publication,
    export_table_csv,
    export_table_xlsx,
)
from ui.workers import (
    AnalysisWorker,
    DigitizationWorker,
    ParameterEstimationWorker,
    SurrogateWorker,
)

# Enable antialiasing in pyqtgraph
pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")

LOG_FILE_PATH = os.path.join(tempfile.gettempdir(), "topocardio_lab.log")


def _log_error_to_file(err_msg: str) -> str:
    """Append timestamped error traceback to temp log file for pythonw diagnostics."""
    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{ts}]\n{err_msg}\n")
    except OSError:
        pass
    if sys.stderr is not None:
        try:
            print("Worker error:\n", err_msg, file=sys.stderr)
        except Exception:
            pass
    return LOG_FILE_PATH


def load_app_icon() -> Optional[QIcon]:
    """Load pre-rendered raster app icon to avoid Qt SVG blur-filter buffer warnings.

    Prefers ``assets/icon.ico`` on Windows and ``assets/icon.png`` elsewhere,
    with a bounded 256×256 SVG fallback that strips blur filter attributes.
    """
    candidates = (
        ["assets/icon.ico", "assets/icon.png"]
        if sys.platform == "win32"
        else ["assets/icon.png", "assets/icon.ico"]
    )
    for rel_path in candidates:
        icon_path = resource_path(rel_path)
        if os.path.isfile(icon_path):
            icon = QIcon(icon_path)
            if not icon.isNull():
                return icon

    svg_path = None
    for rel_svg in ("assets/icon.svg", "TopoCardio_Lab_icon.svg"):
        candidate = resource_path(rel_svg)
        if os.path.isfile(candidate):
            svg_path = candidate
            break
    if svg_path is not None:
        try:
            from PySide6.QtSvg import QSvgRenderer

            with open(svg_path, "r", encoding="utf-8") as fh:
                svg_text = fh.read()
            cleaned_svg = re.sub(r'\s+filter="url\([^)]*\)"', "", svg_text)
            renderer = QSvgRenderer(QByteArray(cleaned_svg.encode("utf-8")))
            if renderer.isValid():
                pixmap = QPixmap(256, 256)
                pixmap.fill(Qt.transparent)
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.Antialiasing, True)
                painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
                renderer.render(painter, QRectF(0, 0, 256, 256))
                painter.end()
                return QIcon(pixmap)
        except Exception:
            pass
    return None


class MainWindow(QMainWindow):
    """Main window of TopoCardio Lab."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TopoCardio Lab — Топологический анализ ЭКГ (TDA)")
        self.resize(1400, 900)

        # Set Window Icon from pre-rendered raster assets (avoids qt.svg.draw warning)
        app_icon = load_app_icon()
        if app_icon is not None and not app_icon.isNull():
            self.setWindowIcon(app_icon)

        self.thread_pool = QThreadPool.globalInstance()

        # State
        self.current_image_path: Optional[str] = None
        self.current_image_array: Optional[np.ndarray] = None
        self.current_signal: Optional[np.ndarray] = None
        self.current_signal_mv: Optional[np.ndarray] = None
        self.current_raw_mitbih_mv: Optional[np.ndarray] = None
        self.current_fs: float = 250.0
        self.current_signal_is_mitbih: bool = False
        self.current_cloud: Optional[np.ndarray] = None
        self.current_dgms: Optional[List[np.ndarray]] = None
        self.current_metrics: Dict[str, float] = {}
        self.current_hrv: Dict[str, Any] = {}

        # Reference standard (Norm) for distance metrics
        self.reference_dgms: Optional[List[np.ndarray]] = None
        self.reference_cloud: Optional[np.ndarray] = None
        self.reference_label: str = "Не задан"

        # AAFT surrogate test cache for experiment passport
        self.last_surrogate_result: Optional[Dict[str, Any]] = None
        self.last_surrogate_meta: Dict[str, Any] = {}
        self._batch_thread: Optional[QThread] = None

        # Calibration
        self.calibration = CalibrationParams()

        # Multiple ROIs management
        self.rois: List[pg.RectROI] = []
        self.roi_colors = ["#ff3333", "#33cc33", "#3388ff", "#ffaa00", "#cc33ff"]
        self.active_roi_index: int = 0

        # Batch table state
        self.batch_selected_files: List[str] = []
        self.batch_dataset_rows: List[Dict[str, Any]] = []

        # 3D view rotation timer
        self.rotation_timer = QTimer(self)
        self.rotation_timer.timeout.connect(self._rotate_3d_view)
        self.current_azimuth = 45.0

        # ROI debounce & stale-result cancellation
        self._roi_debounce_timer = QTimer(self)
        self._roi_debounce_timer.setSingleShot(True)
        self._roi_debounce_timer.setInterval(150)
        self._roi_debounce_timer.timeout.connect(self._trigger_reanalysis)
        self._analysis_request_id: int = 0
        self._surrogate_request_id: int = 0
        self._active_workers: set = set()
        self._worker_registry: Dict[Tuple[str, int], Any] = {}
        self._gl_ref_visible: bool = False
        self._gl_ref_dirty: bool = False

        self._build_ui()
        self._apply_styling()

        # Load initial default sample
        QTimer.singleShot(100, self._load_initial_sample)

    # =========================================================================
    # UI Construction
    # =========================================================================

    def _build_ui(self) -> None:
        """Create tabs and status bar."""
        # Main Tab Widget
        self.tabs = QTabWidget(self)
        self.setCentralWidget(self.tabs)

        # Tab 1: Interactive Scan & ROI Analysis
        self.tab_analysis = QWidget()
        self._build_tab_analysis(self.tab_analysis)
        self.tabs.addTab(self.tab_analysis, "1. Интерактивный анализ (ROI)")

        # Tab 2: Parameter Justification & Validation
        self.tab_validation = QWidget()
        self._build_tab_validation(self.tab_validation)
        self.tabs.addTab(self.tab_validation, "2. Обоснование параметров (AMI / FNN / AAFT)")

        # Tab 3: Batch Experiment & Export
        self.tab_batch = QWidget()
        self._build_tab_batch(self.tab_batch)
        self.tabs.addTab(self.tab_batch, "3. Пакетный эксперимент и экспорт")

        # Status Bar
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)
        self.status_bar.showMessage("Готов к работе")

    # -------------------------------------------------------------------------
    # TAB 1: Interactive Analysis
    # -------------------------------------------------------------------------
    def _build_tab_analysis(self, parent: QWidget) -> None:
        main_layout = QHBoxLayout(parent)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Splitter dividing Left (Scan + Controls) and Right (Signals + TDA)
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # LEFT PANEL: Controls & Image with ROI
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(6)

        # 1. Top Controls Bar (Open, Presets, MIT-BIH)
        top_ctrl_group = QGroupBox("Источник данных")
        top_ctrl_layout = QHBoxLayout(top_ctrl_group)
        top_ctrl_layout.setContentsMargins(6, 6, 6, 6)

        self.btn_open_scan = QPushButton("Открыть скан...")
        self.btn_open_scan.clicked.connect(self._on_open_scan_dialog)
        top_ctrl_layout.addWidget(self.btn_open_scan)

        self.combo_presets = QComboBox()
        self._populate_presets_combo()
        self.combo_presets.currentIndexChanged.connect(self._on_preset_selected)
        top_ctrl_layout.addWidget(self.combo_presets)

        self.btn_save_preset = QPushButton("Сохранить пресет...")
        self.btn_save_preset.clicked.connect(self._on_save_preset_dialog)
        top_ctrl_layout.addWidget(self.btn_save_preset)

        self.btn_mitbih = QPushButton("База PhysioNet MIT-BIH...")
        self.btn_mitbih.clicked.connect(self._on_mitbih_dialog)
        top_ctrl_layout.addWidget(self.btn_mitbih)

        self.btn_synth = QPushButton("Синтез ЭКГ...")
        self.btn_synth.clicked.connect(self._on_synth_dialog)
        top_ctrl_layout.addWidget(self.btn_synth)

        left_layout.addWidget(top_ctrl_group)

        # 2. Image View with ROI
        img_group = QGroupBox("Скан ЭКГ с рамкой выделения (ROI)")
        img_layout = QVBoxLayout(img_group)
        img_layout.setContentsMargins(4, 4, 4, 4)

        self.image_plot_widget = pg.PlotWidget()
        self.image_plot_widget.setLabel("bottom", "Пиксели (X)")
        self.image_plot_widget.setLabel("left", "Пиксели (Y)")
        self.image_plot_widget.invertY(True)  # Standard image coordinates (row 0 at top)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.image_plot_widget.addItem(self.image_item)
        img_layout.addWidget(self.image_plot_widget)

        # ROI control buttons
        roi_btns_layout = QHBoxLayout()
        self.btn_add_roi = QPushButton("Добавить ROI")
        self.btn_add_roi.clicked.connect(self._on_add_roi)
        roi_btns_layout.addWidget(self.btn_add_roi)

        self.btn_del_roi = QPushButton("Удалить активный ROI")
        self.btn_del_roi.clicked.connect(self._on_delete_active_roi)
        roi_btns_layout.addWidget(self.btn_del_roi)

        self.btn_set_reference = QPushButton("Зафиксировать как эталон (Норма)")
        self.btn_set_reference.clicked.connect(self._on_set_reference)
        roi_btns_layout.addWidget(self.btn_set_reference)

        self.lbl_reference_status = QLabel("Эталон: Не задан")
        self.lbl_reference_status.setStyleSheet("color: #ffaa00; font-weight: bold;")
        roi_btns_layout.addWidget(self.lbl_reference_status)

        img_layout.addLayout(roi_btns_layout)
        left_layout.addWidget(img_group, stretch=1)

        # 3. Extraction & Calibration Parameters
        params_group = QGroupBox("Параметры оцифровки и вложения")
        params_layout = QHBoxLayout(params_group)
        params_layout.setContentsMargins(6, 6, 6, 6)

        # Column 1: Extraction
        form1 = QFormLayout()
        self.combo_method = QComboBox()
        self.combo_method.addItems(["Витерби (DP)", "Поколоночный"])
        self.combo_method.currentIndexChanged.connect(self._trigger_reanalysis)
        form1.addRow("Метод:", self.combo_method)

        self.spin_thresh = QSpinBox()
        self.spin_thresh.setRange(5, 240)
        self.spin_thresh.setValue(50)
        self.spin_thresh.valueChanged.connect(self._trigger_reanalysis)
        form1.addRow("Порог яркости:", self.spin_thresh)

        self.spin_smooth = QSpinBox()
        self.spin_smooth.setRange(3, 51)
        self.spin_smooth.setSingleStep(2)
        self.spin_smooth.setValue(11)
        self.spin_smooth.valueChanged.connect(self._trigger_reanalysis)
        form1.addRow("Окно фильтра:", self.spin_smooth)

        self.chk_baseline = QCheckBox("Удаление дрейфа изолинии")
        self.chk_baseline.setChecked(True)
        self.chk_baseline.setToolTip("High-pass фильтр Баттерворта (0.5 Гц) для устранения наклона и волны бумаги")
        self.chk_baseline.toggled.connect(self._on_baseline_toggled)
        form1.addRow(self.chk_baseline)
        params_layout.addLayout(form1)

        # Column 2: Embedding
        form2 = QFormLayout()
        h_tau = QHBoxLayout()
        self.spin_tau = QSpinBox()
        self.spin_tau.setRange(1, 100)
        self.spin_tau.setValue(6)
        self.spin_tau.valueChanged.connect(self._trigger_reembedding)
        h_tau.addWidget(self.spin_tau)

        self.btn_auto_tau = QPushButton("Авто (AMI)")
        self.btn_auto_tau.clicked.connect(self._on_auto_tau_click)
        h_tau.addWidget(self.btn_auto_tau)
        form2.addRow("Задержка (τ):", h_tau)

        self.spin_dim = QSpinBox()
        self.spin_dim.setRange(2, 6)
        self.spin_dim.setValue(3)
        self.spin_dim.valueChanged.connect(self._trigger_reembedding)
        form2.addRow("Размерность (d):", self.spin_dim)

        self.spin_px_per_mm = QDoubleSpinBox()
        self.spin_px_per_mm.setRange(1.0, 100.0)
        self.spin_px_per_mm.setValue(10.0)
        self.spin_px_per_mm.valueChanged.connect(self._on_calibration_changed)
        form2.addRow("Пикс / мм:", self.spin_px_per_mm)

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["25 мм/с", "50 мм/с"])
        self.combo_speed.currentIndexChanged.connect(self._on_calibration_changed)
        form2.addRow("Скорость:", self.combo_speed)

        self.combo_gain = QComboBox()
        self.combo_gain.addItems(["5 мм/мВ", "10 мм/мВ", "20 мм/мВ"])
        self.combo_gain.setCurrentIndex(1)
        self.combo_gain.currentIndexChanged.connect(self._on_calibration_changed)
        form2.addRow("Усиление:", self.combo_gain)
        params_layout.addLayout(form2)

        left_layout.addWidget(params_group)

        splitter.addWidget(left_widget)

        # RIGHT PANEL: Visualizations (Signal, 3D Attractor, Persistence) & Metrics
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(6)

        # Top Right: Signal Plot
        sig_group = QGroupBox("Оцифрованный сигнал x(t)")
        sig_layout = QVBoxLayout(sig_group)
        sig_layout.setContentsMargins(4, 4, 4, 4)
        self.signal_plot_widget = pg.PlotWidget()
        self.signal_plot_widget.setLabel("bottom", "Время (мс)")
        self.signal_plot_widget.setLabel("left", "Амплитуда (Z-score)")
        self.signal_plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.signal_curve = self.signal_plot_widget.plot(pen=pg.mkPen("#00ccff", width=1.5))
        self.r_peaks_scatter = pg.ScatterPlotItem(
            size=9,
            symbol="t",
            pen=pg.mkPen("#ffffff", width=1),
            brush=pg.mkBrush("#ff3333"),
            name="R-пики",
        )
        self.signal_plot_widget.addItem(self.r_peaks_scatter)
        sig_layout.addWidget(self.signal_plot_widget)

        # R-peaks toggle & HRV summary strip
        hrv_bar = QHBoxLayout()
        self.chk_show_rpeaks = QCheckBox("Показать R-пики")
        self.chk_show_rpeaks.setChecked(True)
        self.chk_show_rpeaks.toggled.connect(self._update_r_peaks_overlay)
        hrv_bar.addWidget(self.chk_show_rpeaks)

        self.lbl_hrv_summary = QLabel("R-пиков: — | ЧСС: — уд/мин | SDNN: — мс | RMSSD: — мс | Ампл. R: — мВ")
        self.lbl_hrv_summary.setStyleSheet("color: #38bdf8; font-weight: 600;")
        hrv_bar.addWidget(self.lbl_hrv_summary)
        hrv_bar.addStretch()
        sig_layout.addLayout(hrv_bar)
        right_layout.addWidget(sig_group, stretch=1)

        # Middle Right: Split 3D Attractor and Persistence Diagram
        mid_splitter = QSplitter(Qt.Horizontal)

        # 3D Attractor
        attractor_group = QGroupBox("Аттрактор Такенса (x(t), x(t+τ), x(t+2τ))")
        attractor_layout = QVBoxLayout(attractor_group)
        attractor_layout.setContentsMargins(4, 4, 4, 4)

        try:
            self.gl_view = GLViewWidget()
            self.gl_view.setCameraPosition(distance=10, elevation=25, azimuth=45)
            self.gl_ref_scatter = GLScatterPlotItem(glOptions="translucent")
            self.gl_ref_scatter.setVisible(False)
            self.gl_view.addItem(self.gl_ref_scatter)
            self.gl_scatter = GLScatterPlotItem(glOptions="opaque")
            self.gl_view.addItem(self.gl_scatter)
            attractor_layout.addWidget(self.gl_view)
            self.has_opengl = True
        except Exception:
            self.has_opengl = False
            self.gl_fallback_plot = pg.PlotWidget()
            self.gl_fallback_plot.setLabel("bottom", "x(t)")
            self.gl_fallback_plot.setLabel("left", "x(t+τ)")
            self.gl_fallback_ref_curve = self.gl_fallback_plot.plot(
                pen=pg.mkPen(QColor(96, 165, 250, 110), width=1),
                name="Эталон (Норма)",
            )
            self.gl_fallback_ref_curve.setVisible(False)
            self.gl_fallback_curve = self.gl_fallback_plot.plot(
                pen=pg.mkPen("#3388ff", width=1),
            )
            attractor_layout.addWidget(self.gl_fallback_plot)

        # Auto-rotation & Reference overlay checkboxes
        h_rot = QHBoxLayout()
        self.chk_rotate = QCheckBox("Вращение 3D")
        self.chk_rotate.toggled.connect(self._toggle_rotation)
        h_rot.addWidget(self.chk_rotate)

        self.chk_overlay_ref = QCheckBox("Наложить эталон")
        self.chk_overlay_ref.setEnabled(False)
        self.chk_overlay_ref.setToolTip("Сначала зафиксируйте эталон (Норма)")
        self.chk_overlay_ref.toggled.connect(self._on_overlay_ref_toggled)
        h_rot.addWidget(self.chk_overlay_ref)
        h_rot.addStretch()
        attractor_layout.addLayout(h_rot)

        mid_splitter.addWidget(attractor_group)

        # Persistence Diagram
        dgm_group = QGroupBox("Диаграмма персистентности (Ripser)")
        dgm_layout = QVBoxLayout(dgm_group)
        dgm_layout.setContentsMargins(4, 4, 4, 4)
        self.dgm_plot_widget = pg.PlotWidget()
        self.dgm_plot_widget.setLabel("bottom", "Рождение (Birth)")
        self.dgm_plot_widget.setLabel("left", "Смерть (Death)")
        self.dgm_plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.dgm_plot_widget.addLegend(offset=(10, 10))

        # Identity diagonal
        self.dgm_diagonal = self.dgm_plot_widget.plot(pen=pg.mkPen("#888888", style=Qt.DashLine))
        self.dgm_h0_scatter = pg.ScatterPlotItem(
            size=6, pen=pg.mkPen(None), brush=pg.mkBrush("#3388ff"), name="H0 (компоненты)"
        )
        self.dgm_h1_scatter = pg.ScatterPlotItem(
            size=9, symbol="t", pen=pg.mkPen(None), brush=pg.mkBrush("#ff3333"), name="H1 (циклы)"
        )
        self.dgm_plot_widget.addItem(self.dgm_h0_scatter)
        self.dgm_plot_widget.addItem(self.dgm_h1_scatter)
        dgm_layout.addWidget(self.dgm_plot_widget)

        mid_splitter.addWidget(dgm_group)
        right_layout.addWidget(mid_splitter, stretch=2)

        # Bottom Right: Metrics Table
        metrics_group = QGroupBox("Вычисленные топологические метрики (TDA)")
        metrics_layout = QVBoxLayout(metrics_group)
        metrics_layout.setContentsMargins(4, 4, 4, 4)

        live_headers = [
            "Max H1", "Mean H1", "Значимых H1", "Сумма H1",
            "Энтропия H0", "Энтропия H1", "H1 L2-норма",
            "Вассерштейн", "Боттлнек",
        ]
        live_tooltips = [
            "Максимальное время жизни цикла в H1",
            "Среднее время жизни циклов в H1",
            "Количество значимых циклов H1 выше шумового порога",
            "Суммарная персистентность всех циклов H1",
            "Персистентная энтропия H0",
            "Персистентная энтропия H1",
            "L2-норма персистентности циклов H1",
            "Расстояние Вассерштейна до эталона (Норма)",
            "Расстояние Боттлнека до эталона (Норма)",
        ]
        self.table_metrics = QTableWidget(1, len(live_headers))
        self.table_metrics.setHorizontalHeaderLabels(live_headers)
        for idx, tip in enumerate(live_tooltips):
            item = self.table_metrics.horizontalHeaderItem(idx)
            if item is not None:
                item.setToolTip(tip)
        self.table_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_metrics.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        self.table_metrics.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.table_metrics.verticalHeader().setVisible(False)
        self.table_metrics.setFixedHeight(72)
        metrics_layout.addWidget(self.table_metrics)

        # Button to add to batch
        h_batch_add = QHBoxLayout()
        self.btn_add_to_batch = QPushButton("Добавить участок в сводную таблицу")
        self.btn_add_to_batch.setStyleSheet("background-color: #24527a; font-weight: 600; padding: 7px 14px;")
        self.btn_add_to_batch.clicked.connect(self._on_add_to_batch_table)
        h_batch_add.addWidget(self.btn_add_to_batch)
        metrics_layout.addLayout(h_batch_add)

        right_layout.addWidget(metrics_group)

        splitter.addWidget(right_widget)
        splitter.setSizes([650, 750])

    # -------------------------------------------------------------------------
    # TAB 2: Parameter Justification & Validation
    # -------------------------------------------------------------------------
    def _build_tab_validation(self, parent: QWidget) -> None:
        main_layout = QVBoxLayout(parent)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Top row: AMI and FNN plots
        top_splitter = QSplitter(Qt.Horizontal)

        # AMI Plot
        ami_group = QGroupBox("1. Взаимная информация AMI(τ) — выбор оптимальной задержки")
        ami_layout = QVBoxLayout(ami_group)
        self.ami_plot = pg.PlotWidget()
        self.ami_plot.setLabel("bottom", "Задержка τ (отсчёты)")
        self.ami_plot.setLabel("left", "AMI (бит)")
        self.ami_plot.showGrid(x=True, y=True, alpha=0.3)
        self.ami_curve = self.ami_plot.plot(pen=pg.mkPen("#00ffcc", width=2))
        self.ami_marker = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ff3333", width=2, style=Qt.DashLine))
        self.ami_plot.addItem(self.ami_marker)
        self.lbl_ami_opt = QLabel("Оптимальный τ (1-й локальный минимум): —")
        self.lbl_ami_opt.setStyleSheet("font-weight: bold; color: #00ffcc;")
        ami_layout.addWidget(self.ami_plot)
        ami_layout.addWidget(self.lbl_ami_opt)
        top_splitter.addWidget(ami_group)

        # FNN Plot
        fnn_group = QGroupBox("2. Метод ложных соседей FNN(d) — обоснование размерности")
        fnn_layout = QVBoxLayout(fnn_group)
        self.fnn_plot = pg.PlotWidget()
        self.fnn_plot.setLabel("bottom", "Размерность d")
        self.fnn_plot.setLabel("left", "Доля FNN (%)")
        self.fnn_plot.showGrid(x=True, y=True, alpha=0.3)
        self.fnn_curve = self.fnn_plot.plot(pen=pg.mkPen("#ff9933", width=2), symbol="o", symbolSize=8)
        self.lbl_fnn_opt = QLabel("Оптимальная размерность вложения d: —")
        self.lbl_fnn_opt.setStyleSheet("font-weight: bold; color: #ff9933;")
        fnn_layout.addWidget(self.fnn_plot)
        fnn_layout.addWidget(self.lbl_fnn_opt)
        top_splitter.addWidget(fnn_group)

        main_layout.addWidget(top_splitter, stretch=1)

        # Bottom row: AAFT Surrogate test
        surr_group = QGroupBox("3. Тест суррогатных данных (AAFT) — проверка нелинейности динамики")
        surr_layout = QVBoxLayout(surr_group)

        ctrl_layout = QHBoxLayout()
        ctrl_layout.addWidget(QLabel("Число суррогатов N:"))
        self.spin_surr_n = QSpinBox()
        self.spin_surr_n.setRange(5, 100)
        self.spin_surr_n.setValue(20)
        ctrl_layout.addWidget(self.spin_surr_n)

        ctrl_layout.addWidget(QLabel("Метрика:"))
        self.combo_surr_metric = QComboBox()
        self.combo_surr_metric.addItems([
            "max_h1_persistence", "h1_l2_norm", "mean_h1_persistence", "persistent_entropy_h1"
        ])
        ctrl_layout.addWidget(self.combo_surr_metric)

        self.btn_run_surr = QPushButton("Запустить тест суррогатов")
        self.btn_run_surr.setStyleSheet("background-color: #1b633b; font-weight: 600; padding: 7px 14px;")
        self.btn_run_surr.clicked.connect(self._on_run_surrogate_test)
        ctrl_layout.addWidget(self.btn_run_surr)
        ctrl_layout.addStretch()
        surr_layout.addLayout(ctrl_layout)

        # Surrogate distribution plot + stats
        surr_split = QSplitter(Qt.Horizontal)
        self.surr_plot = pg.PlotWidget()
        self.surr_plot.setLabel("bottom", "Значение метрики")
        self.surr_plot.setLabel("left", "Частота / Номер")
        self.surr_plot.showGrid(x=True, y=True, alpha=0.3)
        self.surr_real_line = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ff0000", width=2.5))
        self.surr_plot.addItem(self.surr_real_line)
        surr_split.addWidget(self.surr_plot)

        # Stats info box
        stats_widget = QWidget()
        stats_layout = QVBoxLayout(stats_widget)
        self.lbl_surr_real = QLabel("Реальный сигнал: —")
        self.lbl_surr_mean = QLabel("Суррогаты (Mean ± Std): —")
        self.lbl_surr_z = QLabel("Z-оценка (z-score): —")
        self.lbl_surr_p = QLabel("p-value: —")
        self.lbl_surr_verdict = QLabel("Заключение: запустите тест")
        self.lbl_surr_verdict.setStyleSheet("font-size: 13px; font-weight: bold; color: #ffcc00;")
        for w in [self.lbl_surr_real, self.lbl_surr_mean, self.lbl_surr_z, self.lbl_surr_p, self.lbl_surr_verdict]:
            stats_layout.addWidget(w)
        stats_layout.addStretch()
        surr_split.addWidget(stats_widget)

        surr_layout.addWidget(surr_split)
        main_layout.addWidget(surr_group, stretch=1)

    # -------------------------------------------------------------------------
    # TAB 3: Batch Experiment & Export
    # -------------------------------------------------------------------------
    def _build_tab_batch(self, parent: QWidget) -> None:
        main_layout = QVBoxLayout(parent)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Top Action Bar
        top_bar = QHBoxLayout()
        self.btn_batch_select_files = QPushButton("Загрузить файлы / папку для пакета...")
        self.btn_batch_select_files.clicked.connect(self._on_batch_select_files_dialog)
        top_bar.addWidget(self.btn_batch_select_files)

        self.btn_batch_run_files = QPushButton("Пакетный расчёт выбранных файлов (0)")
        self.btn_batch_run_files.setEnabled(False)
        self.btn_batch_run_files.clicked.connect(self._on_batch_run_files)
        top_bar.addWidget(self.btn_batch_run_files)

        self.btn_batch_current_rois = QPushButton("Рассчитать все активные ROI")
        self.btn_batch_current_rois.clicked.connect(self._on_batch_calc_current_rois)
        top_bar.addWidget(self.btn_batch_current_rois)

        self.btn_clear_table = QPushButton("Очистить таблицу")
        self.btn_clear_table.clicked.connect(self._on_clear_batch_table)
        top_bar.addWidget(self.btn_clear_table)

        top_bar.addStretch()

        self.btn_export_csv = QPushButton("Экспорт в CSV")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        top_bar.addWidget(self.btn_export_csv)

        self.btn_export_xlsx = QPushButton("Экспорт в Excel (.xlsx)")
        self.btn_export_xlsx.setStyleSheet("background-color: #1b633b; font-weight: 600; padding: 7px 14px;")
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        top_bar.addWidget(self.btn_export_xlsx)

        self.btn_export_figs = QPushButton("Экспорт графиков (300 DPI PNG, SVG)")
        self.btn_export_figs.setStyleSheet("background-color: #5c3577; font-weight: 600; padding: 7px 14px;")
        self.btn_export_figs.clicked.connect(self._on_export_figures)
        top_bar.addWidget(self.btn_export_figs)

        main_layout.addLayout(top_bar)

        # Batch Table
        self.batch_headers = [
            "Источник", "Участок (ROI)", "Метод", "τ", "d",
            "R-пиков", "ЧСС ср (уд/мин)", "ЧСС мин (уд/мин)", "ЧСС макс (уд/мин)",
            "Mean RR (мс)", "SDNN (мс)", "RMSSD (мс)", "pNN50 (%)", "CV_RR (%)", "Ампл. R (мВ)",
            "Max H1", "Mean H1", "Значимых H1", "Сумма H1",
            "Энтропия H0", "Энтропия H1", "H1 L2-норма", "Вассерштейн", "Боттлнек",
        ]
        batch_tooltips = [
            "Имя файла скана или записи",
            "Выделенная область интереса (ROI)",
            "Алгоритм оцифровки кривой",
            "Задержка вложения Такенса τ",
            "Размерность вложения Такенса d",
            "Количество обнаруженных R-пиков в окне ROI",
            "Средняя частота сердечных сокращений (уд/мин)",
            "Минимальная мгновенная ЧСС (уд/мин)",
            "Максимальная мгновенная ЧСС (уд/мин)",
            "Средний R-R интервал (мс)",
            "Стандартное отклонение R-R интервалов (мс)",
            "Корень из среднего квадратов разностей соседних R-R (мс)",
            "Доля соседних R-R интервалов с разницей > 50 мс (%)",
            "Коэффициент вариации R-R интервалов SDNN / Mean_RR * 100 (%)",
            "Средняя амплитуда R-зубца относительно изолинии (мВ)",
            "Максимальное время жизни цикла H1",
            "Среднее время жизни циклов H1",
            "Число значимых циклов H1 выше порога",
            "Суммарная персистентность циклов H1",
            "Персистентная энтропия H0",
            "Персистентная энтропия H1",
            "L2-норма персистентности H1",
            "Расстояние Вассерштейна к эталону (Норма)",
            "Расстояние Боттлнека к эталону (Норма)",
        ]
        self.batch_table = QTableWidget(0, len(self.batch_headers))
        self.batch_table.setHorizontalHeaderLabels(self.batch_headers)
        for idx, tip in enumerate(batch_tooltips):
            item = self.batch_table.horizontalHeaderItem(idx)
            if item is not None:
                item.setToolTip(tip)
        self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.batch_table.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        self.batch_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.batch_table.setAlternatingRowColors(True)
        main_layout.addWidget(self.batch_table, stretch=1)

    # =========================================================================
    # Styling
    # =========================================================================

    def _apply_styling(self) -> None:
        """Apply modern dark scientific styling with clean typography."""
        qss = """
        QMainWindow, QWidget {
            background-color: #17181c;
            color: #d1d5db;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 12px;
        }
        QGroupBox {
            border: 1px solid #2e3342;
            border-radius: 6px;
            margin-top: 10px;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-weight: 600;
            font-size: 12px;
            color: #38bdf8;
            padding-top: 12px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QPushButton {
            background-color: #262933;
            border: 1px solid #3b4252;
            border-radius: 4px;
            padding: 6px 14px;
            color: #f1f5f9;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 12px;
            font-weight: 500;
        }
        QPushButton:hover {
            background-color: #323745;
            border-color: #38bdf8;
            color: #ffffff;
        }
        QPushButton:pressed {
            background-color: #1b1d24;
            border-color: #0284c7;
        }
        QPushButton:disabled {
            background-color: #1c1e24;
            color: #64748b;
            border-color: #2a2e38;
        }
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
            background-color: #21242c;
            border: 1px solid #373e4d;
            border-radius: 4px;
            padding: 5px 8px;
            color: #f8fafc;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 12px;
        }
        QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
            border-color: #4f5b70;
        }
        QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
            border-color: #38bdf8;
        }
        QComboBox::drop-down {
            border: none;
            width: 20px;
        }
        QTabWidget::pane {
            border: 1px solid #2e3342;
            background: #17181c;
            border-top: 1px solid #2e3342;
        }
        QTabBar::tab {
            background: #20232b;
            color: #94a3b8;
            padding: 8px 18px;
            border-top-left-radius: 5px;
            border-top-right-radius: 5px;
            margin-right: 3px;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 12px;
            font-weight: 600;
        }
        QTabBar::tab:hover {
            background: #282c37;
            color: #e2e8f0;
        }
        QTabBar::tab:selected {
            background: #17181c;
            color: #38bdf8;
            border: 1px solid #2e3342;
            border-bottom: 2px solid #17181c;
        }
        QTableWidget {
            background-color: #1c1e24;
            gridline-color: #2b303d;
            border: 1px solid #2e3342;
            color: #e2e8f0;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 12px;
        }
        QHeaderView::section {
            background-color: #232731;
            color: #38bdf8;
            padding: 5px 8px;
            border: 1px solid #2e3342;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 11px;
            font-weight: 600;
        }
        QScrollBar:vertical {
            background: #1a1c22;
            width: 10px;
            margin: 0;
        }
        QScrollBar:horizontal {
            background: #1a1c22;
            height: 10px;
            margin: 0;
        }
        QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
            background: #333a48;
            min-height: 20px;
            min-width: 20px;
            border-radius: 4px;
        }
        QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {
            background: #475266;
        }
        QStatusBar {
            background-color: #121317;
            color: #94a3b8;
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            font-size: 11px;
            border-top: 1px solid #232731;
        }
        QCheckBox {
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
            color: #cbd5e1;
            spacing: 6px;
        }
        QLabel {
            font-family: 'Segoe UI', 'Inter', 'IBM Plex Sans', sans-serif;
        }
        """
        self.setStyleSheet(qss)

    # =========================================================================
    # Data Loading & ROI Handlers
    # =========================================================================

    def _populate_presets_combo(self) -> None:
        """Populate preset combobox with synthetic demos, sample scans, and user presets."""
        self.combo_presets.blockSignals(True)
        self.combo_presets.clear()
        self.combo_presets.addItem("Выберите предустановку...", None)

        demos = get_demo_presets()
        for d in demos:
            self.combo_presets.addItem(d["label"], d)

        samples = discover_sample_scans()
        for s in samples:
            self.combo_presets.addItem(s["label"], s)

        user_presets = load_user_presets()
        for u in user_presets:
            lbl = u.get("label", "Пользовательский")
            self.combo_presets.addItem(f"Пресет: {lbl}", u)

        self.combo_presets.blockSignals(False)

    def _on_save_preset_dialog(self) -> None:
        """Save current ROI configuration as a user preset in user_presets.json."""
        if self.current_image_array is None or not self.rois:
            QMessageBox.information(self, "Сохранить пресет", "Нет активного скана или рамки ROI для сохранения.")
            return

        name, ok = QInputDialog.getText(self, "Сохранить пресет", "Введите название нового пресета:")
        if not ok or not name.strip():
            return

        roi = self.rois[self.active_roi_index]
        pos = roi.pos()
        size = roi.size()
        h, w = self.current_image_array.shape

        preset_data = {
            "id": f"user_{name.strip()}",
            "label": name.strip(),
            "type": "user",
            "filename": self.current_image_path or "",
            "x_start_ratio": float(pos[0] / max(w, 1)),
            "x_end_ratio": float((pos[0] + size[0]) / max(w, 1)),
            "y_start_ratio": float(pos[1] / max(h, 1)),
            "y_end_ratio": float((pos[1] + size[1]) / max(h, 1)),
            "method": "viterbi" if self.combo_method.currentIndex() == 0 else "columnwise",
            "threshold": float(self.spin_thresh.value()),
            "smoothing": int(self.spin_smooth.value()),
            "tau": int(self.spin_tau.value()),
            "dim": int(self.spin_dim.value()),
        }
        save_user_preset(preset_data)
        self._populate_presets_combo()
        self.status_bar.showMessage(f"Пресет '{name.strip()}' успешно сохранён.")

    def _load_initial_sample(self) -> None:
        """Load first available sample scan or fallback to synthetic demo on startup."""
        samples = discover_sample_scans()
        if samples:
            self._load_ecg_by_config(samples[0])
            return

        demos = get_demo_presets()
        if demos:
            self._load_ecg_by_config(demos[0])

    def _on_preset_selected(self, index: int) -> None:
        if index <= 0:
            return
        cfg = self.combo_presets.itemData(index)
        if cfg:
            self._load_ecg_by_config(cfg)

    def _load_ecg_by_config(self, cfg: dict) -> None:
        cfg_type = cfg.get("type", "file")
        filename = cfg.get("filename", "")

        # 1. Synthetic Demo Presets (work on any machine with zero external files)
        if cfg_type == "synthetic" or str(filename).startswith("synthetic:"):
            ecg_type = cfg.get("ecg_type", "normal_sinus")
            img_rgb, _, _ = generate_synthetic_ecg(
                ecg_type=ecg_type, duration_s=4.0, fs=250, noise_level=0.02, add_grid=True
            )
            gray = np.mean(img_rgb, axis=2).astype(np.uint8)
            self.current_image_path = cfg.get("label", "Синтетический скан")
            self.current_image_array = gray
            self.image_item.setImage(gray)
            self.image_plot_widget.autoRange()

            self._clear_rois()
            h, w = gray.shape
            x0 = int(w * cfg.get("x_start_ratio", 0.05))
            x1 = int(w * cfg.get("x_end_ratio", 0.95))
            y0 = int(h * cfg.get("y_start_ratio", 0.15))
            y1 = int(h * cfg.get("y_end_ratio", 0.85))

            self.status_bar.showMessage(f"Загружен пресет: {cfg.get('label')}")
            self._create_roi(pos=(x0, y0), size=(x1 - x0, y1 - y0), name=cfg.get("label", "Демо"))
            return

        # 2. File-based Scans / User Presets
        filepath = cfg.get("filename") or cfg.get("image_path", "")
        if not filepath:
            return

        if not os.path.isfile(filepath):
            resolved = resource_path(filepath)
            if os.path.isfile(resolved):
                filepath = resolved
            else:
                self.status_bar.showMessage(f"Файл не найден: {filepath}. Загрузите скан через 'Открыть скан...'")
                return

        try:
            img = load_ecg_image(filepath)
            self.current_image_path = filepath
            self.current_image_array = img
            self.image_item.setImage(img)
            self.image_plot_widget.autoRange()

            self._clear_rois()
            h, w = img.shape
            x0 = int(w * cfg.get("x_start_ratio", 0.05))
            x1 = int(w * cfg.get("x_end_ratio", 0.95))
            y0 = int(h * cfg.get("y_start_ratio", 0.20))
            y1 = int(h * cfg.get("y_end_ratio", 0.50))

            for w_spin, key in (
                (self.spin_thresh, "threshold"),
                (self.spin_smooth, "smoothing"),
                (self.spin_tau, "tau"),
                (self.spin_dim, "dim"),
            ):
                if key in cfg:
                    w_spin.blockSignals(True)
                    w_spin.setValue(cfg[key])
                    w_spin.blockSignals(False)

            self.status_bar.showMessage(f"Загружен скан: {os.path.basename(filepath)} ({cfg.get('label')})")
            self._create_roi(pos=(x0, y0), size=(x1 - x0, y1 - y0), name=cfg.get("label", "Участок"))
        except Exception as exc:
            self.status_bar.showMessage(f"Ошибка загрузки {filepath}: {exc}")

    def _on_open_scan_dialog(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Выберите скан ЭКГ", "", "Изображения (*.png *.jpg *.jpeg *.bmp)"
        )
        if filepath:
            try:
                img = load_ecg_image(filepath)
                self.current_image_path = filepath
                self.current_image_array = img
                self.image_item.setImage(img)
                self.image_plot_widget.autoRange()

                self._clear_rois()
                h, w = img.shape
                self.status_bar.showMessage(f"Загружен файл: {os.path.basename(filepath)}")
                # Default ROI in the middle
                self._create_roi(pos=(int(w * 0.1), int(h * 0.2)), size=(int(w * 0.8), int(h * 0.3)), name="Участок 1")
            except Exception as exc:
                QMessageBox.critical(self, "Ошибка", f"Не удалось открыть файл:\n{exc}")

    def _on_mitbih_dialog(self) -> None:
        """Dialog to select MIT-BIH record from PhysioNet."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Загрузка записи PhysioNet MIT-BIH")
        layout = QFormLayout(dialog)

        combo_records = QComboBox()
        combo_records.addItems(list_mitbih_records())
        layout.addRow("Номер записи:", combo_records)

        spin_duration = QSpinBox()
        spin_duration.setRange(2, 60)
        spin_duration.setValue(10)
        layout.addRow("Длительность (с):", spin_duration)

        btn_load = QPushButton("Загрузить")
        layout.addRow(btn_load)

        def do_load():
            rec_id = combo_records.currentText()
            dur = spin_duration.value()
            dialog.accept()
            self._load_mitbih_record_async(rec_id, dur)

        btn_load.clicked.connect(do_load)
        dialog.exec()

    def _load_mitbih_record_async(self, record_name: str, duration_s: int) -> None:
        self.status_bar.showMessage(f"Загрузка MIT-BIH {record_name} из PhysioNet...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        class LoadThread(QThread):
            success = Signal(object, float)
            error = Signal(str)

            def run(self):
                try:
                    sig, fs = load_mitbih_record(record_name)
                    self.success.emit(sig, fs)
                except Exception as e:
                    self.error.emit(str(e))

        thread = LoadThread(self)

        def on_success(full_sig, fs):
            self.progress_bar.setVisible(False)
            max_pts = int(duration_s * fs)
            raw_mv = full_sig[:max_pts].astype(np.float64)
            sig_mv = (
                remove_baseline_wander(raw_mv, fs=float(fs), cutoff_hz=0.5)
                if self.chk_baseline.isChecked()
                else (raw_mv - np.median(raw_mv))
            )
            signal_slice = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)

            self.current_raw_mitbih_mv = raw_mv
            self.current_signal_is_mitbih = True
            self.current_fs = float(fs)
            self.current_signal_mv = sig_mv
            self.current_signal = signal_slice
            self.current_image_path = f"MIT-BIH {record_name}"
            self._update_signal_plot(signal_slice, fs=float(fs))
            self._trigger_reembedding()
            self.status_bar.showMessage(f"MIT-BIH {record_name} загружен ({duration_s} с, {len(signal_slice)} отсчётов)")

        def on_error(err):
            self.progress_bar.setVisible(False)
            QMessageBox.critical(self, "Ошибка загрузки MIT-BIH", f"Не удалось загрузить запись:\n{err}")

        thread.success.connect(on_success)
        thread.error.connect(on_error)
        thread.start()

    def _on_synth_dialog(self) -> None:
        """Dialog to generate synthetic ECG scan."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Генератор синтетических сканов ЭКГ")
        layout = QFormLayout(dialog)

        combo_type = QComboBox()
        combo_type.addItem("Синусовый ритм (Норма)", "normal_sinus")
        combo_type.addItem("Желудочковая экстрасистолия", "extrasystole")
        combo_type.addItem("Фибрилляция предсердий", "afib")
        layout.addRow("Тип ритма:", combo_type)

        spin_dur = QDoubleSpinBox()
        spin_dur.setRange(2.0, 15.0)
        spin_dur.setValue(5.0)
        layout.addRow("Длительность (с):", spin_dur)

        spin_noise = QDoubleSpinBox()
        spin_noise.setRange(0.0, 0.2)
        spin_noise.setSingleStep(0.01)
        spin_noise.setValue(0.02)
        layout.addRow("Шум:", spin_noise)

        chk_grid = QCheckBox("Сетка миллиметровки")
        chk_grid.setChecked(True)
        layout.addRow(chk_grid)

        btn_gen = QPushButton("Сгенерировать скан")
        layout.addRow(btn_gen)

        def do_gen():
            ecg_type = combo_type.currentData()
            dur = spin_dur.value()
            noise = spin_noise.value()
            grid = chk_grid.isChecked()
            dialog.accept()

            img, gt, t = generate_synthetic_ecg(
                ecg_type=ecg_type, duration_s=dur, fs=500, noise_level=noise, add_grid=grid
            )
            self.current_image_path = f"Синтез ({combo_type.currentText()})"
            # Convert RGB image to grayscale for display & digitizer
            gray = np.mean(img, axis=2).astype(np.uint8)
            self.current_image_array = gray
            self.image_item.setImage(gray)
            self.image_plot_widget.autoRange()

            self._clear_rois()
            h, w = gray.shape
            self.status_bar.showMessage(f"Сгенерирован синтетический скан: {combo_type.currentText()}")
            self._create_roi(pos=(int(w * 0.05), int(h * 0.1)), size=(int(w * 0.9), int(h * 0.8)), name=combo_type.currentText())

        btn_gen.clicked.connect(do_gen)
        dialog.exec()

    # -------------------------------------------------------------------------
    # ROI Management
    # -------------------------------------------------------------------------

    def _create_roi(self, pos: Tuple[int, int], size: Tuple[int, int], name: str = "ROI") -> pg.RectROI:
        color_hex = self.roi_colors[len(self.rois) % len(self.roi_colors)]
        roi = pg.RectROI(pos, size, pen=pg.mkPen(color_hex, width=2.5))
        roi.addScaleHandle([1, 1], [0, 0])
        roi.addScaleHandle([0, 0], [1, 1])
        roi.sigRegionChangeFinished.connect(lambda _r=None, r=roi: self._on_roi_changed(r, debounced=True))
        self.image_plot_widget.addItem(roi)
        self.rois.append(roi)
        self.active_roi_index = len(self.rois) - 1
        self._on_roi_changed(roi, debounced=False)
        return roi

    def _on_add_roi(self) -> None:
        if self.current_image_array is None:
            return
        h, w = self.current_image_array.shape
        offset = len(self.rois) * 30
        self._create_roi(
            pos=(int(w * 0.2) + offset, int(h * 0.2) + offset),
            size=(int(w * 0.4), int(h * 0.3)),
            name=f"Участок {len(self.rois) + 1}",
        )

    def _on_delete_active_roi(self) -> None:
        if not self.rois:
            return
        roi = self.rois[self.active_roi_index]
        self.image_plot_widget.removeItem(roi)
        self.rois.pop(self.active_roi_index)
        self.active_roi_index = max(0, len(self.rois) - 1)
        if self.rois:
            self._on_roi_changed(self.rois[self.active_roi_index], debounced=False)

    def _clear_rois(self) -> None:
        self._roi_debounce_timer.stop()
        self._analysis_request_id += 1
        for roi in self.rois:
            self.image_plot_widget.removeItem(roi)
        self.rois.clear()
        self.active_roi_index = 0

    def _on_roi_changed(self, roi: pg.RectROI, debounced: bool = True) -> None:
        if roi in self.rois:
            self.active_roi_index = self.rois.index(roi)
        self._analysis_request_id += 1
        if debounced:
            self._roi_debounce_timer.start(150)
        else:
            self._roi_debounce_timer.stop()
            self._trigger_reanalysis()

    # -------------------------------------------------------------------------
    # Processing Pipeline (Digitization -> Embedding -> TDA)
    # -------------------------------------------------------------------------

    def _register_worker(self, kind: str, request_id: int, worker: Any) -> None:
        """Keep a strong Python reference until the queued completion/error slot runs."""
        self._active_workers.add(worker)
        self._worker_registry[(kind, request_id)] = worker

    def _release_worker(self, kind: str, request_id: int) -> None:
        worker = self._worker_registry.pop((kind, request_id), None)
        if worker is not None:
            self._active_workers.discard(worker)

    def _report_analysis_error(
        self,
        err_msg: str,
        context: str = "Ошибка анализа",
        already_logged: bool = False,
    ) -> None:
        if not already_logged:
            _log_error_to_file(err_msg)
        self.progress_bar.setVisible(False)
        lines = [ln.strip() for ln in err_msg.splitlines() if ln.strip()]
        summary = lines[-1] if lines else "неизвестная ошибка"
        self.status_bar.showMessage(f"{context}: {summary} (лог: topocardio_lab.log)")

    def _trigger_reanalysis(self) -> None:
        """Digitize the active ROI and proceed to embedding."""
        if self.current_image_array is None or not self.rois:
            return

        roi = self.rois[self.active_roi_index]
        pos = roi.pos()
        size = roi.size()

        h, w = self.current_image_array.shape
        x0 = max(0, int(pos[0]))
        y0 = max(0, int(pos[1]))
        x1 = min(w, int(pos[0] + size[0]))
        y1 = min(h, int(pos[1] + size[1]))

        if (x1 - x0) < 20 or (y1 - y0) < 10:
            return

        method = "viterbi" if self.combo_method.currentIndex() == 0 else "columnwise"
        thresh = float(self.spin_thresh.value())
        smooth = self.spin_smooth.value()
        if smooth % 2 == 0:
            smooth += 1

        self.status_bar.showMessage("Оцифровка участка...")
        self.progress_bar.setVisible(True)

        self._analysis_request_id += 1
        req_id = self._analysis_request_id

        worker = DigitizationWorker(
            image_or_path=self.current_image_array,
            y_start=y0,
            y_end=y1,
            x_start=x0,
            x_end=x1,
            method=method,
            brightness_threshold=thresh,
            smoothing_window=smooth,
            continuity_weight=0.01,
            remove_baseline=self.chk_baseline.isChecked(),
            calibration=self.calibration,
            request_id=req_id,
        )

        self._register_worker("digitize", req_id, worker)
        worker.signals.finished.connect(
            self._on_digitization_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.signals.error.connect(
            self._on_digitization_error, Qt.ConnectionType.QueuedConnection
        )
        self.thread_pool.start(worker)

    @Slot(int, object)
    def _on_digitization_finished(self, request_id: int, payload: Any) -> None:
        self._release_worker("digitize", request_id)
        if request_id != self._analysis_request_id:
            return
        try:
            self.progress_bar.setVisible(False)
            if isinstance(payload, dict):
                signal = payload["signal"]
                self.current_signal_mv = payload.get("signal_mv")
                self.current_fs = float(payload.get("fs", self.calibration.fs))
            else:
                signal = payload
                self.current_signal_mv = None
                self.current_fs = self.calibration.fs

            self.current_signal_is_mitbih = False
            self.current_raw_mitbih_mv = None
            self.current_signal = signal
            self._update_signal_plot(signal)
            if len(signal) < 20:
                self.status_bar.showMessage("Участок ROI слишком короткий для анализа TDA.")
                return
            self._trigger_reembedding(request_id=request_id)
        except Exception:
            self._report_analysis_error(traceback.format_exc(), "Ошибка отображения сигнала")

    @Slot(int, str)
    def _on_digitization_error(self, request_id: int, err_msg: str) -> None:
        self._release_worker("digitize", request_id)
        self._on_worker_error(request_id, err_msg)

    def _update_signal_plot(self, signal: np.ndarray, fs: Optional[float] = None) -> None:
        if fs is None:
            # Derive time in ms from calibration (vectorized)
            time_ms = np.arange(len(signal), dtype=np.float64) * self.calibration.px_to_ms(1.0)
            self.signal_curve.setData(time_ms, signal)
            self.signal_plot_widget.setLabel("bottom", "Время (мс)")
        else:
            time_s = np.arange(len(signal), dtype=np.float64) / fs
            self.signal_curve.setData(time_s, signal)
            self.signal_plot_widget.setLabel("bottom", "Время (с)")
        self._update_r_peaks_overlay()

    def _trigger_reembedding(self, request_id: Optional[int] = None) -> None:
        """Run Takens embedding and Ripser persistence on current signal."""
        if self.current_signal is None or len(self.current_signal) < 20:
            self.progress_bar.setVisible(False)
            return

        if request_id is None:
            self._analysis_request_id += 1
            req_id = self._analysis_request_id
        else:
            req_id = request_id

        tau = self.spin_tau.value()
        dim = self.spin_dim.value()

        self.status_bar.showMessage(f"Расчёт TDA: Takens (τ={tau}, d={dim}) + Ripser...")
        self.progress_bar.setVisible(True)

        worker = AnalysisWorker(
            signal=self.current_signal,
            delay=tau,
            dimension=dim,
            reference_dgms=self.reference_dgms,
            signal_mv=self.current_signal_mv,
            fs=self.current_fs,
            request_id=req_id,
        )
        self._register_worker("analyze", req_id, worker)
        worker.signals.finished.connect(
            self._on_analysis_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.signals.error.connect(
            self._on_analysis_error, Qt.ConnectionType.QueuedConnection
        )
        self.thread_pool.start(worker)

    @Slot(int, object)
    def _on_analysis_finished(self, request_id: int, result: dict) -> None:
        self._release_worker("analyze", request_id)
        if request_id != self._analysis_request_id:
            return
        try:
            self.progress_bar.setVisible(False)
            self.current_cloud = result["cloud"]
            self.current_dgms = result["dgms"]
            self.current_metrics = result["metrics"]
            self.current_hrv = result.get("hrv", {})

            # Update R-peaks overlay and HRV summary
            self._update_r_peaks_overlay()
            self._update_hrv_summary(self.current_hrv)

            # Update 3D Attractor
            self._update_3d_attractor(self.current_cloud)

            # Update Persistence Diagram
            self._update_persistence_diagram(self.current_dgms)

            # Update Live Metrics Table
            self._update_metrics_table(self.current_metrics)

            # Update Tab 2 parameter estimation curves
            self._update_parameter_curves(request_id=request_id)

            self.status_bar.showMessage("Анализ завершён успешно.")
        except Exception:
            self._report_analysis_error(traceback.format_exc(), "Ошибка обновления графиков")

    @Slot(int, str)
    def _on_analysis_error(self, request_id: int, err_msg: str) -> None:
        self._release_worker("analyze", request_id)
        self._on_worker_error(request_id, err_msg)

    @Slot(int, str)
    def _on_worker_error(self, request_id: int, err_msg: str) -> None:
        _log_error_to_file(err_msg)
        if request_id != self._analysis_request_id:
            return
        self._report_analysis_error(err_msg, "Ошибка вычислений", already_logged=True)

    # -------------------------------------------------------------------------
    # Visualization Updates
    # -------------------------------------------------------------------------

    def _update_r_peaks_overlay(self) -> None:
        """Show or hide detected R-peak markers on the digitized signal plot."""
        if (
            not hasattr(self, "chk_show_rpeaks")
            or not self.chk_show_rpeaks.isChecked()
            or self.current_signal is None
            or not self.current_hrv
        ):
            self.r_peaks_scatter.setData(x=[], y=[])
            return

        peaks = np.asarray(self.current_hrv.get("r_peaks", []), dtype=int)
        peaks = peaks[(peaks >= 0) & (peaks < len(self.current_signal))]
        if len(peaks) == 0:
            self.r_peaks_scatter.setData(x=[], y=[])
            return

        if self.current_signal_is_mitbih and self.current_fs > 0.0:
            x_coords = peaks.astype(np.float64) / self.current_fs
        else:
            x_coords = peaks.astype(np.float64) * self.calibration.px_to_ms(1.0)
        y_coords = self.current_signal[peaks]
        self.r_peaks_scatter.setData(x=x_coords, y=y_coords)

    def _update_hrv_summary(self, hrv: Dict[str, Any]) -> None:
        """Update compact clinical HRV summary below the signal plot."""
        if not hrv:
            self.lbl_hrv_summary.setText("R-пиков: — | ЧСС: — уд/мин | SDNN: — мс | RMSSD: — мс | Ампл. R: — мВ")
            return

        cnt = hrv.get("R_peaks_count", 0)
        hr = hrv.get("HR_mean", float("nan"))
        sdnn = hrv.get("SDNN", float("nan"))
        rmssd = hrv.get("RMSSD", float("nan"))
        r_amp = hrv.get("R_amp_mV", float("nan"))

        hr_txt = f"{hr:.1f}" if np.isfinite(hr) else "—"
        sdnn_txt = f"{sdnn:.1f}" if np.isfinite(sdnn) else "—"
        rmssd_txt = f"{rmssd:.1f}" if np.isfinite(rmssd) else "—"
        amp_txt = f"{r_amp:.2f}" if np.isfinite(r_amp) else "—"

        self.lbl_hrv_summary.setText(
            f"R-пиков: {cnt} | ЧСС: {hr_txt} уд/мин | SDNN: {sdnn_txt} мс | RMSSD: {rmssd_txt} мс | Ампл. R: {amp_txt} мВ"
        )

    def _on_overlay_ref_toggled(self, _checked: bool) -> None:
        if self.current_cloud is not None:
            self._update_3d_attractor(self.current_cloud)

    def _to_3d_points(self, cloud: np.ndarray, max_points: int = 700) -> np.ndarray:
        if cloud is None or cloud.ndim != 2 or len(cloud) == 0 or cloud.shape[1] < 2:
            return np.empty((0, 3), dtype=np.float32)
        n_pts = len(cloud)
        if n_pts > max_points:
            idx = np.linspace(0, n_pts - 1, max_points, dtype=int)
            cloud = cloud[idx]
            n_pts = max_points
        if cloud.shape[1] >= 3:
            pts = cloud[:, :3]
        else:
            pts = np.column_stack([cloud[:, 0], cloud[:, 1], np.zeros(n_pts)])
        return np.ascontiguousarray(pts, dtype=np.float32)

    def _update_3d_attractor(self, cloud: np.ndarray) -> None:
        overlay = (
            hasattr(self, "chk_overlay_ref")
            and self.chk_overlay_ref.isChecked()
            and self.reference_cloud is not None
            and len(self.reference_cloud) > 0
        )

        pts = self._to_3d_points(cloud, max_points=700)
        n_pts = len(pts)
        if n_pts == 0:
            return

        if not self.has_opengl:
            # 2D fallback updated via setData without clearing/recreating items
            if overlay:
                if self._gl_ref_dirty or not self._gl_ref_visible:
                    ref_pts = self._to_3d_points(self.reference_cloud, max_points=700)
                    self.gl_fallback_ref_curve.setData(ref_pts[:, 0], ref_pts[:, 1])
                    self.gl_fallback_ref_curve.setVisible(True)
                    self._gl_ref_visible = True
                    self._gl_ref_dirty = False
                self.gl_fallback_curve.setData(
                    pts[:, 0], pts[:, 1], pen=pg.mkPen("#ff4444", width=1.4)
                )
            else:
                if self._gl_ref_visible:
                    self.gl_fallback_ref_curve.setVisible(False)
                    self._gl_ref_visible = False
                self.gl_fallback_curve.setData(
                    pts[:, 0], pts[:, 1], pen=pg.mkPen("#3388ff", width=1)
                )
            return

        if overlay:
            if self._gl_ref_dirty or not self._gl_ref_visible:
                ref_pts = self._to_3d_points(self.reference_cloud, max_points=700)
                self.gl_ref_scatter.setData(
                    pos=ref_pts,
                    color=(0.45, 0.72, 0.92, 0.35),
                    size=3.5,
                    pxMode=True,
                )
                self.gl_ref_scatter.setVisible(True)
                self._gl_ref_visible = True
                self._gl_ref_dirty = False

            self.gl_scatter.setData(
                pos=pts,
                color=(1.0, 0.25, 0.25, 0.90),
                size=4.5,
                pxMode=True,
            )
        else:
            if self._gl_ref_visible:
                self.gl_ref_scatter.setVisible(False)
                self._gl_ref_visible = False
            # Time gradient colors: Blue -> Cyan -> Yellow -> Red
            t_norm = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
            colors = np.empty((n_pts, 4), dtype=np.float32)
            colors[:, 0] = t_norm
            colors[:, 1] = np.sin(np.float32(np.pi) * t_norm)
            colors[:, 2] = 1.0 - t_norm
            colors[:, 3] = 1.0
            self.gl_scatter.setData(pos=pts, color=colors, size=4.0, pxMode=True)

    def _rotate_3d_view(self) -> None:
        if self.has_opengl:
            self.current_azimuth = (self.current_azimuth + 1.0) % 360.0
            self.gl_view.setCameraPosition(azimuth=self.current_azimuth)

    def _toggle_rotation(self, checked: bool) -> None:
        if checked:
            self.rotation_timer.start(50)
        else:
            self.rotation_timer.stop()

    def _update_persistence_diagram(self, dgms: List[np.ndarray]) -> None:
        h0 = dgms[0]
        h1 = dgms[1]

        # Filter finite
        h0_fin = h0[np.isfinite(h0).all(axis=1)] if len(h0) > 0 else np.empty((0, 2))
        h1_fin = h1[np.isfinite(h1).all(axis=1)] if len(h1) > 0 else np.empty((0, 2))

        # Max range for diagonal
        max_val = 1.0
        if len(h0_fin) > 0:
            max_val = max(max_val, float(np.max(h0_fin)))
        if len(h1_fin) > 0:
            max_val = max(max_val, float(np.max(h1_fin)))

        self.dgm_diagonal.setData([0, max_val * 1.1], [0, max_val * 1.1])
        self.dgm_h0_scatter.setData(pos=h0_fin)
        self.dgm_h1_scatter.setData(pos=h1_fin)
        self.dgm_plot_widget.setXRange(0, max_val * 1.1)
        self.dgm_plot_widget.setYRange(0, max_val * 1.1)

    def _update_metrics_table(self, metrics: Dict[str, float]) -> None:
        keys = [
            "max_h1_persistence", "mean_h1_persistence", "significant_h1_count",
            "total_h1_persistence", "persistent_entropy_h0", "persistent_entropy_h1",
            "h1_l2_norm", "wasserstein_distance", "bottleneck_distance",
        ]
        for col, k in enumerate(keys):
            val = metrics.get(k, float("nan"))
            if not np.isfinite(val):
                txt = "—"
            elif k == "significant_h1_count":
                txt = str(int(round(val)))
            else:
                txt = f"{val:.4f}"
            item = QTableWidgetItem(txt)
            item.setTextAlignment(Qt.AlignCenter)
            self.table_metrics.setItem(0, col, item)

    def _on_baseline_toggled(self, _checked: bool) -> None:
        if self.current_signal_is_mitbih and getattr(self, "current_raw_mitbih_mv", None) is not None:
            raw_mv = self.current_raw_mitbih_mv
            sig_mv = (
                remove_baseline_wander(raw_mv, fs=self.current_fs, cutoff_hz=0.5)
                if self.chk_baseline.isChecked()
                else (raw_mv - np.median(raw_mv))
            )
            self.current_signal_mv = sig_mv
            self.current_signal = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
            self._update_signal_plot(self.current_signal, fs=self.current_fs)
            self._trigger_reembedding()
        elif self.current_image_array is not None and self.rois:
            self._trigger_reanalysis()

    def _on_calibration_changed(self) -> None:
        px_per_mm = self.spin_px_per_mm.value()
        speed = 25.0 if self.combo_speed.currentIndex() == 0 else 50.0
        gain_values = [5.0, 10.0, 20.0]
        gain = gain_values[self.combo_gain.currentIndex()] if hasattr(self, "combo_gain") else 10.0
        self.calibration = CalibrationParams(
            px_per_mm=px_per_mm,
            paper_speed_mm_per_s=speed,
            amplitude_mm_per_mv=gain,
        )
        if not self.current_signal_is_mitbih:
            self.current_fs = self.calibration.fs
            if self.current_image_array is not None and self.rois:
                self._trigger_reanalysis()
                return
            if self.current_signal is not None:
                self._update_signal_plot(self.current_signal)

    # -------------------------------------------------------------------------
    # Reference Standard (Norm) Handling
    # -------------------------------------------------------------------------

    def _on_set_reference(self) -> None:
        if self.current_dgms is None:
            QMessageBox.information(self, "Инфо", "Сначала дождитесь расчёта персистентности для текущего участка.")
            return

        self.reference_dgms = self.current_dgms
        self.reference_cloud = self.current_cloud.copy() if self.current_cloud is not None else None
        self._gl_ref_dirty = True
        src_name = os.path.basename(self.current_image_path or "Скан")
        self.reference_label = f"{src_name} (ROI #{self.active_roi_index + 1})"
        self.lbl_reference_status.setText(f"Эталон: {self.reference_label}")
        self.lbl_reference_status.setStyleSheet("color: #33cc33; font-weight: bold;")
        if hasattr(self, "chk_overlay_ref"):
            self.chk_overlay_ref.setEnabled(self.reference_cloud is not None)
            self.chk_overlay_ref.setToolTip(f"Наложить эталон: {self.reference_label}")
        self.status_bar.showMessage(f"Зафиксирован эталон: {self.reference_label}")

        # Re-run embedding to calculate distances against new reference
        self._trigger_reembedding()

    # -------------------------------------------------------------------------
    # Tab 2: Parameter Estimation & AAFT Test
    # -------------------------------------------------------------------------

    def _on_auto_tau_click(self) -> None:
        if self.current_signal is None:
            return
        ami_vals, optimal_tau = compute_ami(self.current_signal, max_lag=40)
        self.spin_tau.setValue(optimal_tau)
        self.status_bar.showMessage(f"Оптимальный τ по 1-му минимуму AMI: {optimal_tau}")

    def _update_parameter_curves(self, request_id: Optional[int] = None) -> None:
        if self.current_signal is None or len(self.current_signal) < 20:
            self.lbl_ami_opt.setText("Оптимальный τ (1-й локальный минимум): недостаточно данных")
            self.lbl_fnn_opt.setText("Оптимальная размерность вложения d: недостаточно данных")
            return

        req_id = self._analysis_request_id if request_id is None else request_id

        self.lbl_ami_opt.setText("Оптимальный τ (1-й локальный минимум AMI): расчёт...")
        self.lbl_fnn_opt.setText("Оптимальная размерность вложения d: расчёт...")

        worker = ParameterEstimationWorker(
            self.current_signal, max_lag=40, max_dim=6, request_id=req_id
        )
        self._register_worker("params", req_id, worker)
        worker.signals.finished.connect(
            self._on_param_estimation_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.signals.error.connect(
            self._on_param_estimation_error, Qt.ConnectionType.QueuedConnection
        )
        self.thread_pool.start(worker)

    @Slot(int, object)
    def _on_param_estimation_finished(self, request_id: int, res: dict) -> None:
        self._release_worker("params", request_id)
        if request_id != self._analysis_request_id:
            return
        try:
            # AMI
            ami_vals = res["ami_vals"]
            opt_tau = res["optimal_tau"]
            lags = np.arange(1, len(ami_vals) + 1)
            self.ami_curve.setData(lags, ami_vals)
            self.ami_marker.setValue(opt_tau)
            self.lbl_ami_opt.setText(f"Оптимальный τ (1-й локальный минимум AMI): {opt_tau}")

            # FNN
            fnn_vals = res["fnn_vals"] * 100.0  # in percent
            opt_d = res["optimal_d"]
            dims = np.arange(1, len(fnn_vals) + 1)
            self.fnn_curve.setData(dims, fnn_vals)
            self.lbl_fnn_opt.setText(f"Оптимальная размерность вложения d (FNN < 1%): {opt_d}")
        except Exception:
            _log_error_to_file(traceback.format_exc())

    @Slot(int, str)
    def _on_param_estimation_error(self, request_id: int, err_msg: str) -> None:
        self._release_worker("params", request_id)
        _log_error_to_file(err_msg)
        if request_id != self._analysis_request_id:
            return
        self.lbl_ami_opt.setText("Оптимальный τ (1-й локальный минимум AMI): ошибка расчёта")
        self.lbl_fnn_opt.setText("Оптимальная размерность вложения d: ошибка расчёта")

    def _on_run_surrogate_test(self) -> None:
        if self.current_signal is None:
            QMessageBox.information(self, "Инфо", "Сначала выделите сигнал на вкладке 1.")
            return

        n_surr = self.spin_surr_n.value()
        metric_name = self.combo_surr_metric.currentText()
        tau = self.spin_tau.value()
        dim = self.spin_dim.value()

        self.status_bar.showMessage(f"Генерация {n_surr} AAFT суррогатов и расчёт теста значимости...")
        self.btn_run_surr.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.lbl_surr_verdict.setText("Заключение: выполняется расчёт суррогатов...")

        self._surrogate_request_id += 1
        req_id = self._surrogate_request_id

        worker = SurrogateWorker(
            signal=self.current_signal,
            delay=tau,
            dimension=dim,
            n_surrogates=n_surr,
            metric_name=metric_name,
            request_id=req_id,
        )
        self._register_worker("surrogate", req_id, worker)
        worker.signals.finished.connect(
            self._on_surrogate_finished, Qt.ConnectionType.QueuedConnection
        )
        worker.signals.error.connect(
            self._on_surrogate_error, Qt.ConnectionType.QueuedConnection
        )
        self.thread_pool.start(worker)

    @Slot(int, object)
    def _on_surrogate_finished(self, request_id: int, res: dict) -> None:
        self._release_worker("surrogate", request_id)
        if request_id != self._surrogate_request_id:
            return
        self.btn_run_surr.setEnabled(True)
        self.progress_bar.setVisible(False)

        metric_name = self.combo_surr_metric.currentText()
        self.last_surrogate_result = res
        self.last_surrogate_meta = {
            "metric_name": metric_name,
            "n_surrogates": int(self.spin_surr_n.value()),
        }
        real_val = res["real_value"]
        surrs = np.array(res["surrogate_values"])
        z_score = res["z_score"]
        p_val = res["p_value"]

        # Histogram plot
        self.surr_plot.clear()
        self.surr_real_line.setValue(real_val)
        self.surr_plot.addItem(self.surr_real_line)

        y, x = np.histogram(surrs, bins=10)
        bargraph = pg.BarGraphItem(
            x0=x[:-1], x1=x[1:], height=y, brush=pg.mkBrush("#3388ff", alpha=180), pen=pg.mkPen("#ffffff", width=1)
        )
        self.surr_plot.addItem(bargraph)

        # Update text labels
        self.lbl_surr_real.setText(f"Реальный сигнал ({metric_name}): {real_val:.4f}")
        self.lbl_surr_mean.setText(f"Суррогаты (Mean ± Std): {surrs.mean():.4f} ± {surrs.std():.4f}")
        self.lbl_surr_z.setText(f"Z-оценка: {z_score:.2f}")
        self.lbl_surr_p.setText(f"p-value: {p_val:.4e}")

        if p_val < 0.05:
            self.lbl_surr_verdict.setText("Заключение: динамика нелинейна, доминирующий цикл статистически значим (p < 0.05)")
            self.lbl_surr_verdict.setStyleSheet("font-size: 13px; font-weight: 600; color: #4ade80;")
        else:
            self.lbl_surr_verdict.setText("Заключение: гипотеза линейного шума не отвергается (p >= 0.05)")
            self.lbl_surr_verdict.setStyleSheet("font-size: 13px; font-weight: 600; color: #fbbf24;")

        self.status_bar.showMessage("Тест суррогатных данных завершён.")

    @Slot(int, str)
    def _on_surrogate_error(self, request_id: int, err: str) -> None:
        self._release_worker("surrogate", request_id)
        _log_error_to_file(err)
        if request_id != self._surrogate_request_id:
            return
        self.btn_run_surr.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_surr_verdict.setText("Заключение: ошибка расчёта")
        self.status_bar.showMessage("Ошибка теста суррогатов (лог: topocardio_lab.log)")
        QMessageBox.critical(self, "Ошибка теста суррогатов", err)

    # -------------------------------------------------------------------------
    # Tab 3: Batch Experiment & Export
    # -------------------------------------------------------------------------

    def _build_batch_row(
        self,
        src: str,
        roi_name: str,
        method_label: str,
        tau: int,
        dim: int,
        metrics_dict: Dict[str, Any],
        hrv_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hrv = hrv_dict or {}
        return {
            "Источник": src,
            "Участок (ROI)": roi_name,
            "Метод": method_label,
            "τ": int(tau),
            "d": int(dim),
            "R-пиков": int(hrv.get("R_peaks_count", 0)),
            "ЧСС ср (уд/мин)": hrv.get("HR_mean", np.nan),
            "ЧСС мин (уд/мин)": hrv.get("HR_min", np.nan),
            "ЧСС макс (уд/мин)": hrv.get("HR_max", np.nan),
            "Mean RR (мс)": hrv.get("Mean_RR", np.nan),
            "SDNN (мс)": hrv.get("SDNN", np.nan),
            "RMSSD (мс)": hrv.get("RMSSD", np.nan),
            "pNN50 (%)": hrv.get("pNN50", np.nan),
            "CV_RR (%)": hrv.get("CV_RR", np.nan),
            "Ампл. R (мВ)": hrv.get("R_amp_mV", np.nan),
            "Max H1": metrics_dict.get("max_h1_persistence", np.nan),
            "Mean H1": metrics_dict.get("mean_h1_persistence", np.nan),
            "Значимых H1": int(round(metrics_dict["significant_h1_count"]))
            if np.isfinite(metrics_dict.get("significant_h1_count", np.nan))
            else np.nan,
            "Сумма H1": metrics_dict.get("total_h1_persistence", np.nan),
            "Энтропия H0": metrics_dict.get("persistent_entropy_h0", np.nan),
            "Энтропия H1": metrics_dict.get("persistent_entropy_h1", np.nan),
            "H1 L2-норма": metrics_dict.get("h1_l2_norm", np.nan),
            "Вассерштейн": metrics_dict.get("wasserstein_distance", np.nan),
            "Боттлнек": metrics_dict.get("bottleneck_distance", np.nan),
        }

    def _on_add_to_batch_table(self) -> None:
        if not self.current_metrics:
            QMessageBox.information(self, "Инфо", "Нет данных для добавления.")
            return

        src = os.path.basename(self.current_image_path or "Неизвестно")
        roi_name = f"ROI #{self.active_roi_index + 1}"
        method = "Витерби" if self.combo_method.currentIndex() == 0 else "Поколоночный"
        tau = self.spin_tau.value()
        dim = self.spin_dim.value()

        row_dict = self._build_batch_row(
            src=src,
            roi_name=roi_name,
            method_label=method,
            tau=tau,
            dim=dim,
            metrics_dict=self.current_metrics,
            hrv_dict=self.current_hrv,
        )

        self.batch_dataset_rows.append(row_dict)
        self._insert_row_into_batch_table(row_dict)
        self.status_bar.showMessage(f"Добавлено в таблицу: {src} {roi_name}")

    def _insert_row_into_batch_table(self, row_dict: Dict[str, Any]) -> None:
        row_idx = self.batch_table.rowCount()
        self.batch_table.insertRow(row_idx)

        for col_idx, key in enumerate(self.batch_headers):
            val = row_dict.get(key, "")
            if isinstance(val, (int, np.integer)):
                txt = str(int(val))
            elif isinstance(val, (float, np.floating)):
                if not np.isfinite(val):
                    txt = "—"
                elif key in ("ЧСС ср (уд/мин)", "ЧСС мин (уд/мин)", "ЧСС макс (уд/мин)", "Mean RR (мс)", "SDNN (мс)", "RMSSD (мс)", "pNN50 (%)", "CV_RR (%)"):
                    txt = f"{val:.2f}"
                else:
                    txt = f"{val:.4f}"
            else:
                txt = str(val)
            item = QTableWidgetItem(txt)
            item.setTextAlignment(Qt.AlignCenter)
            self.batch_table.setItem(row_idx, col_idx, item)

    def _on_clear_batch_table(self) -> None:
        self.batch_table.setRowCount(0)
        self.batch_dataset_rows.clear()
        self.status_bar.showMessage("Таблица пакетного эксперимента очищена.")

    def _on_batch_select_files_dialog(self) -> None:
        """Select multiple ECG image files or a folder for batch analysis."""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите сканы ЭКГ для пакетного анализа",
            "",
            "Изображения (*.png *.jpg *.jpeg *.bmp)"
        )
        if files:
            self.batch_selected_files = files
            count = len(files)
            self.btn_batch_run_files.setText(f"Пакетный расчёт выбранных файлов ({count})")
            self.btn_batch_run_files.setEnabled(True)
            self.status_bar.showMessage(f"Выбрано {count} файлов для пакетного анализа.")

    @Slot(dict)
    def _on_batch_row_ready(self, row: dict) -> None:
        self.batch_dataset_rows.append(row)
        self._insert_row_into_batch_table(row)

    @Slot()
    def _on_batch_files_finished(self) -> None:
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Пакетный расчёт файлов завершён.")

    @Slot()
    def _on_batch_rois_finished(self) -> None:
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Расчёт активных ROI завершён.")

    def _process_crop_for_batch(
        self,
        img: np.ndarray,
        src_name: str,
        roi_name: str,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        method: str,
        thresh: float,
        smooth: int,
        remove_bl: bool,
        cal: CalibrationParams,
        tau: int,
        dim: int,
        ref_dgm: Optional[List[np.ndarray]],
    ) -> Tuple[Dict[str, Any], List[np.ndarray]]:
        """Digitize, embed, compute TDA + HRV metrics for one ROI crop in batch mode."""
        if method == "viterbi":
            sig_z, sig_mv = extract_signal_viterbi(
                img, y_start=y0, y_end=y1, x_start=x0, x_end=x1,
                continuity_weight=0.01, brightness_threshold=thresh,
                smoothing_window=smooth, remove_baseline=remove_bl,
                calibration=cal, return_calibrated=True,
            )
        else:
            sig_z, sig_mv = extract_signal_columnwise(
                img, y_start=y0, y_end=y1, x_start=x0, x_end=x1,
                brightness_threshold=thresh, smoothing_window=smooth,
                remove_baseline=remove_bl, calibration=cal,
                return_calibrated=True,
            )

        cloud = takens_embedding(sig_z, delay=tau, dimension=dim)
        res = compute_persistence(cloud, maxdim=1)
        dgms = res["dgms"]
        eff_ref = dgms if ref_dgm is None else ref_dgm

        metrics_dict = {}
        for m_name in get_all_metrics():
            try:
                metrics_dict[m_name] = compute_metric(
                    m_name, dgms=dgms, reference_dgms=eff_ref, dim=1
                )
            except Exception:
                metrics_dict[m_name] = np.nan

        hrv_dict = compute_hrv_metrics(sig_z, fs=cal.fs, signal_mv=sig_mv)
        row = self._build_batch_row(
            src=src_name,
            roi_name=roi_name,
            method_label="Витерби" if method == "viterbi" else "Поколоночный",
            tau=tau,
            dim=dim,
            metrics_dict=metrics_dict,
            hrv_dict=hrv_dict,
        )
        return row, eff_ref

    def _on_batch_run_files(self) -> None:
        """Run batch processing across all user-selected image files."""
        if not self.batch_selected_files:
            return

        files = list(self.batch_selected_files)
        self.status_bar.showMessage(f"Пакетный расчёт {len(files)} файлов...")
        self.progress_bar.setVisible(True)

        tau = self.spin_tau.value()
        dim = self.spin_dim.value()
        method = "viterbi" if self.combo_method.currentIndex() == 0 else "columnwise"
        thresh = float(self.spin_thresh.value())
        smooth = int(self.spin_smooth.value())
        if smooth % 2 == 0:
            smooth += 1
        remove_bl = self.chk_baseline.isChecked()
        cal = CalibrationParams(
            px_per_mm=self.calibration.px_per_mm,
            paper_speed_mm_per_s=self.calibration.paper_speed_mm_per_s,
            amplitude_mm_per_mv=self.calibration.amplitude_mm_per_mv,
        )
        ref_dgm_initial = self.reference_dgms
        process_fn = self._process_crop_for_batch

        class BatchFilesThread(QThread):
            progress = Signal(dict)
            done = Signal()

            def run(self):
                ref_dgm = ref_dgm_initial
                for filepath in files:
                    try:
                        img = load_ecg_image(filepath)
                        h, w = img.shape
                        row, ref_dgm = process_fn(
                            img=img,
                            src_name=os.path.basename(filepath),
                            roi_name="Центральная полоса",
                            x0=int(w * 0.05), y0=int(h * 0.20),
                            x1=int(w * 0.95), y1=int(h * 0.50),
                            method=method, thresh=thresh, smooth=smooth,
                            remove_bl=remove_bl, cal=cal, tau=tau, dim=dim,
                            ref_dgm=ref_dgm,
                        )
                        self.progress.emit(row)
                    except Exception as e:
                        print(f"Error processing {filepath}: {e}", file=sys.stderr)
                self.done.emit()

        self._batch_thread = BatchFilesThread(self)
        self._batch_thread.progress.connect(self._on_batch_row_ready)
        self._batch_thread.done.connect(self._on_batch_files_finished)
        self._batch_thread.start()

    def _on_batch_calc_current_rois(self) -> None:
        """Calculate TDA and HRV metrics for all active ROIs on current scan."""
        if self.current_image_array is None or not self.rois:
            QMessageBox.information(
                self,
                "Расчёт активных ROI",
                "На вкладке '1. Интерактивный анализ' нет загруженного скана или активных рамок (ROI).\n"
                "Добавьте хотя бы одну рамку на скан."
            )
            return

        self.status_bar.showMessage(f"Расчёт {len(self.rois)} активных ROI...")
        self.progress_bar.setVisible(True)

        tau = self.spin_tau.value()
        dim = self.spin_dim.value()
        method = "viterbi" if self.combo_method.currentIndex() == 0 else "columnwise"
        thresh = float(self.spin_thresh.value())
        smooth = int(self.spin_smooth.value())
        if smooth % 2 == 0:
            smooth += 1
        remove_bl = self.chk_baseline.isChecked()
        cal = CalibrationParams(
            px_per_mm=self.calibration.px_per_mm,
            paper_speed_mm_per_s=self.calibration.paper_speed_mm_per_s,
            amplitude_mm_per_mv=self.calibration.amplitude_mm_per_mv,
        )
        ref_dgm_initial = self.reference_dgms
        process_fn = self._process_crop_for_batch

        img = self.current_image_array
        h, w = img.shape
        source_name = os.path.basename(self.current_image_path) if self.current_image_path else "Текущий скан"

        roi_data_list = []
        for idx, r in enumerate(self.rois):
            pos = r.pos()
            sz = r.size()
            x0 = max(0, int(pos[0]))
            y0 = max(0, int(pos[1]))
            x1 = min(w, int(pos[0] + sz[0]))
            y1 = min(h, int(pos[1] + sz[1]))
            roi_data_list.append((idx + 1, x0, y0, x1, y1))

        class BatchROIsThread(QThread):
            progress = Signal(dict)
            done = Signal()

            def run(self):
                ref_dgm = ref_dgm_initial
                for num, x0, y0, x1, y1 in roi_data_list:
                    try:
                        row, ref_dgm = process_fn(
                            img=img,
                            src_name=source_name,
                            roi_name=f"ROI #{num} ({x0}:{x1}, {y0}:{y1})",
                            x0=x0, y0=y0, x1=x1, y1=y1,
                            method=method, thresh=thresh, smooth=smooth,
                            remove_bl=remove_bl, cal=cal, tau=tau, dim=dim,
                            ref_dgm=ref_dgm,
                        )
                        self.progress.emit(row)
                    except Exception as e:
                        print(f"Error processing ROI #{num}: {e}", file=sys.stderr)
                self.done.emit()

        self._batch_thread = BatchROIsThread(self)
        self._batch_thread.progress.connect(self._on_batch_row_ready)
        self._batch_thread.done.connect(self._on_batch_rois_finished)
        self._batch_thread.start()

    def _collect_experiment_passport(self) -> Dict[str, Any]:
        """Collect current experiment parameters and AAFT summary for Excel passport sheet."""
        surr_res = self.last_surrogate_result
        surr_meta = self.last_surrogate_meta
        return {
            "tau": int(self.spin_tau.value()),
            "dimension": int(self.spin_dim.value()),
            "px_per_mm": float(self.calibration.px_per_mm),
            "paper_speed_mm_per_s": float(self.calibration.paper_speed_mm_per_s),
            "amplitude_mm_per_mv": float(self.calibration.amplitude_mm_per_mv),
            "method": "Витерби (DP)" if self.combo_method.currentIndex() == 0 else "Поколоночный",
            "remove_baseline": "Включено (0.5 Гц)" if self.chk_baseline.isChecked() else "Отключено",
            "brightness_threshold": float(self.spin_thresh.value()),
            "smoothing_window": int(self.spin_smooth.value()),
            "reference_label": self.reference_label,
            "aaft_executed": surr_res is not None,
            "aaft_metric": surr_meta.get("metric_name", "—"),
            "aaft_n_surrogates": surr_meta.get("n_surrogates", "—"),
            "aaft_z_score": surr_res.get("z_score") if surr_res else None,
            "aaft_p_value": surr_res.get("p_value") if surr_res else None,
        }

    def _on_export_csv(self) -> None:
        if not self.batch_dataset_rows:
            QMessageBox.information(self, "Инфо", "Таблица пуста. Нечего экспортировать.")
            return

        filepath, _ = QFileDialog.getSaveFileName(self, "Сохранить CSV", "tda_ecg_metrics.csv", "CSV (*.csv)")
        if filepath:
            try:
                export_table_csv(self.batch_dataset_rows, filepath)
                QMessageBox.information(self, "Успех", f"Таблица успешно сохранена в:\n{filepath}")
            except Exception as exc:
                QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _on_export_xlsx(self) -> None:
        if not self.batch_dataset_rows:
            QMessageBox.information(self, "Инфо", "Таблица пуста. Нечего экспортировать.")
            return

        filepath, _ = QFileDialog.getSaveFileName(self, "Сохранить Excel", "tda_ecg_metrics.xlsx", "Excel (*.xlsx)")
        if filepath:
            try:
                passport = self._collect_experiment_passport()
                export_table_xlsx(self.batch_dataset_rows, filepath, experiment_passport=passport)
                QMessageBox.information(self, "Успех", f"Таблица успешно сохранена в:\n{filepath}")
            except Exception as exc:
                QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _on_export_figures(self) -> None:
        """Export publication-ready figures (PNG 300 DPI + SVG)."""
        if self.current_signal is None or self.current_cloud is None or self.current_dgms is None:
            QMessageBox.information(self, "Инфо", "Нет рассчитанных данных для экспорта фигур.")
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Сохранить фигуру для курсовой (без расширения)", "ecg_tda_figure", "Все файлы (*)"
        )
        if filepath:
            # strip .png or .svg if user typed it
            base_path = os.path.splitext(filepath)[0]
            try:
                tau = self.spin_tau.value()
                dim = self.spin_dim.value()
                paths = export_figure_publication(
                    signal=self.current_signal,
                    point_cloud=self.current_cloud,
                    dgms=self.current_dgms,
                    metrics=self.current_metrics,
                    filepath_base=base_path,
                    title="Топологический анализ ЭКГ (TopoCardio Lab)",
                    delay=tau,
                    dimension=dim,
                    dpi=300,
                    hrv_metrics=self.current_hrv,
                    reference_cloud=self.reference_cloud,
                    overlay_reference=self.chk_overlay_ref.isChecked(),
                    fs=self.current_fs,
                )
                QMessageBox.information(
                    self, "Фигуры экспортированы",
                    f"Успешно сохранены публикации-готовые фигуры:\n• Растровый: {paths['png']} (300 DPI)\n• Векторный: {paths['svg']}"
                )
            except Exception as exc:
                QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def closeEvent(self, event) -> None:
        """Ensure all background workers are stopped on close."""
        self._roi_debounce_timer.stop()
        self.rotation_timer.stop()
        if self._batch_thread is not None and self._batch_thread.isRunning():
            self._batch_thread.wait(1000)
        self.thread_pool.waitForDone(2000)
        self._worker_registry.clear()
        self._active_workers.clear()
        super().closeEvent(event)
