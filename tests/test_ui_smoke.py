"""
Smoke test for TopoCardio Lab UI and export functions.
Runs headless off-screen test verifying that all tabs and export routines execute without errors.
"""

import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import numpy as np
import pytest

from PySide6.QtCore import Qt, QTimer, qInstallMessageHandler
from PySide6.QtWidgets import QApplication

from core.datasets import resource_path
from ui.main_window import MainWindow, load_app_icon
from ui.export_utils import export_figure_publication, export_table_csv, export_table_xlsx


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        app = QApplication(sys.argv)
    return app


def test_main_window_init(qapp):
    """Test window creation, tabs existence, new medical/TDA controls, and initial state."""
    window = MainWindow()
    assert window.tabs.count() == 3
    assert window.tabs.tabText(0).startswith("1.")
    assert window.tabs.tabText(1).startswith("2.")
    assert window.tabs.tabText(2).startswith("3.")
    assert hasattr(window, "chk_baseline")
    assert hasattr(window, "combo_gain")
    assert hasattr(window, "chk_show_rpeaks")
    assert hasattr(window, "chk_overlay_ref")
    assert hasattr(window, "lbl_hrv_summary")
    assert window.table_metrics.columnCount() == 9
    assert window.batch_table.columnCount() == 24

    # Process initial sample loading
    window._load_initial_sample()
    qapp.processEvents()
    assert window.current_image_array is not None
    assert window.current_image_path is not None
    window.thread_pool.waitForDone(3000)
    window.close()


def test_export_utilities(tmp_path):
    """Test 2x3 figure export (PNG 300 DPI + SVG) and table export (CSV + two-sheet XLSX)."""
    import openpyxl

    # Sample data
    t = np.linspace(0, 4 * np.pi, 200)
    sig = np.sin(t)
    cloud = np.column_stack([sig[:-2], sig[1:-1], sig[2:]])
    ref_cloud = cloud * 0.9
    dgms = [np.array([[0.0, 1.0], [0.0, 0.5]]), np.array([[0.2, 0.8]])]
    metrics = {
        "max_h1_persistence": 0.6,
        "mean_h1_persistence": 0.6,
        "significant_h1_count": 1.0,
        "total_h1_persistence": 0.6,
        "persistent_entropy_h0": 0.693,
        "persistent_entropy_h1": 0.0,
        "h1_l2_norm": 0.6,
        "wasserstein_distance": 0.05,
        "bottleneck_distance": 0.05,
    }
    hrv_metrics = {
        "r_peaks": np.array([25, 75, 125, 175]),
        "R_peaks_count": 4,
        "HR_mean": 75.0,
        "HR_min": 74.0,
        "HR_max": 76.0,
        "Mean_RR": 800.0,
        "SDNN": 10.5,
        "RMSSD": 12.3,
        "pNN50": 0.0,
        "CV_RR": 1.31,
        "R_amp_mV": 1.02,
    }

    # 1. Figure export (with R-peaks and reference overlay)
    base_fig = str(tmp_path / "test_report_fig")
    res_fig = export_figure_publication(
        sig,
        cloud,
        dgms,
        metrics,
        base_fig,
        dpi=300,
        hrv_metrics=hrv_metrics,
        reference_cloud=ref_cloud,
        overlay_reference=True,
        fs=250.0,
    )
    assert os.path.isfile(res_fig["png"])
    assert os.path.isfile(res_fig["svg"])
    assert os.path.getsize(res_fig["png"]) > 10000
    assert os.path.getsize(res_fig["svg"]) > 1000

    # 2. Table export
    data_rows = [
        {
            "Источник": "synthetic:normal",
            "Участок (ROI)": "Норма",
            "Метод": "Витерби",
            "τ": 6,
            "d": 3,
            "R-пиков": 6,
            "ЧСС ср (уд/мин)": 75.0,
            "ЧСС мин (уд/мин)": 73.5,
            "ЧСС макс (уд/мин)": 76.5,
            "Mean RR (мс)": 800.0,
            "SDNN (мс)": 12.4,
            "RMSSD (мс)": 14.1,
            "pNN50 (%)": 0.0,
            "CV_RR (%)": 1.55,
            "Ампл. R (мВ)": 1.05,
            "Max H1": 0.8543,
            "Mean H1": 0.1234,
            "Значимых H1": 2,
            "Сумма H1": 1.45,
            "Энтропия H0": 5.4321,
            "Энтропия H1": 3.1415,
            "H1 L2-норма": 1.2345,
            "Вассерштейн": 0.0,
            "Боттлнек": 0.0,
        }
    ]

    csv_path = str(tmp_path / "test_table.csv")
    export_table_csv(data_rows, csv_path)
    assert os.path.isfile(csv_path)
    assert os.path.getsize(csv_path) > 50

    passport = {
        "tau": 6,
        "dimension": 3,
        "px_per_mm": 10.0,
        "paper_speed_mm_per_s": 25.0,
        "amplitude_mm_per_mv": 10.0,
        "method": "Витерби (DP)",
        "remove_baseline": "Включено (0.5 Гц)",
        "brightness_threshold": 50.0,
        "smoothing_window": 11,
        "reference_label": "Норма (ROI #1)",
        "aaft_executed": True,
        "aaft_metric": "max_h1_persistence",
        "aaft_n_surrogates": 20,
        "aaft_z_score": 4.25,
        "aaft_p_value": 2.1e-5,
    }
    xlsx_path = str(tmp_path / "test_table.xlsx")
    export_table_xlsx(data_rows, xlsx_path, experiment_passport=passport)
    assert os.path.isfile(xlsx_path)
    assert os.path.getsize(xlsx_path) > 1000

    wb = openpyxl.load_workbook(xlsx_path)
    assert wb.sheetnames == ["Результаты", "Паспорт эксперимента"]
    ws_res = wb["Результаты"]
    assert isinstance(ws_res.cell(row=2, column=7).value, (int, float))
    assert np.isclose(ws_res.cell(row=2, column=7).value, 75.0)
    assert ws_res.cell(row=2, column=6).value == 6
    ws_pass = wb["Паспорт эксперимента"]
    pass_text = "\n".join(str(r[0]) + ":" + str(r[1]) for r in ws_pass.iter_rows(values_only=True))
    assert "max_h1_persistence" in pass_text
    assert "Норма (ROI #1)" in pass_text


def test_batch_table_operations(qapp):
    """Test batch table insertion and clearing."""
    window = MainWindow()
    row = window._build_batch_row(
        src="test_ecg.png",
        roi_name="ROI #1",
        method_label="Витерби",
        tau=6,
        dim=3,
        metrics_dict={
            "max_h1_persistence": 0.5,
            "mean_h1_persistence": 0.2,
            "significant_h1_count": 2.0,
            "total_h1_persistence": 0.7,
            "persistent_entropy_h0": 1.0,
            "persistent_entropy_h1": 0.5,
            "h1_l2_norm": 0.3,
            "wasserstein_distance": 0.0,
            "bottleneck_distance": 0.0,
        },
        hrv_dict={
            "R_peaks_count": 5,
            "HR_mean": 75.0,
            "HR_min": 72.0,
            "HR_max": 78.0,
            "Mean_RR": 800.0,
            "SDNN": 12.0,
            "RMSSD": 14.0,
            "pNN50": 0.0,
            "CV_RR": 1.5,
            "R_amp_mV": 1.0,
        },
    )
    window.batch_dataset_rows.append(row)
    window._insert_row_into_batch_table(row)
    assert window.batch_table.rowCount() == 1
    assert window.batch_table.item(0, 0).text() == "test_ecg.png"

    window._on_clear_batch_table()
    assert window.batch_table.rowCount() == 0
    assert len(window.batch_dataset_rows) == 0
    window.close()


def test_console_free_launcher_import():
    """Verify TopoCardioLab.pyw imports cleanly and configures project root without launching GUI."""
    launcher_path = resource_path("TopoCardioLab.pyw")
    assert os.path.isfile(launcher_path)

    loader = importlib.machinery.SourceFileLoader("topocardio_pyw_launcher", launcher_path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)

    assert os.path.isdir(mod.BASE_DIR)
    assert callable(mod.ensure_project_environment)
    assert callable(mod.launch)

    old_cwd = os.getcwd()
    try:
        resolved = mod.ensure_project_environment()
        assert resolved == mod.BASE_DIR
        assert mod.BASE_DIR in sys.path
    finally:
        os.chdir(old_cwd)


def test_app_icon_no_svg_buffer_warning(qapp):
    """Verify raster icons exist and loading app icon / MainWindow emits no qt.svg.draw warning."""
    assert os.path.isfile(resource_path("assets/icon.ico"))
    assert os.path.isfile(resource_path("assets/icon.png"))

    captured_warnings = []
    prev_handler = None

    def _msg_handler(_mode, _context, message):
        captured_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    try:
        icon = load_app_icon()
        window = MainWindow()
        window.close()
    finally:
        qInstallMessageHandler(prev_handler)

    assert icon is not None and not icon.isNull()
    svg_warnings = [m for m in captured_warnings if "qt.svg.draw" in m]
    assert not svg_warnings, f"Unexpected qt.svg.draw warnings: {svg_warnings}"


def _drain_qt_workers(window: MainWindow, qapp: QApplication, max_rounds: int = 10) -> None:
    """Pump Qt event loop until queued background worker chain finishes."""
    for _ in range(max_rounds):
        qapp.processEvents()
        window.thread_pool.waitForDone(10000)
        qapp.processEvents()
        if not window._active_workers:
            break


def _assert_right_panel_populated(window: MainWindow) -> None:
    msg = window.status_bar.currentMessage()
    assert msg == "Анализ завершён успешно.", f"Unexpected status bar message: {msg!r}"

    assert window.current_signal is not None and len(window.current_signal) > 50
    sx, sy = window.signal_curve.getData()
    assert sx is not None and sy is not None and len(sx) == len(window.current_signal)
    assert np.isfinite(sy).all()

    assert window.current_hrv.get("R_peaks_count", 0) >= 3
    assert np.isfinite(window.current_hrv.get("HR_mean", float("nan")))
    hrv_text = window.lbl_hrv_summary.text()
    assert "R-пиков: —" not in hrv_text
    assert "ЧСС: —" not in hrv_text

    assert window.current_dgms is not None
    assert len(window.dgm_h0_scatter.data) > 0
    assert len(window.dgm_h1_scatter.data) > 0

    for col in range(7):
        item = window.table_metrics.item(0, col)
        assert item is not None, f"Missing metrics table item at col {col}"
        txt = item.text()
        assert txt != "—", f"Unexpected dash placeholder at col {col}"
        assert np.isfinite(float(txt))

    assert window.current_cloud is not None and len(window.current_cloud) > 0
    if window.has_opengl:
        assert window.gl_scatter.pos is not None
        assert 0 < len(window.gl_scatter.pos) <= 700
    else:
        fx, _ = window.gl_fallback_curve.getData()
        assert fx is not None and len(fx) > 0

    assert len(window._active_workers) == 0


def test_right_panel_end_to_end_pipeline(qapp):
    """End-to-end test: demo preset and ROIs (crop_h < 320 and crop_h > 320) populate the right panel."""
    from core.datasets import get_demo_presets
    from core.digitizer import generate_synthetic_ecg

    window = MainWindow()
    try:
        # Case 1: Built-in demo preset (normal sinus)
        demos = get_demo_presets()
        assert demos
        window._load_ecg_by_config(demos[0])
        _drain_qt_workers(window, qapp)
        _assert_right_panel_populated(window)

        # Case 2: Synthetic scan with crop_h < 320 (exact full-search Viterbi path)
        img_rgb, _, _ = generate_synthetic_ecg(
            ecg_type="normal_sinus", duration_s=4.8, fs=250, noise_level=0.01, add_grid=True
        )
        gray = np.mean(img_rgb, axis=2).astype(np.uint8)
        assert gray.shape == (400, 1200)
        window.current_image_path = "synth_e2e.png"
        window.current_image_array = gray
        window.image_item.setImage(gray)
        window._clear_rois()
        window._create_roi(pos=(50, 100), size=(1000, 200), name="Small ROI")
        _drain_qt_workers(window, qapp)
        _assert_right_panel_populated(window)

        # Case 3: Synthetic scan with crop_h > 320 (vectorized banded Viterbi path)
        window._clear_rois()
        window._create_roi(pos=(50, 10), size=(1000, 380), name="Tall ROI")
        _drain_qt_workers(window, qapp)
        _assert_right_panel_populated(window)
    finally:
        window.close()
