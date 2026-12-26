"""
TopoCardio Lab — Топологический анализ данных (TDA) ЭКГ.
Главная точка входа приложения.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import tempfile
import traceback
from datetime import datetime

# Ensure project root is in sys.path during development (not frozen bundles)
if not getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow, load_app_icon


def _ensure_stdio() -> None:
    """Redirect None stdout/stderr to os.devnull in windowed (--noconsole) builds."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _log_startup_error(err_msg: str) -> None:
    """Append top-level startup exceptions to temp log for windowed builds."""
    try:
        log_path = os.path.join(tempfile.gettempdir(), "topocardio_lab.log")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{ts}] STARTUP ERROR\n{err_msg}\n")
    except OSError:
        pass


def main() -> None:
    _ensure_stdio()
    try:
        # Set Windows AppUserModelID so the taskbar uses the custom icon (Windows only)
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                    "topocardio.lab.tda.1.0"
                )
            except Exception:
                pass

        # High DPI scaling
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        app = QApplication(sys.argv)
        app.setApplicationName("TopoCardio Lab")
        app.setOrganizationName("Scientific TDA Lab")

        # Set application icon from pre-rendered raster assets (avoids qt.svg.draw warning)
        app_icon = load_app_icon()
        if app_icon is not None and not app_icon.isNull():
            app.setWindowIcon(app_icon)

        # Set default clean typography (Segoe UI / Inter / IBM Plex Sans)
        app_font = QFont("Segoe UI", 10)
        app_font.setStyleHint(QFont.SansSerif)
        app.setFont(app_font)

        window = MainWindow()
        if app_icon is not None and not app_icon.isNull():
            window.setWindowIcon(app_icon)
        window.show()

        sys.exit(app.exec())
    except SystemExit:
        raise
    except Exception:
        _log_startup_error(traceback.format_exc())
        raise


if __name__ == "__main__":
    if sys.platform == "win32":
        multiprocessing.freeze_support()
    main()
