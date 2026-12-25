"""
TopoCardio Lab — Топологический анализ данных (TDA) ЭКГ.
Главная точка входа приложения.
"""

from __future__ import annotations

import os
import sys

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow, load_app_icon


def main() -> None:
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


if __name__ == "__main__":
    main()
