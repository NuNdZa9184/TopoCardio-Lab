"""
TopoCardio Lab — Точка входа для запуска без консольного окна на Windows (pythonw).
Двойной клик по файлу запускает GUI из любой рабочей директории.
"""

from __future__ import annotations

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_project_environment() -> str:
    """Configure sys.path, working directory, and null stdio for pythonw."""
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    if os.path.isdir(BASE_DIR):
        os.chdir(BASE_DIR)

    # Under pythonw.exe on Windows, stdout/stderr are None and writes can raise errors
    if sys.platform == "win32":
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")

    return BASE_DIR


def launch() -> None:
    """Initialize environment and start the TopoCardio Lab application."""
    ensure_project_environment()
    from main import main

    main()


if __name__ == "__main__":
    launch()
