# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6+ build specification for TopoCardio Lab (Windows --onedir --windowed)."""

import os
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

PROJECT_ROOT = os.path.abspath(SPECPATH)

# ---------------------------------------------------------------------------
# Read-only bundled resources (strictly NO private ЭКГ* scans)
# ---------------------------------------------------------------------------
datas = []
for rel_path, dest_dir in [
    ("assets/icon.ico", "assets"),
    ("assets/icon.png", "assets"),
    ("assets/icon.svg", "assets"),
    ("TopoCardio_Lab_icon.svg", "."),
]:
    full_path = os.path.join(PROJECT_ROOT, rel_path)
    if os.path.isfile(full_path):
        datas.append((full_path, dest_dir))

# Include only safe demo images from samples/ if present (exclude ЭКГ*)
samples_dir = os.path.join(PROJECT_ROOT, "samples")
if os.path.isdir(samples_dir):
    for fname in os.listdir(samples_dir):
        if fname.startswith("ЭКГ"):
            continue
        fpath = os.path.join(samples_dir, fname)
        if os.path.isfile(fpath):
            datas.append((fpath, "samples"))

datas += collect_data_files("wfdb")

# ---------------------------------------------------------------------------
# Native extension binaries
# ---------------------------------------------------------------------------
binaries = []
binaries += collect_dynamic_libs("ripser")

# ---------------------------------------------------------------------------
# Hidden imports for scientific & GUI stack
# ---------------------------------------------------------------------------
hiddenimports = [
    "pyRipser",
    "ripser",
    "persim",
    "scipy",
    "scipy.signal",
    "scipy.ndimage",
    "scipy.interpolate",
    "scipy.spatial",
    "scipy.stats",
    "scipy.special._cdflib",
    "scipy.linalg.cython_blas",
    "scipy.linalg.cython_lapack",
    "numpy",
    "wfdb",
    "openpyxl",
    "openpyxl.styles",
    "PIL.Image",
    "PIL.PngImagePlugin",
    "PIL.JpegImagePlugin",
    "PIL.BmpImagePlugin",
    "PIL.IcoImagePlugin",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_svg",
    "pyqtgraph",
    "pyqtgraph.opengl",
    "OpenGL",
    "OpenGL.platform.win32",
    "OpenGL.GL.shaders",
    "PySide6.QtSvg",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "sklearn.metrics.pairwise",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
]

for pkg in (
    "ripser",
    "persim",
    "wfdb",
    "pyqtgraph.opengl",
    "OpenGL.platform",
    "OpenGL.arrays",
):
    hiddenimports += collect_submodules(pkg)

try:
    hiddenimports += collect_submodules("OpenGL_accelerate")
except Exception:
    pass

# Deduplicate while preserving order
hiddenimports = list(dict.fromkeys(hiddenimports))

excludes = [
    "pytest",
    "_pytest",
    "pluggy",
    "tkinter",
    "_tkinter",
    "matplotlib.tests",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "IPython",
    "jupyter",
    "notebook",
]

block_cipher = None

a = Analysis(
    [os.path.join(PROJECT_ROOT, "main.py")],
    pathex=[PROJECT_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TopoCardioLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(PROJECT_ROOT, "assets", "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="TopoCardioLab",
)
