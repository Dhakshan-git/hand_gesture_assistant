# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for packaging AETHER as a lean standalone Windows app."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

# Bundle only factory configs (never bake a developer's active_profile.json / user_profiles/).
datas = [
    ("config/default.json", "config"),
    ("config/camera_profiles.json", "config"),
    ("config/gesture_profiles.json", "config"),
    ("assets", "assets"),
    ("models/hand_landmarker.task", "models"),
]
datas += collect_data_files("mediapipe")
binaries = collect_dynamic_libs("mediapipe")

hiddenimports = [
    "mediapipe",
    "mediapipe.tasks",
    "mediapipe.tasks.python",
    "mediapipe.tasks.python.vision",
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
]

# Keep matplotlib (imported by mediapipe.tasks.python.vision.drawing_utils at module load).
# Exclude unused dev/scientific/Qt modules to minimize installer size and cold start.
excludes = [
    "tkinter",
    "IPython",
    "jupyter",
    "scipy",
    "sounddevice",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtNetwork",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtXml",
    "PySide6.QtDBus",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPrintSupport",
    "PySide6.QtConcurrent",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtUiTools",
    "PySide6.QtStateMachine",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
]

version_file = "installer/version_info.txt" if Path("installer/version_info.txt").exists() else None

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AETHER",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon="assets/icons/aether.ico",
    version=version_file,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="AETHER",
)
