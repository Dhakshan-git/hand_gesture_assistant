# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for packaging AETHER as a standalone Windows app."""

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = [
    ("config", "config"),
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

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "IPython", "jupyter"],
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
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="AETHER",
)
