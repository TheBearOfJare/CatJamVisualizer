# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building CatJamVisualizer.exe (Windows system-tray app)."""

from PyInstaller.utils.hooks import collect_all

datas = [
    ("catjam_visualizer/assets", "catjam_visualizer/assets"),
]
binaries = []
hiddenimports = [
    "pyaudiowpatch",
    "imageio_ffmpeg",
]

for pkg in ("imageio_ffmpeg",):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    ["catjam_visualizer/__main__.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CatJamVisualizer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon="catjam_visualizer/assets/catjam_icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="CatJamVisualizer",
)
