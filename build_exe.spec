# -*- mode: python ; coding: utf-8 -*-
import glob
import os
import sys
from PyInstaller.utils.hooks import collect_all

conda_bin = os.path.join(sys.prefix, "Library", "bin")
extra_binaries = []
if os.path.isdir(conda_bin):
    os.environ["PATH"] = conda_bin + os.pathsep + os.environ.get("PATH", "")
    for pat in ("ffi*.dll", "libbz2.dll", "liblzma.dll", "libexpat.dll", "libcrypto*.dll", "libssl*.dll"):
        for dll in glob.glob(os.path.join(conda_bin, pat)):
            extra_binaries.append((dll, "."))

mp_datas, mp_binaries, mp_hiddenimports = collect_all("mediapipe")

a = Analysis(
    ["main.py"],
    pathex=["src"],
    binaries=mp_binaries + extra_binaries,
    datas=[
        ("models/hand_landmarker.task", "models"),
        ("assets", "assets"),
        *mp_datas,
    ],
    hiddenimports=mp_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CV_Playground",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="CV_Playground",
)
