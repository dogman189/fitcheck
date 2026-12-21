# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files

# mediapipe 1.5 loads its native lib via importlib.resources
# (mediapipe/tasks/c/libmediapipe.dylib) — invisible to static analysis,
# so it must be collected as data or the pose path silently degrades.
a = Analysis(
    ['backend_entry.py'],
    pathex=['..'],
    binaries=[],
    datas=collect_data_files('mediapipe'),
    hiddenimports=[
        # Backend modules uvicorn imports by name at runtime
        # (uvicorn.run("backend.main:app") resolves via importlib).
        'backend.main',
        'backend.wardrobe',
        'backend.images',
        'backend.suggestions',
        # fitcheck_ml modules the rating/capture paths import.
        'fitcheck_ml.bands',
        'fitcheck_ml.cohesion',
        'fitcheck_ml.features',
        'fitcheck_ml.pose',
        'fitcheck_ml.rating',
        'fitcheck_ml.garment',
        'fitcheck_ml.combine',
        'fitcheck_ml.mask',
        # uvicorn resolves the app through these at runtime.
        # (No httptools entry: it is not in requirements-build.txt, and
        # uvicorn's h11 fallback is the protocol that actually ships.)
        'uvicorn.lifespan.on',
        'uvicorn.logging',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tensorflow', 'keras', 'datasets', 'pytest', 'torch'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='fitcheck-backend',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='fitcheck-backend',
)
