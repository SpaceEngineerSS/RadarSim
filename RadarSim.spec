# PyInstaller build for the RadarSim desktop application.
#
#   pip install -e ".[gui,build]"
#   pyinstaller --noconfirm --clean RadarSim.spec
#
# One-folder build: it starts faster than a one-file build, which has to
# unpack itself to a temporary folder on every launch.

import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# The version of the package, read from pyproject.toml so that the executable
# and the application bundle say the same as `radarsim --version`.
VERSION = re.search(
    r'^version = "([^"]+)"', Path("pyproject.toml").read_text(encoding="utf-8"), re.M
).group(1)

version_resource = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    numbers = tuple(int(part) for part in VERSION.split(".")[:3]) + (0,)
    version_resource = VSVersionInfo(
        ffi=FixedFileInfo(filevers=numbers, prodvers=numbers),
        kids=[
            StringFileInfo(
                [
                    StringTable(
                        "040904B0",
                        [
                            StringStruct("ProductName", "RadarSim"),
                            StringStruct("FileDescription", "RadarSim radar simulator"),
                            StringStruct("FileVersion", VERSION),
                            StringStruct("ProductVersion", VERSION),
                            StringStruct("OriginalFilename", "RadarSim.exe"),
                            StringStruct("LegalCopyright", "MIT licence"),
                        ],
                    )
                ]
            ),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )

datas = collect_data_files("radarsim")  # scenarios, fonts, icons, translations

hiddenimports = collect_submodules("radarsim") + [
    "pyqtgraph.opengl",
    "OpenGL.platform.win32",
    "OpenGL.platform.glx",
    "OpenGL.platform.darwin",
]

# Large modules the application never imports.
excludes = [
    "tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pytest", "sphinx",
    "docutils", "PyQt5", "PyQt6", "PySide2",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtQuick",
    "PySide6.QtQml", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf",
    "PySide6.QtBluetooth", "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSql",
]

a = Analysis(
    ["run_gui.py"],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RadarSim",
    console=False,
    icon="radarsim/ui/assets/radarsim.ico",
    version=version_resource,
)

coll = COLLECT(exe, a.binaries, a.datas, name="RadarSim")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="RadarSim.app",
        icon="radarsim/ui/assets/radarsim.png",
        bundle_identifier="io.github.spaceengineerss.radarsim",
        version=VERSION,
        info_plist={
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
        },
    )
