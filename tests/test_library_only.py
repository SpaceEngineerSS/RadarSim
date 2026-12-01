"""
The plain installation, ``pip install radarsim``: no Qt and no h5py.

The library and the command line have to work without either, and what does
need an extra has to say which one. The tests run a fresh interpreter in which
those packages cannot be imported, whether or not they are installed here.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

BLOCK = """
import sys

class _Missing:
    blocked = {"PySide6", "shiboken6", "pyqtgraph", "OpenGL", "h5py"}

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _Missing())
"""


def _run(body: str, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCK + body],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        timeout=300,
    )


def _main(*arguments: str, cwd=None) -> subprocess.CompletedProcess:
    return _run(f"from radarsim.__main__ import main\nraise SystemExit(main({list(arguments)!r}))", cwd=cwd)


def test_library_imports_without_qt_and_without_h5py():
    result = _run(
        """
import radarsim
import radarsim.cli
import radarsim.io
import radarsim.io.exporter
import radarsim.io.recording
import radarsim.io.replay_loader
import radarsim.io.report
import radarsim.io.scenario_loader
import radarsim.physics
import radarsim.signal
import radarsim.simulation.analysis
import radarsim.simulation.engine
import radarsim.simulation.imaging
import radarsim.simulation.network_manager
import radarsim.tracking
loaded = {name.split(".")[0] for name in sys.modules}
assert not loaded & _Missing.blocked, loaded & _Missing.blocked
print(radarsim.__version__)
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_headless_run_and_looks_file_work_without_the_extras(tmp_path):
    result = _main("--headless", "radar_network", "--duration", "20", "--seed", "3", "--out", "looks.csv", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "fused tracks" in result.stdout
    assert (tmp_path / "looks.csv").stat().st_size > 0


def test_recording_without_h5py_names_the_extra(tmp_path):
    result = _main("--headless", "basic_tracking", "--duration", "2", "--record", "run.h5", cwd=tmp_path)
    assert result.returncode == 1
    assert "radarsim[recording]" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "run.h5").exists()


def test_reading_a_recording_without_h5py_names_the_extra():
    result = _run(
        """
from radarsim.io.recording import Recording, RecordingUnavailable, recording_version
from radarsim.io.replay_loader import ReplayLoader
for reader in (Recording, ReplayLoader, recording_version):
    try:
        reader("nothing.h5")
    except RecordingUnavailable as exc:
        assert "radarsim[recording]" in str(exc)
    else:
        raise SystemExit(f"{reader.__name__} did not complain")
"""
    )
    assert result.returncode == 0, result.stderr


def test_interface_without_qt_names_the_extra():
    result = _main()
    assert result.returncode == 1
    assert "radarsim[gui]" in result.stderr
    assert "Traceback" not in result.stderr


def test_core_packages_never_import_qt():
    for package in ("physics", "signal", "tracking", "simulation", "io"):
        for path in (ROOT / "radarsim" / package).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "PySide6" not in text and "pyqtgraph" not in text, path


def test_one_version_number_everywhere():
    if not (ROOT / "tools" / "check_version.py").exists():
        pytest.skip("the tools are not part of this copy")
    spec = importlib.util.spec_from_file_location("check_version", ROOT / "tools" / "check_version.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.problems() == []


def test_gui_extra_brings_recordings_and_the_plain_package_does_not():
    import re

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    core = re.search(r"^dependencies = \[(.*?)^\]", text, re.M | re.S).group(1)
    gui = re.search(r"^gui = \[(.*?)^\]", text, re.M | re.S).group(1)
    assert "h5py" not in core and "PySide6" not in core
    assert "radarsim[recording]" in gui
