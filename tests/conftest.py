"""Shared pytest configuration."""

import os
import sys
import tempfile

_exit_status = 0
_sandbox = tempfile.TemporaryDirectory(prefix="radarsim-tests-")


def pytest_configure(config):
    # The interface stores its settings and recordings per user. Tests get a
    # throw-away location so a run never touches the developer's own files.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtCore import QSettings, QStandardPaths
    except ImportError:
        return
    QStandardPaths.setTestModeEnabled(True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, _sandbox.name)


def pytest_sessionfinish(session, exitstatus):
    global _exit_status
    _exit_status = int(exitstatus)


def pytest_unconfigure(config):
    # PySide6 6.12 can abort during interpreter finalisation ("bool_dealloc") after
    # every test has passed. Once pytest has reported, leave without finalising so
    # that a teardown bug in Qt cannot turn a green run red.
    if "PySide6" in sys.modules:
        sys.stdout.flush()
        sys.stderr.flush()
        # The sandbox is left to the operating system: Qt may still hold files in it.
        os._exit(_exit_status)
