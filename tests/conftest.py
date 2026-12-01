"""Shared pytest configuration."""

import os
import sys
import tempfile

_exit_status = 0
_sandbox = tempfile.TemporaryDirectory(prefix="radarsim-tests-", ignore_cleanup_errors=True)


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


def _close_the_interface() -> None:
    """Leave Qt the way an application does: windows closed, threads done, then the application."""
    from PySide6.QtCore import QCoreApplication, QThreadPool
    from PySide6.QtWidgets import QApplication

    app = QCoreApplication.instance()
    if app is None:
        return
    if isinstance(app, QApplication):
        for widget in QApplication.topLevelWidgets():
            controller = getattr(widget, "controller", None)
            if controller is not None and hasattr(controller, "shutdown"):
                controller.shutdown()
            widget.hide()
            widget.deleteLater()
    QThreadPool.globalInstance().waitForDone(5000)
    for _ in range(3):
        app.processEvents()
    app.shutdown()


def pytest_unconfigure(config):
    if "PySide6" not in sys.modules:
        return
    # Tests leave windows and their simulation threads behind. With those alive
    # at the end, PySide6 6.12 crashed on the way out after every test had
    # passed: an abort in bool_dealloc while the interpreter finalised, or an
    # access violation when the process was ended without finalising. Closing
    # them here, as an application does on quit, avoids both.
    _close_the_interface()
    if os.environ.get("RADARSIM_TEST_EXIT") == "hard":
        # Escape hatch for a Qt build that still crashes while finalising:
        # leave without finalising, with pytest's own exit status.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_exit_status)
