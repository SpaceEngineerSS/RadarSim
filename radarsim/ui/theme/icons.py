"""SVG line icons recoloured to the active palette."""

from functools import cache

import numpy as np
from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import ASSETS, palette


@cache
def _svg(name: str) -> str:
    return (ASSETS / "icons" / f"{name}.svg").read_text(encoding="utf-8")


def _pixmap(name: str, colour: str, size: int) -> QPixmap:
    data = QByteArray(_svg(name).replace("currentColor", colour).encode("utf-8"))
    renderer = QSvgRenderer(data)
    # At least 2x, and more where the screen asks for it, so icons stay crisp.
    app = QGuiApplication.instance()
    scale = max(2, int(np.ceil(app.devicePixelRatio())) if app is not None else 2)
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size * scale, size * scale))
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def tinted_svg_file(name: str, colour: str, directory) -> str:
    """Write the icon in one colour to ``directory`` and return its path (for the stylesheet)."""
    path = directory / f"{name}-{colour.lstrip('#')}.svg"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(_svg(name).replace("currentColor", colour), encoding="utf-8")
    return path.as_posix()


def icon(name: str, size: int = 18, colour: str = None) -> QIcon:
    """Icon with normal, disabled and active (accent) states."""
    p = palette()
    result = QIcon()
    result.addPixmap(_pixmap(name, colour or p.text_muted, size), QIcon.Mode.Normal)
    result.addPixmap(_pixmap(name, p.text_faint, size), QIcon.Mode.Disabled)
    result.addPixmap(_pixmap(name, p.text, size), QIcon.Mode.Active)
    result.addPixmap(_pixmap(name, p.accent, size), QIcon.Mode.Normal, QIcon.State.On)
    return result
