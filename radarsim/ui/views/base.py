"""Shared plumbing for the scope views."""

from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from radarsim.simulation.frame import FrameState

from ..theme import scope_palette
from ..theme.fonts import mono_font

NICE_STEPS = (1.0, 2.0, 2.5, 5.0)
PICK_RADIUS_PX = 14.0


def nice_step(span: float, divisions: int = 4) -> float:
    """Round ``span / divisions`` to 1, 2, 2.5 or 5 times a power of ten."""
    raw = max(span / divisions, 1e-9)
    exponent = np.floor(np.log10(raw))
    for mantissa in NICE_STEPS + (10.0,):
        step = mantissa * 10**exponent
        if step >= raw:
            return float(step)
    return float(10 ** (exponent + 1))


def qcolor(hex_colour: str, alpha: float = 1.0) -> QColor:
    colour = QColor(hex_colour)
    colour.setAlphaF(max(0.0, min(1.0, alpha)))
    return colour


def pen(hex_colour: str, width: float = 1.0, alpha: float = 1.0, style=Qt.PenStyle.SolidLine) -> QPen:
    result = QPen(qcolor(hex_colour, alpha))
    result.setWidthF(width)
    result.setCosmetic(True)
    result.setStyle(style)
    return result


class ScopeViewBox(pg.ViewBox):
    """
    ViewBox whose own mouse pan and zoom are off. Wheel steps and drags are
    handed to the view, which decides what they mean (zoom about the cursor,
    pan, move an object).
    """

    def __init__(
        self,
        on_wheel: Optional[Callable[[int, object], None]] = None,
        on_drag: Optional[Callable[[object], bool]] = None,
    ):
        super().__init__(enableMenu=False)
        self.setMouseEnabled(False, False)
        self._on_wheel = on_wheel
        self._on_drag = on_drag

    def wheelEvent(self, event, axis=None):
        if self._on_wheel is not None:
            self._on_wheel(1 if event.delta() > 0 else -1, event.scenePos())
            event.accept()
        else:
            event.ignore()

    def mouseDragEvent(self, event, axis=None):
        if self._on_drag is not None and self._on_drag(event):
            event.accept()
        else:
            event.ignore()


class ScopeView(QWidget):
    """Base class: a pyqtgraph plot in the scope colours, with a readout line."""

    target_clicked = Signal(int)
    track_clicked = Signal(int)
    cleared = Signal()  # a click on nothing

    title = "Scope"

    def __init__(self, parent: Optional[QWidget] = None, axes: bool = False):
        super().__init__(parent)
        p = scope_palette()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.view_box = ScopeViewBox(self.on_wheel, self.on_drag)
        self.plot = pg.PlotWidget(viewBox=self.view_box, background=p.scope_background)
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.plot.setAccessibleName(self.title)
        if axes:
            for name in ("left", "bottom"):
                axis = self.plot.getAxis(name)
                axis.setPen(pen(p.scope_grid_major))
                axis.setTextPen(pen(p.scope_label))
                axis.setTickFont(mono_font(10))
        else:
            self.plot.hideAxis("left")
            self.plot.hideAxis("bottom")
        layout.addWidget(self.plot)
        self.selected_id: Optional[int] = None
        self.selected_track_id: Optional[int] = None

        # Text over the picture: the cursor readout at the bottom left and a
        # line that says what a click will do at the top left.
        self._readout = self._overlay(p.scope_label)
        self._hint = self._overlay(p.accent)

    def _overlay(self, colour: str) -> QLabel:
        label = QLabel(self.plot)
        label.setFont(mono_font(10))
        label.setStyleSheet(
            f"color: {colour}; background: rgba(11, 13, 14, 190); padding: 2px 6px; border: none;"
        )
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        label.hide()
        return label

    def set_readout(self, text: str) -> None:
        self._set_overlay(self._readout, text)

    def set_hint(self, text: str) -> None:
        self._set_overlay(self._hint, text)

    def _set_overlay(self, label: QLabel, text: str) -> None:
        if label.text() != text:
            label.setText(text)
            label.adjustSize()
        label.setVisible(bool(text))
        self._place_overlays()

    def _place_overlays(self) -> None:
        self._readout.move(8, self.plot.height() - self._readout.height() - 8)
        self._hint.move(8, 8)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_overlays()

    # Subclasses implement these
    def ingest(self, frame: FrameState) -> None:
        """Take what must not be missed from every frame, shown or not (plots)."""

    def render(self, frame: FrameState, extrapolate_s: float) -> None:  # noqa: D401
        raise NotImplementedError

    def reset(self) -> None:
        self.selected_id = None
        self.selected_track_id = None

    def on_wheel(self, direction: int, scene_pos=None) -> None:
        pass

    def on_drag(self, event) -> bool:
        return False

    def set_selected(self, target_id: Optional[int]) -> None:
        self.selected_id = target_id

    def set_selected_track(self, track_id: Optional[int]) -> None:
        self.selected_track_id = track_id

    def label(self, text: str = "", colour: Optional[str] = None, size: int = 10) -> pg.TextItem:
        item = pg.TextItem(text, color=colour or scope_palette().scope_label, anchor=(0, 0.5))
        item.setFont(mono_font(size))
        self.plot.addItem(item)
        return item

    def export_image(self, path: str) -> None:
        """Save the picture as it is drawn now: .svg as vectors, anything else as pixels."""
        if str(path).lower().endswith(".svg"):
            from PySide6.QtSvg import QSvgGenerator

            generator = QSvgGenerator()
            generator.setFileName(str(path))
            generator.setSize(self.plot.size())
            generator.setViewBox(QRect(0, 0, self.plot.width(), self.plot.height()))
            generator.setTitle(f"RadarSim {self.title}")
            painter = QPainter()
            if not painter.begin(generator):
                raise OSError(f"could not write {path}")
            self.plot.render(painter)
            painter.end()
        elif not self.plot.grab().save(str(path)):
            raise OSError(f"could not write {path}")
