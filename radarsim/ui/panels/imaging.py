"""
Imaging window: an ISAR image of the selected object or a SAR image of a patch
of ground, computed on a background thread from a copy of the radar and the
targets as they are at that moment.
"""

from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from radarsim.simulation.imaging import ImagingResult, imaging_snapshot, isar_image, sar_image

from ..i18n import tr
from ..theme import SPACE, palette, scope_palette
from ..views.base import pen
from ..widgets import NumberField, Segmented, caption
from .analysis import _Job, _Signals, _styled_plot

DYNAMIC_RANGE_DB = 45.0


def _colormap() -> pg.ColorMap:
    p = scope_palette()
    return pg.ColorMap(
        [0.0, 0.4, 0.75, 1.0],
        [pg.mkColor(c) for c in (p.scope_background, "#1d3a3d", p.sweep, "#f2efe2")],
    )


class ImagingWindow(QDialog):
    """Non-modal window; ``selected`` returns the id of the object selected in the main window."""

    def __init__(self, controller, selected: Callable[[], Optional[int]], parent=None):
        super().__init__(parent)
        self.c = controller
        self._selected = selected
        self.result: Optional[ImagingResult] = None
        self.setWindowTitle(tr("Imaging"))
        self.resize(980, 620)
        self.setModal(False)
        p = palette()

        # The themed background is painted by a child, as in the main window.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        root = QWidget()
        root.setObjectName("Root")
        root.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        outer.addWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(SPACE.lg, SPACE.lg, SPACE.lg, SPACE.lg)
        layout.setSpacing(SPACE.lg)
        side = QWidget()
        side.setFixedWidth(300)
        form = QVBoxLayout(side)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(SPACE.s)

        self.mode = Segmented([(tr("ISAR · object"), "isar"), (tr("SAR · ground"), "sar")])
        self.mode.set_value("isar")
        self.mode.selected.connect(self._set_mode)
        form.addWidget(self.mode)

        grid = QGridLayout()
        grid.setHorizontalSpacing(SPACE.m)
        grid.setVerticalSpacing(2)
        self.bandwidth = NumberField("MHz", 10, 2000, 0, 1e6, 10)
        self.bandwidth.setValue(300)
        self.speed = NumberField("m/s", 10, 1000, 0, step=10)
        self.speed.setValue(150)
        self.altitude = NumberField("m", 100, 20000, 0, step=100)
        self.altitude.setValue(3000)
        self.centre = NumberField("km", 0.5, 400, 1, 1e3, 1)
        self.centre.setValue(10)
        self.swath = NumberField("m", 100, 2000, 0, step=50)
        self.swath.setValue(400)
        self._sar_rows = []
        fields = (
            (tr("Imaging bandwidth"), self.bandwidth, False),
            (tr("Platform speed"), self.speed, True),
            (tr("Platform altitude"), self.altitude, True),
            (tr("Scene range"), self.centre, True),
            (tr("Swath"), self.swath, True),
        )
        for row, (text, widget, sar_only) in enumerate(fields):
            label = caption(text)
            grid.addWidget(label, row, 0)
            grid.addWidget(widget, row, 1)
            if sar_only:
                self._sar_rows += [label, widget]
        form.addLayout(grid)

        self.hint = caption("", "faint")
        self.hint.setWordWrap(True)
        form.addWidget(self.hint)
        self.run = QPushButton(tr("Make image"))
        self.run.setProperty("variant", "primary")
        self.run.clicked.connect(self.compute)
        form.addWidget(self.run)
        self.summary = QLabel("")
        self.summary.setProperty("role", "value")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addWidget(self.summary)
        self.notes = caption("")
        self.notes.setWordWrap(True)
        form.addWidget(self.notes)
        form.addStretch()
        layout.addWidget(side)

        self.plot = _styled_plot(tr("Range from centre [m]"), tr("Cross-range [m]"))
        self.plot.setAspectLocked(True)
        self._image = pg.ImageItem()
        self._image.setLookupTable(_colormap().getLookupTable(nPts=256))
        self.plot.addItem(self._image)
        self._true = pg.ScatterPlotItem(size=12, symbol="o", pen=pen(p.accent, 1.2), brush=None)
        self._apparent = pg.ScatterPlotItem(size=12, symbol="x", pen=pen(p.hostile, 1.4), brush=None)
        self.plot.addItem(self._true)
        self.plot.addItem(self._apparent)
        self._labels = []
        layout.addWidget(self.plot, 1)

        self._pool = QThreadPool.globalInstance()
        self._signals: Optional[_Signals] = None
        self._set_mode("isar")

    # ------------------------------------------------------------------ form

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        for widget in self._sar_rows:
            widget.setVisible(mode == "sar")
        if mode == "isar":
            self.bandwidth.setValue(300)
            self.hint.setText(
                tr("Images the object selected in the main window. It has to turn in front of the radar: fly past it, or manoeuvre.")
            )
        else:
            self.bandwidth.setValue(150)
            self.hint.setText(
                tr("Images the ground around the selected object or, with none selected, at the scene range due north. A radar that stands still is put on a platform with the speed and altitude given here.")
            )

    # --------------------------------------------------------------- compute

    def compute(self) -> None:
        if self.c.engine is None:
            return
        selected = self._selected()
        if self._mode == "isar" and selected is None:
            self.summary.setText(tr("Select an object first."))
            return
        try:
            snapshot = self.c.call(lambda engine: imaging_snapshot(engine.viewed_engine))
        except Exception as exc:  # shown to the user
            self.summary.setText(str(exc))
            return
        bandwidth = self.bandwidth.value() * 1e6
        if self._mode == "isar":

            def work(_signals):
                return isar_image(snapshot, selected, bandwidth_hz=bandwidth)

        else:
            moving = float(np.hypot(*snapshot.radar.state.velocity[:2])) >= 10.0
            speed = None if moving else self.speed.value()
            altitude = None if moving else self.altitude.value()
            centre, swath = self.centre.value() * 1e3, self.swath.value()

            def work(_signals):
                return sar_image(
                    snapshot,
                    target_id=selected,
                    centre_range_m=centre,
                    bandwidth_hz=bandwidth,
                    platform_speed_mps=speed,
                    platform_altitude_m=altitude,
                    swath_m=swath,
                )

        self.run.setEnabled(False)
        self.summary.setText(tr("Computing…"))
        self.notes.setText("")
        signals = _Signals()
        signals.done.connect(self._show)
        signals.failed.connect(self._failed)
        self._signals = signals
        self._pool.start(_Job(work, signals))

    def _failed(self, message: str) -> None:
        self.summary.setText(message)
        self.run.setEnabled(True)

    def _show(self, result: ImagingResult) -> None:
        self.result = result
        self.run.setEnabled(True)
        image = np.clip(result.image_db, -DYNAMIC_RANGE_DB, 0.0)
        range_axis, cross_axis = result.range_axis_m, result.cross_range_axis_m
        # ImageItem takes (x, y): range along x, cross-range along y.
        self._image.setImage(image.T, levels=(-DYNAMIC_RANGE_DB, 0.0), autoLevels=False)
        dx = (range_axis[-1] - range_axis[0]) / max(len(range_axis) - 1, 1)
        dy = (cross_axis[-1] - cross_axis[0]) / max(len(cross_axis) - 1, 1)
        self._image.setRect(
            range_axis[0] - dx / 2, cross_axis[0] - dy / 2, dx * len(range_axis), dy * len(cross_axis)
        )
        self.plot.setRange(
            xRange=(range_axis[0], range_axis[-1]), yRange=(cross_axis[0], cross_axis[-1]), padding=0.02
        )
        for label in self._labels:
            self.plot.removeItem(label)
        self._labels = []
        p = scope_palette()
        true = [m for m in result.markers if m.kind == "true" and m.label]
        apparent = [m for m in result.markers if m.kind == "apparent"]
        self._true.setData([m.range_m for m in true], [m.cross_range_m for m in true])
        self._apparent.setData([m.range_m for m in apparent], [m.cross_range_m for m in apparent])
        for marker in true + apparent:
            text = marker.label if marker.kind == "true" else tr("{name} as imaged").format(name=marker.label)
            label = pg.TextItem(text, color=p.accent if marker.kind == "true" else p.hostile, anchor=(-0.1, 1.1))
            label.setPos(marker.range_m, marker.cross_range_m)
            self.plot.addItem(label)
            self._labels.append(label)

        values = result.parameters
        lines = [
            f"{result.title}",
            tr("Resolution {r:.2f} m in range, {c:.2f} m across").format(
                r=result.range_resolution_m, c=result.cross_range_resolution_m
            ),
        ]
        if result.kind == "isar":
            lines.append(
                tr("{t:.2f} s of {n:.0f} pulses; aspect turning {w:+.2f} °/s").format(
                    t=values["cpi_s"], n=values["pulses"], w=values["rotation_deg_s"]
                )
            )
        else:
            lines.append(
                tr("Aperture {t:.1f} s at {v:.0f} m/s; antenna {a:.2f} m").format(
                    t=values["aperture_s"], v=values["platform_speed_mps"], a=values["antenna_length_m"]
                )
            )
        lines.append(tr("SNR per pulse {s:.0f} dB").format(s=values["snr_per_pulse_db"]))
        self.summary.setText("\n".join(lines))
        self.notes.setText("\n".join(result.notes))
