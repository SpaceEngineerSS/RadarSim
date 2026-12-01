"""
A-scope: received power against range along the beam.

The trace is the range profile the engine computes for the present pointing
angle (``radarsim.simulation.ascope``): single-pulse video after the matched
filter, in decibels above the mean thermal noise, with receiver noise, any
noise jamming, surface clutter and the echoes of the objects in the beam.
The dashed line is the detection threshold of one pulse for the configured
false-alarm probability; with a CFAR it is the adaptive threshold computed
over this profile. Nothing in the picture is made up by the display.
"""

import numpy as np
from PySide6.QtCore import Qt

from radarsim.simulation.frame import FrameState

from ..i18n import tr
from ..theme import scope_palette
from .base import ScopeView, pen


class AScopeView(ScopeView):
    title = "A-Scope"

    def __init__(self, parent=None):
        super().__init__(parent, axes=True)
        p = scope_palette()
        self.plot.setLabel("bottom", tr("Range"), units="km")
        self.plot.setLabel("left", tr("Power above noise"), units="dB")
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self._trace = self.plot.plot(pen=pen(p.echo, 1.0, 0.9))
        self._threshold = self.plot.plot(
            pen=pen(p.threshold, 1.0, style=Qt.PenStyle.DashLine), connect="finite"
        )
        self._selected = self.plot.plot(pen=pen(p.accent, 1.0, 0.8, Qt.PenStyle.DotLine))
        self._info = self.label("", p.scope_label, 10)
        self._info.setAnchor((0.0, 0.0))
        self.max_range_km = 100.0
        self._top_db = 45.0
        self._cursor_km = None
        self.plot.scene().sigMouseMoved.connect(self._on_move)

    def set_max_range(self, km: float) -> None:
        self.max_range_km = float(km)

    def _on_move(self, scene_pos) -> None:
        if self.plot.sceneBoundingRect().contains(scene_pos):
            self._cursor_km = self.view_box.mapSceneToView(scene_pos).x()
        else:
            self._cursor_km = None

    def render(self, frame: FrameState, extrapolate_s: float) -> None:
        profile = frame.range_profile
        if profile is None:
            self._trace.setData([], [])
            self._threshold.setData([], [])
            self._selected.setData([], [])
            self._info.setText(tr("No range profile in this frame (recordings do not hold one)."))
            self.set_readout("")
            return
        ranges = profile.range_m / 1000.0
        r_max = min(self.max_range_km, float(ranges[-1]))
        shown = ranges <= r_max
        self._trace.setData(ranges[shown], profile.power_db[shown])
        self._threshold.setData(ranges[shown], profile.threshold_db[shown])

        peak = float(np.max(profile.power_db[shown])) if np.any(shown) else 0.0
        top = max(45.0, 10.0 * np.ceil((peak + 6.0) / 10.0))
        # The scale grows at once and comes back down slowly, so it does not pump.
        self._top_db = top if top > self._top_db else max(top, self._top_db - 0.2)
        self.view_box.setRange(xRange=(0, r_max), yRange=(-15.0, self._top_db), padding=0)

        target = frame.target(self.selected_id) if self.selected_id is not None else None
        if target is not None and target.range_m / 1000.0 <= r_max:
            self._selected.setData([target.range_m / 1000.0] * 2, [-15.0, self._top_db])
        else:
            self._selected.setData([], [])

        finite = profile.threshold_db[np.isfinite(profile.threshold_db)]
        threshold = float(np.median(finite)) if finite.size else float("nan")
        text = (
            f"AZ {np.degrees(profile.azimuth) % 360:05.1f}   Pfa {frame.settings.get('pfa', 0.0):.0e}   "
            + tr("one pulse")
            + "   "
            + (f"{profile.cfar}-CFAR" if profile.cfar else tr("fixed threshold"))
            + f" {threshold:.1f} dB"
        )
        if profile.noise_level_db > 0.05:
            text += "   " + tr("jamming +{level} dB").format(level=f"{profile.noise_level_db:.1f}")
        self._info.setText(text)
        self._info.setPos(r_max * 0.02, self._top_db - 1.0)

        if self._cursor_km is not None and 0.0 <= self._cursor_km <= r_max:
            index = int(np.argmin(np.abs(ranges - self._cursor_km)))
            self.set_readout(f"RNG {ranges[index]:7.2f} km   {profile.power_db[index]:+6.1f} dB")
        else:
            self.set_readout("")
