"""
B-scope: azimuth (deg) against range (km), the usual display of sector-scanning
fighter radars. Shows detection plots, tracks, the bearings of noise jammers
and (optionally) ground truth; objects and tracks can be picked as on the PPI.
"""

from collections import deque
from typing import Dict, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from radarsim.physics.geometry import polar_from_enu
from radarsim.simulation.frame import FrameState

from ..i18n import tr
from ..theme import affiliation_colour, scope_palette
from .base import PICK_RADIUS_PX, ScopeView, pen, qcolor
from .ppi import CLUTTER_PLOT_ID, FALSE_ALARM_ID, PLOT_FADE_LEVELS, RANGE_PRESETS_KM, SYMBOLS


class BScopeView(ScopeView):
    title = "B-Scope"

    def __init__(self, parent=None):
        super().__init__(parent, axes=True)
        p = scope_palette()
        self.max_range_km = 100.0
        self.show_truth = True
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.setLabel("bottom", tr("Azimuth"), units="deg")
        self.plot.setLabel("left", tr("Range"), units="km")
        self._sector = self.plot.plot(pen=pen(p.text_faint, 1, style=Qt.PenStyle.DashLine), connect="finite")
        self._beam = pg.LinearRegionItem(orientation="vertical", movable=False,
                                         brush=pg.mkBrush(qcolor(p.sweep, 0.10)),
                                         pen=pen(p.sweep, 1, 0.6))
        self.plot.addItem(self._beam)
        self._strobes = self.plot.plot(pen=pen(p.hostile, 3.0, 0.35), connect="finite")
        fade = [(i + 1) / PLOT_FADE_LEVELS for i in range(PLOT_FADE_LEVELS)]
        self._brushes = [pg.mkBrush(qcolor(p.echo, a)) for a in fade]
        self._false_brushes = [pg.mkBrush(qcolor(p.clutter, 0.35 + 0.65 * a)) for a in fade]
        self._plots = deque(maxlen=4000)
        self._plot_items = pg.ScatterPlotItem(size=5, pen=None)
        self.plot.addItem(self._plot_items)
        self._tracks = pg.ScatterPlotItem(size=9, symbol="s", brush=pg.mkBrush(qcolor(p.text, 0.85)), pen=pen(p.text))
        self.plot.addItem(self._tracks)
        self._truth = pg.ScatterPlotItem(size=9)
        self.plot.addItem(self._truth)
        self._selection = pg.ScatterPlotItem(size=22, symbol="o", pen=pen(p.accent, 1.5), brush=None)
        self.plot.addItem(self._selection)
        self._track_selection = pg.ScatterPlotItem(size=20, symbol="s", pen=pen(p.accent, 1.5), brush=None)
        self.plot.addItem(self._track_selection)
        self._names: Dict[tuple, pg.TextItem] = {}
        self._truth_pens: Dict[str, object] = {}
        self._last_frame: Optional[FrameState] = None
        self._points: Dict[tuple, tuple] = {}  # (kind, id) -> (azimuth deg, range km)
        self._cursor = None
        self._limits = (-60.0, 60.0)
        self._apply_range()
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.scene().sigMouseMoved.connect(self._on_move)

    def on_wheel(self, direction: int, scene_pos=None) -> None:
        index = min(range(len(RANGE_PRESETS_KM)), key=lambda i: abs(RANGE_PRESETS_KM[i] - self.max_range_km))
        self.max_range_km = RANGE_PRESETS_KM[max(0, min(len(RANGE_PRESETS_KM) - 1, index - direction))]
        self._apply_range()

    def set_max_range(self, km: float) -> None:
        self.max_range_km = float(km)
        self._apply_range()

    def _apply_range(self) -> None:
        self.view_box.setRange(xRange=self._limits, yRange=(0, self.max_range_km), padding=0.02)

    def reset(self) -> None:
        super().reset()
        self._plots.clear()
        self._points.clear()
        self._last_frame = None

    def ingest(self, frame: FrameState) -> None:
        for plot in frame.plots:
            kind = 1 if plot.target_id in (FALSE_ALARM_ID, CLUTTER_PLOT_ID) else 0
            self._plots.append((np.degrees(plot.azimuth), plot.range_m / 1000, plot.time, kind))

    @staticmethod
    def _signed_deg(azimuth_rad: float) -> float:
        return float(np.degrees((azimuth_rad + np.pi) % (2 * np.pi) - np.pi))

    def render(self, frame: FrameState, extrapolate_s: float) -> None:
        p = scope_palette()
        radar = frame.radar
        self._last_frame = frame
        if radar.scan_type == "sector":
            limits = tuple(np.degrees(radar.sector))
        else:
            limits = (-180.0, 180.0)
        if limits != self._limits:
            self._limits = limits
            self._apply_range()
        lo, hi = limits
        r_max = self.max_range_km
        self._sector.setData([lo, lo, np.nan, hi, hi], [0, r_max, np.nan, 0, r_max])
        az = self._signed_deg(radar.antenna_azimuth)
        half = np.degrees(radar.beamwidth_az) / 2
        self._beam.setRegion((az - half, az + half))

        strobe_x, strobe_y = [], []
        for target in frame.targets:
            if target.jammer_active and target.jammer_loss_db > 3.0 and "noise" in target.ecm_type:
                bearing = self._signed_deg(target.azimuth)
                strobe_x += [bearing, bearing, np.nan]
                strobe_y += [0.0, r_max, np.nan]
        self._strobes.setData(strobe_x, strobe_y)

        origin = np.asarray(radar.position)
        persistence = 4.0
        now = frame.time + extrapolate_s
        while self._plots and now - self._plots[0][2] > persistence:
            self._plots.popleft()
        if self._plots:
            data = np.array(self._plots)
            age = np.clip((now - data[:, 2]) / persistence, 0, 0.999)
            levels = (PLOT_FADE_LEVELS - 1 - (age * PLOT_FADE_LEVELS).astype(int)).clip(0)
            false = data[:, 3] > 0 if self.show_truth else np.zeros(len(data), dtype=bool)
            brushes = [
                self._false_brushes[i] if is_false else self._brushes[i] for i, is_false in zip(levels, false)
            ]
            self._plot_items.setData(data[:, 0], data[:, 1], brush=brushes)
        else:
            self._plot_items.setData([], [])

        points: Dict[tuple, tuple] = {}
        names: Dict[tuple, tuple] = {}
        tx, ty = [], []
        for track in frame.tracks:
            position = np.array([track.position[0], track.position[1], origin[2]])
            rng, a, _ = polar_from_enu(position - origin)
            point = (self._signed_deg(a), rng / 1000)
            tx.append(point[0])
            ty.append(point[1])
            points[("track", track.track_id)] = point
            if track.track_id == self.selected_track_id:
                names[("track", track.track_id)] = (*point, f"T{track.track_id}", p.accent)
        self._tracks.setData(tx, ty)

        xs, ys, symbols, pens = [], [], [], []
        if self.show_truth:
            for target in frame.targets:
                point = (self._signed_deg(target.azimuth), target.range_m / 1000)
                xs.append(point[0])
                ys.append(point[1])
                points[("target", target.target_id)] = point
                symbols.append(SYMBOLS.get(target.affiliation, "p"))
                colour = affiliation_colour(p, target.affiliation, target.target_type)
                if colour not in self._truth_pens:
                    self._truth_pens[colour] = pen(colour, 1.4)
                pens.append(self._truth_pens[colour])
                if len(frame.targets) <= 12 or target.target_id == self.selected_id:
                    names[("target", target.target_id)] = (*point, target.name, colour)
        self._truth.setData(xs, ys, symbol=symbols, pen=pens, brush=None)
        self._points = points

        chosen = points.get(("target", self.selected_id))
        if chosen is None and self.selected_id is not None:
            target = frame.target(self.selected_id)
            if target is not None:
                chosen = (self._signed_deg(target.azimuth), target.range_m / 1000)
        self._selection.setData([chosen[0]] if chosen else [], [chosen[1]] if chosen else [])
        chosen_track = points.get(("track", self.selected_track_id))
        self._track_selection.setData(
            [chosen_track[0]] if chosen_track else [], [chosen_track[1]] if chosen_track else []
        )

        for key in [k for k in self._names if k not in names]:
            self.plot.removeItem(self._names.pop(key))
        for key, (x, y, text, colour) in names.items():
            item = self._names.get(key)
            if item is None:
                item = self.label(text, colour, 9)
                item.setAnchor((-0.15, 1.1))
                self._names[key] = item
            elif item.toPlainText() != text:
                item.setText(text, color=colour)
            item.setPos(x, y)

        if self._cursor is not None:
            self.set_readout(f"AZ {self._cursor[0]:+7.1f}°   RNG {self._cursor[1]:6.1f} km")
        else:
            self.set_readout("")

    def _on_move(self, scene_pos) -> None:
        if self.plot.sceneBoundingRect().contains(scene_pos):
            point = self.view_box.mapSceneToView(scene_pos)
            self._cursor = (point.x(), point.y()) if 0.0 <= point.y() <= self.max_range_km else None
        else:
            self._cursor = None

    def _on_click(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._points:
            if event.button() == Qt.MouseButton.LeftButton:
                self.cleared.emit()
            return
        click = event.scenePos()
        best, best_d = None, PICK_RADIUS_PX
        for key, (x, y) in self._points.items():
            pixel = self.view_box.mapViewToScene(pg.Point(x, y))
            d = float(np.hypot(pixel.x() - click.x(), pixel.y() - click.y()))
            if d < best_d:
                best, best_d = key, d
        if best is None:
            self.cleared.emit()
        elif best[0] == "target":
            self.target_clicked.emit(best[1])
        else:
            self.track_clicked.emit(best[1])
