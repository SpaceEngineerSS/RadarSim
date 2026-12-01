"""
Plan position indicator.

North-up polar display centred on the radar (km). Layers, bottom to top:
range/bearing grid, sector limits, beam afterglow and sweep line, jamming
strobes, detection plots (fading over one revisit period), track symbols with
history and velocity leaders, ground truth with routes (optional), selection
rings, the measuring line. In a network the other radars, their bearings on
jammers, the fused tracks and the jammer fixes are drawn over the picture of
the radar on display.

The wheel zooms about the cursor and a drag moves the picture; the range
scale (the outer ring) is stepped separately. Labels are placed so that they
cover neither each other nor a symbol. Positions are extrapolated between
simulation frames so motion stays smooth at the display refresh rate.

In the scenario editor a drag on an object moves it, a drag on the end of
its velocity leader sets its course and speed, and clicks place objects or
waypoints.
"""

import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QPainterPath, QPolygonF
from PySide6.QtWidgets import QGraphicsPathItem

from radarsim.simulation.frame import FrameState

from ..i18n import tr
from ..theme import affiliation_colour, scope_palette
from .base import PICK_RADIUS_PX, ScopeView, nice_step, pen, qcolor
from .declutter import guide_line, label_rect, place_labels

RANGE_PRESETS_KM = (5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600)
PLOT_FADE_LEVELS = 8
LEADER_TIMES_S = (10.0, 20.0, 30.0, 60.0, 120.0, 180.0, 300.0, 600.0)
SYMBOLS = {"friend": "o", "hostile": "d", "neutral": "s", "unknown": "p"}
VIEW_MARGIN = 1.12  # the picture is this much wider than the outer ring
MIN_SPAN_KM = 0.25
MAX_NAMES = 40  # beyond this only the selected and the pointed-at object are named
LABEL_PERIOD_S = 0.15  # label positions are chosen this often, and follow in between
FALSE_ALARM_ID = -1
CLUTTER_PLOT_ID = -2


def _xy_km(position) -> Tuple[float, float]:
    return position[0] / 1000.0, position[1] / 1000.0


class PPIView(ScopeView):
    title = "PPI"

    point_picked = Signal(float, float)  # metres, editor placement
    waypoint_picked = Signal(float, float)  # metres, editor route
    object_moved = Signal(int, float, float)  # target id, metres
    velocity_dragged = Signal(int, float, float)  # target id, m/s east and north
    drag_started = Signal()
    drag_finished = Signal(str)  # what was done, for the undo list
    range_scale_changed = Signal(float)  # km
    measured = Signal()  # the second point of a measurement was set

    def __init__(self, parent=None):
        super().__init__(parent)
        p = scope_palette()
        self.plot.setAspectLocked(True)
        self.max_range_km = 100.0
        self.show_truth = True
        self.show_ellipses = True
        self.afterglow = True
        self.editing = False
        self.interaction = "select"  # or "place", "route" (editor), "measure"
        self._radar_xy = (0.0, 0.0)
        self._centre: Optional[Tuple[float, float]] = None  # None: on the radar
        self._span_km = self.max_range_km * VIEW_MARGIN
        self._plots: Deque[Tuple[float, float, float, int]] = deque(maxlen=4000)
        self._persistence_s = 10.0
        self._drag: Optional[Tuple[str, int]] = None
        self._cursor: Optional[Tuple[float, float]] = None  # km
        self._hover_target: Optional[int] = None
        self._hover_track: Optional[int] = None
        self._measure: List[dict] = []
        self._leader_s = 60.0

        self._grid = self.plot.plot(pen=pen(p.scope_grid, 1.0), connect="finite")
        self._grid_major = self.plot.plot(pen=pen(p.scope_grid_major, 1.0), connect="finite")
        self._sector = self.plot.plot(pen=pen(p.text_faint, 1.0, style=Qt.PenStyle.DashLine), connect="finite")
        self._glow = QGraphicsPathItem()
        self._glow.setPen(pen(p.sweep, 0.0, 0.0))
        self._glow.setBrush(QBrush(qcolor(p.sweep, 0.07)))
        self.plot.addItem(self._glow)
        self._strobes = QGraphicsPathItem()
        self._strobes.setPen(pen(p.hostile, 0.0, 0.0))
        self._strobes.setBrush(QBrush(qcolor(p.hostile, 0.10)))
        self.plot.addItem(self._strobes)
        self._sweep = self.plot.plot(pen=pen(p.sweep, 1.5, 0.85))
        fade = [(i + 1) / PLOT_FADE_LEVELS for i in range(PLOT_FADE_LEVELS)]
        self._plot_brushes = [pg.mkBrush(qcolor(p.echo, a)) for a in fade]
        self._false_brushes = [pg.mkBrush(qcolor(p.clutter, 0.35 + 0.65 * a)) for a in fade]
        self._plot_items = pg.ScatterPlotItem(size=4, pen=None, pxMode=True)
        self.plot.addItem(self._plot_items)
        self._false = pg.ScatterPlotItem(size=7, symbol="x", pen=pen(p.expendable, 1.2), brush=None)
        self.plot.addItem(self._false)

        self._track_history = pg.ScatterPlotItem(size=2.5, pen=None, brush=pg.mkBrush(qcolor(p.text_muted, 0.55)))
        self.plot.addItem(self._track_history)
        self._track_leaders = self.plot.plot(pen=pen(p.text_muted, 1.0), connect="finite")
        self._track_ellipses = self.plot.plot(pen=pen(p.text_faint, 1.0, 0.8), connect="finite")
        self._tracks = pg.ScatterPlotItem(size=9, symbol="s", pxMode=True)
        self.plot.addItem(self._tracks)
        self._track_styles = {
            "confirmed": (pg.mkBrush(qcolor(p.text, 0.9)), pen(p.text, 1.0)),
            "coasting": (pg.mkBrush(qcolor(p.accent, 0.15)), pen(p.accent, 1.2)),
            "tentative": (pg.mkBrush(qcolor(p.text, 0.0)), pen(p.text_muted, 1.0)),
        }

        self._routes = self.plot.plot(
            pen=pen(p.text_faint, 1.0, 0.9, style=Qt.PenStyle.DashLine), connect="finite"
        )
        self._route_points = pg.ScatterPlotItem(size=7, symbol="+", pen=pen(p.text_muted, 1.0), brush=None)
        self.plot.addItem(self._route_points)
        self._truth_leaders = self.plot.plot(pen=pen(p.text_faint, 1.0, 0.9), connect="finite")
        self._truth = pg.ScatterPlotItem(size=9, pxMode=True)
        self.plot.addItem(self._truth)
        self._truth_pens: Dict[Tuple[str, bool], object] = {}
        self._handle = pg.ScatterPlotItem(
            size=8, symbol="o", pen=pen(p.accent, 1.2), brush=pg.mkBrush(qcolor(p.accent, 0.35))
        )
        self.plot.addItem(self._handle)
        self._selection = pg.ScatterPlotItem(size=22, symbol="o", pen=pen(p.accent, 1.5), brush=None)
        self.plot.addItem(self._selection)
        self._track_selection = pg.ScatterPlotItem(size=20, symbol="s", pen=pen(p.accent, 1.5), brush=None)
        self.plot.addItem(self._track_selection)

        # Network layer
        self._net_cover = self.plot.plot(
            pen=pen(p.friend, 1.0, 0.35, style=Qt.PenStyle.DotLine), connect="finite"
        )
        self._net_bearings = self.plot.plot(
            pen=pen(p.hostile, 1.0, 0.55, style=Qt.PenStyle.DashLine), connect="finite"
        )
        self._net_radars = pg.ScatterPlotItem(size=11, symbol="t1", pen=pen(p.friend, 1.4), brush=None)
        self.plot.addItem(self._net_radars)
        self._net_tracks = pg.ScatterPlotItem(size=5, symbol="s", pen=None, brush=pg.mkBrush(qcolor(p.friend, 0.6)))
        self.plot.addItem(self._net_tracks)
        self._fused = pg.ScatterPlotItem(size=15, symbol="d", pen=pen(p.friend, 1.5), brush=None)
        self.plot.addItem(self._fused)
        self._fix_ellipses = self.plot.plot(pen=pen(p.hostile, 1.2, 0.9), connect="finite")
        self._fixes = pg.ScatterPlotItem(size=13, symbol="+", pen=pen(p.hostile, 1.6), brush=None)
        self.plot.addItem(self._fixes)
        self._ghosts = pg.ScatterPlotItem(size=11, symbol="+", pen=pen(p.hostile, 1.0, 0.45), brush=None)
        self.plot.addItem(self._ghosts)

        self._guides = self.plot.plot(pen=pen(p.text_faint, 1.0, 0.8), connect="finite")
        self._measure_line = self.plot.plot(
            pen=pen(p.accent, 1.2, style=Qt.PenStyle.DashLine), symbol="+", symbolSize=9,
            symbolPen=pen(p.accent, 1.2), symbolBrush=None,
        )
        self._measure_label = self.label("", p.accent, 10)
        self._measure_label.setAnchor((0.5, 1.3))

        self._range_labels: List[pg.TextItem] = []
        self._bearing_labels: List[pg.TextItem] = []
        for bearing in range(0, 360, 30):
            item = self.label(f"{bearing:03d}")
            item.setAnchor((0.5, 0.5))
            self._bearing_labels.append(item)
        # Labels of objects: key -> item, and the position each was last given.
        self._labels: Dict[tuple, pg.TextItem] = {}
        self._label_place: Dict[tuple, int] = {}
        self._labels_placed = 0.0

        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.scene().sigMouseMoved.connect(self._on_move)
        self._last_frame: Optional[FrameState] = None
        self._apply_view()

    # ------------------------------------------------------- scale and view

    def step_range(self, direction: int) -> None:
        """Next smaller (+1) or larger (-1) range scale."""
        presets = RANGE_PRESETS_KM
        index = min(range(len(presets)), key=lambda i: abs(presets[i] - self.max_range_km))
        index = max(0, min(len(presets) - 1, index - direction))
        self.set_max_range(presets[index])

    def set_max_range(self, km: float) -> None:
        """Set the range scale and show all of it, centred on the radar."""
        changed = float(km) != self.max_range_km
        self.max_range_km = float(km)
        self.reset_view()
        if changed:
            self.range_scale_changed.emit(self.max_range_km)

    def reset_view(self) -> None:
        self._centre = None
        self._span_km = self.max_range_km * VIEW_MARGIN
        self._apply_view()

    def fit_to(self, frame: FrameState) -> None:
        """Pick the smallest range scale that shows every object."""
        if not frame.targets:
            self.reset_view()
            return
        reach = max(t.range_m for t in frame.targets) / 1000.0 * 1.1
        self.set_max_range(next((r for r in RANGE_PRESETS_KM if r >= reach), RANGE_PRESETS_KM[-1]))

    def on_wheel(self, direction: int, scene_pos=None) -> None:
        """Zoom by a quarter about the point under the cursor."""
        cx, cy = self._centre if self._centre is not None else self._radar_xy
        px, py = cx, cy
        if scene_pos is not None:
            point = self.view_box.mapSceneToView(scene_pos)
            px, py = point.x(), point.y()
        limit = max(self.max_range_km, RANGE_PRESETS_KM[-1]) * VIEW_MARGIN
        span = float(np.clip(self._span_km * 1.25 ** (-direction), MIN_SPAN_KM, limit))
        ratio = span / self._span_km
        self._span_km = span
        self._centre = (px + (cx - px) * ratio, py + (cy - py) * ratio)
        self._apply_view()

    def _apply_view(self) -> None:
        cx, cy = self._centre if self._centre is not None else self._radar_xy
        span = self._span_km
        self.view_box.setRange(xRange=(cx - span, cx + span), yRange=(cy - span, cy + span), padding=0)
        # A 250 m/s object's leader is at most an eighth of the picture.
        longest = 0.25 * span * 1000.0 / 250.0
        self._leader_s = max((t for t in LEADER_TIMES_S if t <= longest), default=LEADER_TIMES_S[0])
        self._rebuild_grid()
        self._labels_placed = 0.0

    def _rebuild_grid(self) -> None:
        rx, ry = self._radar_xy
        r_max = self.max_range_km
        cx, cy = self._centre if self._centre is not None else self._radar_xy
        span = self._span_km
        offset = float(np.hypot(cx - rx, cy - ry))
        step = nice_step(min(span, r_max), 4)
        # Only the rings that cross the picture are drawn.
        reach = span * 1.6
        first = max(step, np.floor(max(offset - reach, 0.0) / step) * step)
        last = min(r_max, offset + reach)
        theta = np.linspace(0.0, 2 * np.pi, 181)
        minor, major = [], []
        rings: List[float] = []
        ring = first
        while ring <= last + 1e-9:
            rings.append(ring)
            target = major if abs(ring - r_max) < 1e-6 or round(ring / step) % 2 == 0 else minor
            target.append(np.column_stack([rx + ring * np.sin(theta), ry + ring * np.cos(theta)]))
            target.append(np.array([[np.nan, np.nan]]))
            ring += step
        outer = np.column_stack([rx + r_max * np.sin(theta), ry + r_max * np.cos(theta)])
        major.extend([outer, np.array([[np.nan, np.nan]])])
        for bearing in range(0, 360, 30):
            b = np.radians(bearing)
            spoke = np.array([[rx, ry], [rx + r_max * np.sin(b), ry + r_max * np.cos(b)], [np.nan, np.nan]])
            (major if bearing % 90 == 0 else minor).append(spoke)
        for bearing in range(0, 360, 5):
            b = np.radians(bearing)
            inner = r_max * (0.975 if bearing % 10 else 0.96)
            minor.append(
                np.array(
                    [
                        [rx + inner * np.sin(b), ry + inner * np.cos(b)],
                        [rx + r_max * np.sin(b), ry + r_max * np.cos(b)],
                        [np.nan, np.nan],
                    ]
                )
            )
        minor_xy = np.vstack(minor) if minor else np.empty((0, 2))
        major_xy = np.vstack(major)
        self._grid.setData(minor_xy[:, 0], minor_xy[:, 1])
        self._grid_major.setData(major_xy[:, 0], major_xy[:, 1])

        for item, bearing in zip(self._bearing_labels, range(0, 360, 30)):
            b = np.radians(bearing)
            item.setPos(rx + 1.06 * r_max * np.sin(b), ry + 1.06 * r_max * np.cos(b))
        for item in self._range_labels:
            self.plot.removeItem(item)
        self._range_labels = []
        # Ring labels run out from the radar between two spokes; when the
        # picture has been moved off the radar, along the line to its centre.
        b = np.radians(15.0)
        if offset > 0.3 * span:
            b = np.arctan2(cx - rx, cy - ry) + np.radians(4.0)
        for ring in rings:
            text = f"{ring:g} km" if abs(ring - r_max) < 1e-6 or ring == rings[-1] else f"{ring:g}"
            item = self.label(text, size=9)
            item.setAnchor((-0.1, 0.5))
            item.setPos(rx + ring * np.sin(b), ry + ring * np.cos(b))
            self._range_labels.append(item)

    # ------------------------------------------------------------- pictures

    def reset(self) -> None:
        super().reset()
        self._plots.clear()
        for item in self._labels.values():
            self.plot.removeItem(item)
        self._labels.clear()
        self._label_place.clear()
        self._hover_target = self._hover_track = None
        self._measure = []
        self._last_frame = None

    def ingest(self, frame: FrameState) -> None:
        for plot in frame.plots:
            mx, my = _xy_km(plot.position)
            kind = 1 if plot.target_id in (FALSE_ALARM_ID, CLUTTER_PLOT_ID) else 0
            self._plots.append((mx, my, plot.time, kind))

    def render(self, frame: FrameState, extrapolate_s: float) -> None:
        radar = frame.radar
        radar_xy = _xy_km(radar.position)
        if radar_xy != self._radar_xy:
            self._radar_xy = radar_xy
            self._apply_view()
        rx, ry = radar_xy
        r_max = self.max_range_km
        revisit = 60.0 / radar.scan_rate_rpm if radar.scan_type == "circular" and radar.scan_rate_rpm > 0 else 4.0
        self._persistence_s = max(revisit, 2.0)
        self._last_frame = frame

        # Sector limits
        if radar.scan_type == "sector":
            lo, hi = radar.sector
            xs = [rx, rx + r_max * np.sin(lo), np.nan, rx, rx + r_max * np.sin(hi)]
            ys = [ry, ry + r_max * np.cos(lo), np.nan, ry, ry + r_max * np.cos(hi)]
            self._sector.setData(xs, ys)
        else:
            self._sector.setData([], [])

        # Sweep and afterglow
        azimuth = radar.antenna_azimuth
        if radar.scan_type == "circular":
            azimuth += radar.scan_rate_rpm * 2 * np.pi / 60.0 * extrapolate_s
        self._sweep.setData([rx, rx + r_max * np.sin(azimuth)], [ry, ry + r_max * np.cos(azimuth)])
        self._update_afterglow(radar, azimuth, rx, ry, r_max)

        # Jamming strobes along the bearing of active noise jammers
        strobe = QPainterPath()
        for target in frame.targets:
            if target.jammer_active and target.jammer_loss_db > 3.0 and "noise" in target.ecm_type:
                half = radar.beamwidth_az * (1.5 if "barrage" in target.ecm_type else 0.8)
                polygon = QPolygonF(
                    [
                        QPointF(rx, ry),
                        QPointF(rx + r_max * np.sin(target.azimuth - half), ry + r_max * np.cos(target.azimuth - half)),
                        QPointF(rx + r_max * np.sin(target.azimuth + half), ry + r_max * np.cos(target.azimuth + half)),
                    ]
                )
                strobe.addPolygon(polygon)
                strobe.closeSubpath()
        self._strobes.setPath(strobe)

        # Plots fade with age over one revisit period. With the ground truth
        # on, those that noise or clutter made are shown in another colour.
        now = frame.time + extrapolate_s
        while self._plots and now - self._plots[0][2] > self._persistence_s:
            self._plots.popleft()
        if self._plots:
            data = np.array(self._plots)
            age = np.clip((now - data[:, 2]) / self._persistence_s, 0.0, 0.999)
            levels = (PLOT_FADE_LEVELS - 1 - (age * PLOT_FADE_LEVELS).astype(int)).clip(0)
            false = data[:, 3] > 0 if self.show_truth else np.zeros(len(data), dtype=bool)
            brushes = [
                self._false_brushes[level] if is_false else self._plot_brushes[level]
                for level, is_false in zip(levels, false)
            ]
            self._plot_items.setData(data[:, 0], data[:, 1], brush=brushes)
        else:
            self._plot_items.setData([], [])

        self._false.setData(
            [ft.position[0] / 1000 + ft.velocity[0] / 1000 * extrapolate_s for ft in frame.false_targets],
            [ft.position[1] / 1000 + ft.velocity[1] / 1000 * extrapolate_s for ft in frame.false_targets],
        )
        labels: List[Tuple[tuple, float, float, str, str]] = []
        self._render_tracks(frame, extrapolate_s, labels)
        self._render_truth(frame, extrapolate_s, labels)
        self._render_network(frame, extrapolate_s, labels)
        self._render_labels(labels)
        self._render_measure(frame, extrapolate_s)
        self._update_readout(frame)

    def _render_network(self, frame: FrameState, dt: float, labels) -> None:
        p = scope_palette()
        network = frame.network
        cover_x, cover_y, line_x, line_y = [], [], [], []
        radar_x, radar_y, track_x, track_y = [], [], [], []
        fused_x, fused_y, fix_x, fix_y, ghost_x, ghost_y, ell_x, ell_y = [], [], [], [], [], [], [], []
        circle = np.linspace(0.0, 2.0 * np.pi, 73)
        if network is not None:
            for other in network.others:
                ox, oy = _xy_km(other.position)
                radar_x.append(ox)
                radar_y.append(oy)
                reach = other.range_m / 1000.0
                cover_x += list(ox + reach * np.sin(circle)) + [np.nan]
                cover_y += list(oy + reach * np.cos(circle)) + [np.nan]
                labels.append((("radar", other.index), ox, oy, other.name, p.friend))
                for bearing in other.strobes:
                    line_x += [ox, ox + reach * np.sin(bearing), np.nan]
                    line_y += [oy, oy + reach * np.cos(bearing), np.nan]
                for x_m, y_m in other.tracks:
                    track_x.append(x_m / 1000.0)
                    track_y.append(y_m / 1000.0)
            for fused in network.fused_tracks:
                if len(set(fused.sources)) < 2:
                    continue  # seen by one site: its own symbol says so
                x = (fused.position[0] + fused.velocity[0] * dt) / 1000.0
                y = (fused.position[1] + fused.velocity[1] * dt) / 1000.0
                fused_x.append(x)
                fused_y.append(y)
                labels.append((("fused", fused.fused_id), x, y, f"F{fused.fused_id}", p.friend))
            for fix in network.jammer_fixes:
                x, y = fix.position[0] / 1000.0, fix.position[1] / 1000.0
                if fix.ambiguous:
                    ghost_x.append(x)
                    ghost_y.append(y)
                    continue
                fix_x.append(x)
                fix_y.append(y)
                labels.append((("fix", fix.fix_id), x, y, f"J{fix.fix_id}", p.hostile))
                covariance = np.array(fix.covariance)
                if np.all(np.isfinite(covariance)) and covariance[0][0] > 0.0:
                    values, vectors = np.linalg.eigh(covariance)
                    radii = 2.0 * np.sqrt(np.clip(values, 0.0, None)) / 1000.0  # 2-sigma
                    points = vectors @ np.vstack([radii[0] * np.cos(circle), radii[1] * np.sin(circle)])
                    ell_x += list(x + points[0]) + [np.nan]
                    ell_y += list(y + points[1]) + [np.nan]
        self._net_cover.setData(cover_x, cover_y)
        self._net_bearings.setData(line_x, line_y)
        self._net_radars.setData(radar_x, radar_y)
        self._net_tracks.setData(track_x, track_y)
        self._fused.setData(fused_x, fused_y)
        self._fixes.setData(fix_x, fix_y)
        self._ghosts.setData(ghost_x, ghost_y)
        self._fix_ellipses.setData(ell_x, ell_y)

    def _update_afterglow(self, radar, azimuth, rx, ry, r_max) -> None:
        path = QPainterPath()
        if self.afterglow and radar.scan_type != "stare":
            if radar.scan_type == "circular":
                trail = np.radians(18.0)
                angles = np.linspace(azimuth - trail, azimuth, 10)
            else:
                trail = radar.beamwidth_az * 3
                angles = np.linspace(azimuth - trail, azimuth + trail, 10)
            points = [QPointF(rx, ry)] + [
                QPointF(rx + r_max * np.sin(a), ry + r_max * np.cos(a)) for a in angles
            ]
            path.addPolygon(QPolygonF(points))
            path.closeSubpath()
        elif radar.scan_type == "stare":
            half = radar.beamwidth_az / 2
            points = [QPointF(rx, ry)] + [
                QPointF(rx + r_max * np.sin(a), ry + r_max * np.cos(a))
                for a in (azimuth - half, azimuth + half)
            ]
            path.addPolygon(QPolygonF(points))
            path.closeSubpath()
        self._glow.setPath(path)

    def _render_tracks(self, frame: FrameState, dt: float, labels) -> None:
        p = scope_palette()
        xs, ys, brushes, pens = [], [], [], []
        leader_x, leader_y, hist_x, hist_y, ell_x, ell_y = [], [], [], [], [], []
        selected = None
        circle = np.linspace(0, 2 * np.pi, 33)
        leader = self._leader_s / 1000.0
        for track in frame.tracks:
            x = (track.position[0] + track.velocity[0] * dt) / 1000
            y = (track.position[1] + track.velocity[1] * dt) / 1000
            xs.append(x)
            ys.append(y)
            brush, outline = self._track_styles.get(track.status, self._track_styles["tentative"])
            brushes.append(brush)
            pens.append(outline)
            if track.status != "tentative":  # no reliable velocity yet
                leader_x += [x, x + track.velocity[0] * leader, np.nan]
                leader_y += [y, y + track.velocity[1] * leader, np.nan]
            for hx, hy in track.history[:-1]:
                hist_x.append(hx / 1000)
                hist_y.append(hy / 1000)
            if self.show_ellipses and track.status != "tentative":
                cov = np.array(track.covariance)
                values, vectors = np.linalg.eigh(cov)
                radii = 2.0 * np.sqrt(np.clip(values, 0, None)) / 1000  # 2-sigma
                points = vectors @ np.vstack([radii[0] * np.cos(circle), radii[1] * np.sin(circle)])
                ell_x += list(x + points[0]) + [np.nan]
                ell_y += list(y + points[1]) + [np.nan]
            if track.track_id == self.selected_track_id:
                selected = (x, y)
            # A track is named only when it is selected or pointed at.
            if track.track_id in (self.selected_track_id, self._hover_track):
                colour = p.accent if track.track_id == self.selected_track_id else p.text_muted
                labels.insert(0, (("track", track.track_id), x, y, f"T{track.track_id}", colour))
        self._tracks.setData(xs, ys, brush=brushes, pen=pens)
        self._track_leaders.setData(leader_x, leader_y)
        self._track_history.setData(hist_x, hist_y)
        self._track_ellipses.setData(ell_x, ell_y)
        self._track_selection.setData([selected[0]] if selected else [], [selected[1]] if selected else [])

    def _truth_pen(self, colour: str, masked: bool):
        key = (colour, masked)
        if key not in self._truth_pens:
            self._truth_pens[key] = pen(colour, 1.4, 0.45 if masked else 1.0)
        return self._truth_pens[key]

    def _render_truth(self, frame: FrameState, dt: float, labels) -> None:
        p = scope_palette()
        xs, ys, symbols, pens, leader_x, leader_y = [], [], [], [], [], []
        route_x, route_y, point_x, point_y = [], [], [], []
        selected = None
        handle = None
        show_names = len(frame.targets) <= MAX_NAMES
        leader = self._leader_s / 1000.0
        for target in frame.targets:
            x = (target.position[0] + target.velocity[0] * dt) / 1000
            y = (target.position[1] + target.velocity[1] * dt) / 1000
            chosen = target.target_id == self.selected_id
            if chosen:
                selected = (x, y)
            if not self.show_truth and not self.editing:
                continue
            colour = affiliation_colour(p, target.affiliation, target.target_type)
            xs.append(x)
            ys.append(y)
            symbols.append("x" if target.target_type in ("chaff", "decoy") else SYMBOLS.get(target.affiliation, "p"))
            pens.append(self._truth_pen(colour, target.masked))
            if target.speed > 1.0:
                tip = (x + target.velocity[0] * leader, y + target.velocity[1] * leader)
                leader_x += [x, tip[0], np.nan]
                leader_y += [y, tip[1], np.nan]
                if chosen and self.editing:
                    handle = tip
            if target.waypoints:
                route_x += [x] + [w[0] / 1000 for w in target.waypoints] + [np.nan]
                route_y += [y] + [w[1] / 1000 for w in target.waypoints] + [np.nan]
                point_x += [w[0] / 1000 for w in target.waypoints]
                point_y += [w[1] / 1000 for w in target.waypoints]
            if show_names or chosen or target.target_id == self._hover_target:
                entry = (("target", target.target_id), x, y, target.name, colour)
                if chosen:
                    labels.insert(0, entry)
                else:
                    labels.append(entry)
        self._truth.setData(xs, ys, symbol=symbols, pen=pens, brush=None)
        self._truth_leaders.setData(leader_x, leader_y)
        self._routes.setData(route_x, route_y)
        self._route_points.setData(point_x, point_y)
        self._selection.setData([selected[0]] if selected else [], [selected[1]] if selected else [])
        self._handle.setData([handle[0]] if handle else [], [handle[1]] if handle else [])

    # --------------------------------------------------------------- labels

    def _to_px(self, x: float, y: float) -> Tuple[float, float]:
        point = self.view_box.mapViewToScene(QPointF(x, y))
        return point.x(), point.y()

    def _render_labels(self, labels) -> None:
        """
        Put each label beside its symbol where it covers nothing. The choice
        of side is made a few times a second; in between the labels keep
        their side and follow their symbols.
        """
        wanted = {entry[0] for entry in labels}
        for key in [k for k in self._labels if k not in wanted]:
            self.plot.removeItem(self._labels.pop(key))
            self._label_place.pop(key, None)
        anchors, sizes = [], []
        for key, x, y, text, colour in labels:
            item = self._labels.get(key)
            if item is None:
                item = self.label(text, colour, 9)
                item.setAnchor((0.0, 0.0))
                self._labels[key] = item
                self._labels_placed = 0.0
            elif item.toPlainText() != text:
                item.setText(text, color=colour)
            anchors.append(self._to_px(x, y))
            rect = item.boundingRect()
            sizes.append((rect.width(), rect.height()))
        now = time.perf_counter()
        if now - self._labels_placed >= LABEL_PERIOD_S:
            self._labels_placed = now
            box = self.plot.sceneRect()
            placed = place_labels(
                anchors,
                sizes,
                previous=[self._label_place.get(entry[0]) for entry in labels],
                gap=7.0,
                bounds=(box.left(), box.top(), box.right(), box.bottom()),
            )
            for entry, (_, position) in zip(labels, placed):
                self._label_place[entry[0]] = position
        guide_x, guide_y = [], []
        for entry, anchor, size in zip(labels, anchors, sizes):
            rect = label_rect(anchor, size, self._label_place.get(entry[0], 0), 7.0)
            corner = self.view_box.mapSceneToView(QPointF(rect[0], rect[1]))
            self._labels[entry[0]].setPos(corner.x(), corner.y())
            line = guide_line(anchor, rect)
            if line is not None:
                a = self.view_box.mapSceneToView(QPointF(line[0], line[1]))
                b = self.view_box.mapSceneToView(QPointF(line[2], line[3]))
                guide_x += [a.x(), b.x(), np.nan]
                guide_y += [a.y(), b.y(), np.nan]
        self._guides.setData(guide_x, guide_y)

    # ---------------------------------------------------------- measurement

    def clear_measurement(self) -> None:
        self._measure = []
        self._measure_line.setData([], [])
        self._measure_label.setText("")

    def _measure_point(self, point: dict, frame: FrameState, dt: float):
        """Present position [km] and speed [m/s] of an end of the measuring line."""
        if point["kind"] == "target":
            target = frame.target(point["id"])
            if target is not None:
                return (
                    (target.position[0] + target.velocity[0] * dt) / 1000,
                    (target.position[1] + target.velocity[1] * dt) / 1000,
                    target.speed,
                )
        elif point["kind"] == "track":
            track = next((t for t in frame.tracks if t.track_id == point["id"]), None)
            if track is not None:
                return (
                    (track.position[0] + track.velocity[0] * dt) / 1000,
                    (track.position[1] + track.velocity[1] * dt) / 1000,
                    track.speed,
                )
        return point["x"], point["y"], 0.0

    def measurement(self, frame: Optional[FrameState] = None, dt: float = 0.0):
        """
        The measuring line as (distance km, bearing deg, seconds or None), or
        None while it has no second end. The time is what the object at the
        first end would need to cover the distance at its present speed.
        """
        frame = frame or self._last_frame
        if frame is None or not self._measure:
            return None
        ax, ay, speed = self._measure_point(self._measure[0], frame, dt)
        if len(self._measure) > 1:
            bx, by, _ = self._measure_point(self._measure[1], frame, dt)
        elif self._cursor is not None:
            bx, by = self._cursor
        else:
            return None
        distance = float(np.hypot(bx - ax, by - ay))
        bearing = float(np.degrees(np.arctan2(bx - ax, by - ay)) % 360.0)
        seconds = distance * 1000.0 / speed if speed > 1.0 else None
        return distance, bearing, seconds, (ax, ay, bx, by), speed

    def _render_measure(self, frame: FrameState, dt: float) -> None:
        result = self.measurement(frame, dt)
        if result is None:
            if not self._measure:
                self._measure_line.setData([], [])
                self._measure_label.setText("")
            return
        distance, bearing, seconds, (ax, ay, bx, by), speed = result
        self._measure_line.setData([ax, bx], [ay, by])
        text = f"{distance:.2f} km · {bearing:05.1f}°"
        if seconds is not None:
            minutes, rest = divmod(int(round(seconds)), 60)
            text += " · " + tr("{time} at {speed} m/s").format(time=f"{minutes}:{rest:02d}", speed=f"{speed:.0f}")
        self._measure_label.setText(text)
        # Beside the middle of the line, on the side the line leans away from.
        rising = (bx - ax) * (by - ay) > 0.0
        self._measure_label.setAnchor((1.03, 1.1) if rising else (-0.03, 1.1))
        self._measure_label.setPos((ax + bx) / 2.0, (ay + by) / 2.0)

    # ---------------------------------------------------------- interaction

    def set_interaction(self, mode: str) -> None:
        self.interaction = mode
        cross = mode in ("place", "route", "measure")
        self.setCursor(Qt.CursorShape.CrossCursor if cross else Qt.CursorShape.ArrowCursor)
        self.set_hint(
            {
                "place": tr("Click to place an object · Esc to cancel"),
                "route": tr("Click to add waypoints for the selected object · Esc to finish"),
                "measure": tr("Click two points to measure · right-click clears · Esc to finish"),
            }.get(mode, "")
        )

    def cancel(self) -> bool:
        """Esc: leave the current mode or drop the measurement. True if there was something."""
        if self.interaction != "select":
            self.set_interaction("select")
            return True
        if self._measure:
            self.clear_measurement()
            return True
        return False

    def _nearest(self, x_km: float, y_km: float):
        """The object or track within reach of the pointer: (kind, id) or None."""
        frame = self._last_frame
        if frame is None:
            return None
        reach = PICK_RADIUS_PX * self.view_box.viewPixelSize()[0]
        best, best_d = None, reach
        if self.show_truth or self.editing:
            for target in frame.targets:
                d = np.hypot(target.position[0] / 1000 - x_km, target.position[1] / 1000 - y_km)
                if d < best_d:
                    best, best_d = ("target", target.target_id), d
        if not self.editing:
            for track in frame.tracks:
                # A track under a truth symbol loses to it only when clearly farther.
                d = np.hypot(track.position[0] / 1000 - x_km, track.position[1] / 1000 - y_km)
                if d < best_d - (0.0 if best is None else 0.25 * reach):
                    best, best_d = ("track", track.track_id), d
        return best

    def _on_move(self, scene_pos) -> None:
        if not self.plot.sceneBoundingRect().contains(scene_pos):
            self._cursor = None
            self._hover_target = self._hover_track = None
            return
        point = self.view_box.mapSceneToView(scene_pos)
        self._cursor = (point.x(), point.y())
        near = self._nearest(point.x(), point.y())
        self._hover_target = near[1] if near and near[0] == "target" else None
        self._hover_track = near[1] if near and near[0] == "track" else None

    def _update_readout(self, frame: FrameState) -> None:
        parts = []
        if self._cursor is not None:
            dx, dy = self._cursor[0] - self._radar_xy[0], self._cursor[1] - self._radar_xy[1]
            parts.append(f"RNG {np.hypot(dx, dy):6.1f} km  BRG {np.degrees(np.arctan2(dx, dy)) % 360:05.1f}°")
        parts.append(tr("vectors {seconds} s").format(seconds=f"{self._leader_s:g}"))
        if self._hover_target is not None:
            target = frame.target(self._hover_target)
            if target is not None:
                parts.append(f"{target.name}  {target.altitude:.0f} m  {target.speed:.0f} m/s")
        elif self._hover_track is not None:
            track = next((t for t in frame.tracks if t.track_id == self._hover_track), None)
            if track is not None:
                parts.append(f"T{track.track_id}  {track.speed:.0f} m/s  {np.degrees(track.heading) % 360:03.0f}°")
        self.set_readout("   ".join(parts))

    def _on_click(self, event) -> None:
        point = self.view_box.mapSceneToView(event.scenePos())
        x_km, y_km = point.x(), point.y()
        if event.button() == Qt.MouseButton.RightButton:
            if self.interaction == "measure" or self._measure:
                self.clear_measurement()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.interaction == "place":
            self.point_picked.emit(x_km * 1000.0, y_km * 1000.0)
            return
        if self.interaction == "route":
            self.waypoint_picked.emit(x_km * 1000.0, y_km * 1000.0)
            return
        near = self._nearest(x_km, y_km)
        if self.interaction == "measure":
            if len(self._measure) >= 2:
                self._measure = []
            self._measure.append(
                {"x": x_km, "y": y_km, "kind": near[0] if near else None, "id": near[1] if near else None}
            )
            if len(self._measure) == 2:
                self.measured.emit()
            return
        if near is None:
            self.cleared.emit()
        elif near[0] == "target":
            self.target_clicked.emit(near[1])
        else:
            self.track_clicked.emit(near[1])

    def on_drag(self, event) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if event.isStart():
            self._drag = self._drag_kind(event.buttonDownScenePos())
            if self._drag[0] != "pan":
                self.drag_started.emit()
        if self._drag is None:
            return False
        kind, target_id = self._drag
        here = self.view_box.mapSceneToView(event.scenePos())
        if kind == "pan":
            before = self.view_box.mapSceneToView(event.lastScenePos())
            cx, cy = self._centre if self._centre is not None else self._radar_xy
            self._centre = (cx - (here.x() - before.x()), cy - (here.y() - before.y()))
            self._apply_view()
        elif kind == "move":
            self.object_moved.emit(target_id, here.x() * 1000.0, here.y() * 1000.0)
        else:
            target = self._last_frame.target(target_id) if self._last_frame else None
            if target is not None:
                self.velocity_dragged.emit(
                    target_id,
                    (here.x() * 1000.0 - target.position[0]) / self._leader_s,
                    (here.y() * 1000.0 - target.position[1]) / self._leader_s,
                )
        if event.isFinish():
            if kind == "move":
                self.drag_finished.emit(tr("Move object"))
            elif kind == "velocity":
                self.drag_finished.emit(tr("Set course and speed"))
            self._drag = None
        return True

    def _drag_kind(self, scene_pos) -> Tuple[str, int]:
        """What a drag that starts here does: pan, or in the editor move an object or its leader."""
        if not self.editing or self.interaction != "select" or self._last_frame is None:
            return ("pan", -1)
        point = self.view_box.mapSceneToView(scene_pos)
        reach = PICK_RADIUS_PX * self.view_box.viewPixelSize()[0]
        selected = self._last_frame.target(self.selected_id) if self.selected_id is not None else None
        if selected is not None and selected.speed > 1.0:
            tip_x = (selected.position[0] + selected.velocity[0] * self._leader_s) / 1000
            tip_y = (selected.position[1] + selected.velocity[1] * self._leader_s) / 1000
            if np.hypot(tip_x - point.x(), tip_y - point.y()) < reach:
                return ("velocity", selected.target_id)
        near = self._nearest(point.x(), point.y())
        if near is not None and near[0] == "target":
            if near[1] != self.selected_id:
                self.target_clicked.emit(near[1])
            return ("move", near[1])
        return ("pan", -1)
