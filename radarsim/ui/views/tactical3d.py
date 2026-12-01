"""
3D tactical view (OpenGL).

The scene is centred on the radar: terrain around it, the radar itself, the
axis of its beam, the objects with a line down to the ground, and the tracks
at the height their filter estimates (or at the antenna's height when it
estimates none). Heights are drawn five times larger than distances, or
nothing would rise off the ground at these ranges. A click picks the nearest
object.

Loaded only when the tab is first opened, and replaced by a short message if
OpenGL is not available on the machine, so the rest of the application never
depends on a GPU.
"""

from typing import Dict, Optional

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from radarsim.simulation.frame import FrameState

from ..i18n import tr
from ..theme import affiliation_colour, scope_palette
from ..theme.fonts import mono_font
from .base import PICK_RADIUS_PX

TERRAIN_GRID = 60  # vertices per side; small enough for integrated GPUs
HEIGHT_SCALE = 5.0
MAX_LABELS = 24


def _rgba(hex_colour: str, alpha: float = 1.0):
    c = hex_colour.lstrip("#")
    return tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4)) + (alpha,)


class _ClickFilter(QObject):
    """Tells a click from the drag that turns the camera."""

    def __init__(self, view: "Tactical3DView"):
        super().__init__(view)
        self._view = view
        self._press = None

    def eventFilter(self, _obj, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
        elif event.type() == QEvent.Type.MouseButtonRelease and self._press is not None:
            moved = event.position() - self._press
            self._press = None
            if abs(moved.x()) + abs(moved.y()) < 4:
                self._view.pick(event.position().x(), event.position().y())
        return False


class Tactical3DView(QWidget):
    title = "3D"

    target_clicked = Signal(int)
    track_clicked = Signal(int)
    cleared = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._gl = None
        self._failed = False
        self.terrain = None
        self.max_range_km = 100.0
        self.selected_id = None
        self.selected_track_id = None
        self._terrain_item = None
        self._terrain_key = None
        self._grid = None
        self._labels: Dict[int, object] = {}
        self._points = np.zeros((0, 3))
        self._point_ids: list = []
        self._origin = (0.0, 0.0)

    def _ensure_gl(self) -> bool:
        if self._gl is not None or self._failed:
            return self._gl is not None
        try:
            import pyqtgraph.opengl as gl

            p = scope_palette()
            view = gl.GLViewWidget()
            view.setBackgroundColor(p.scope_background)
            view.setCameraPosition(distance=self.max_range_km * 2.2, elevation=28, azimuth=-110)
            self._grid = gl.GLGridItem()
            self._grid.setColor(_rgba(p.scope_grid_major, 0.8))
            view.addItem(self._grid)
            self._targets = gl.GLScatterPlotItem(pxMode=True, size=8)
            view.addItem(self._targets)
            self._tracks = gl.GLScatterPlotItem(pxMode=True, size=6)
            view.addItem(self._tracks)
            self._radar = gl.GLScatterPlotItem(pxMode=True, size=11, color=_rgba(p.sweep))
            view.addItem(self._radar)
            self._drop_lines = gl.GLLinePlotItem(mode="lines", antialias=True)
            view.addItem(self._drop_lines)
            self._beam = gl.GLLinePlotItem(mode="lines", antialias=True, color=_rgba(p.sweep, 0.8), width=1.5)
            view.addItem(self._beam)
            self._gl_module = gl
            self._gl = view
            self._filter = _ClickFilter(self)
            view.installEventFilter(self._filter)
            self._layout.addWidget(view)
            note = QLabel(tr("Heights are drawn ×5"), view)
            note.setFont(mono_font(10))
            note.setStyleSheet(f"color: {p.scope_label}; background: transparent;")
            note.move(8, 8)
            note.adjustSize()
            note.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self._apply_range()
        except Exception:  # no OpenGL context / driver
            self._failed = True
            message = QLabel(tr("3D view needs OpenGL, which is not available on this machine."))
            message.setAlignment(Qt.AlignmentFlag.AlignCenter)
            message.setProperty("role", "caption")
            self._layout.addWidget(message)
        return self._gl is not None

    def set_terrain(self, terrain) -> None:
        self.terrain = terrain
        self._terrain_key = None

    def set_max_range(self, km: float) -> None:
        if float(km) != self.max_range_km:
            self.max_range_km = float(km)
            self._terrain_key = None
            if self._gl is not None:
                self._apply_range()

    def _apply_range(self) -> None:
        extent = self.max_range_km
        self._grid.setSize(extent * 2, extent * 2)
        self._grid.setSpacing(extent / 5, extent / 5)
        self._gl.setCameraPosition(distance=extent * 2.2)

    def set_selected(self, target_id) -> None:
        self.selected_id = target_id

    def set_selected_track(self, track_id) -> None:
        self.selected_track_id = track_id

    def ingest(self, frame: FrameState) -> None:
        """Plots are not drawn in this view."""

    def reset(self) -> None:
        self.selected_id = None
        self.selected_track_id = None

    def _build_terrain(self, origin) -> None:
        """Terrain within the range scale around the radar, in scene coordinates."""
        gl = self._gl_module
        if self._terrain_item is not None:
            self._gl.removeItem(self._terrain_item)
            self._terrain_item = None
        if self.terrain is None:
            return
        extent = self.max_range_km
        axis = np.linspace(-extent, extent, TERRAIN_GRID)
        heights = np.array(
            [
                [self.terrain.get_elevation(origin[0] + x * 1000, origin[1] + y * 1000) / 1000 for y in axis]
                for x in axis
            ]
        )
        colours = np.empty(heights.shape + (4,))
        top = max(heights.max(), 1e-3)
        shade = 0.18 + 0.35 * (heights / top)
        colours[..., 0], colours[..., 1], colours[..., 2], colours[..., 3] = shade, shade * 1.05, shade * 0.95, 1.0
        self._terrain_item = gl.GLSurfacePlotItem(
            x=axis, y=axis, z=heights * HEIGHT_SCALE, colors=colours, shader=None
        )
        self._gl.addItem(self._terrain_item)

    def _scene(self, x_m: float, y_m: float, z_m: float):
        """Scene coordinates [km] of an ENU point: radar-centred, heights stretched."""
        return (
            (x_m - self._origin[0]) / 1000,
            (y_m - self._origin[1]) / 1000,
            z_m / 1000 * HEIGHT_SCALE,
        )

    def render(self, frame: FrameState, extrapolate_s: float) -> None:
        if not self.isVisible() or not self._ensure_gl():
            return
        p = scope_palette()
        radar = frame.radar
        origin = (radar.position[0], radar.position[1])
        key = (origin, self.max_range_km, id(self.terrain))
        self._origin = origin
        if key != self._terrain_key:
            self._terrain_key = key
            self._build_terrain(origin)

        radar_point = self._scene(*radar.position)
        self._radar.setData(pos=np.array([radar_point]))
        azimuth = radar.antenna_azimuth
        if radar.scan_type == "circular":
            azimuth += radar.scan_rate_rpm * 2 * np.pi / 60.0 * extrapolate_s
        reach = self.max_range_km
        self._beam.setData(
            pos=np.array(
                [radar_point, (reach * np.sin(azimuth), reach * np.cos(azimuth), radar_point[2])]
            )
        )

        points, ids = [], []
        if frame.targets:
            positions = np.array(
                [
                    self._scene(*[t.position[i] + t.velocity[i] * extrapolate_s for i in range(3)])
                    for t in frame.targets
                ]
            )
            colours = np.array(
                [
                    _rgba(p.accent if t.target_id == self.selected_id else affiliation_colour(p, t.affiliation, t.target_type))
                    for t in frame.targets
                ]
            )
            self._targets.setData(pos=positions, color=colours, size=9)
            drops = np.repeat(positions, 2, axis=0)
            drops[1::2, 2] = 0.0
            self._drop_lines.setData(pos=drops, color=_rgba(p.text_faint, 0.6), width=1)
            points += list(positions)
            ids += [("target", t.target_id) for t in frame.targets]
        else:
            self._targets.setData(pos=np.zeros((0, 3)))
            self._drop_lines.setData(pos=np.zeros((0, 3)))
        if frame.tracks:
            tracks = np.array(
                [
                    self._scene(
                        t.position[0], t.position[1], t.altitude if t.altitude is not None else radar.position[2]
                    )
                    for t in frame.tracks
                ]
            )
            colours = np.array(
                [_rgba(p.accent if t.track_id == self.selected_track_id else p.text, 0.9) for t in frame.tracks]
            )
            self._tracks.setData(pos=tracks, color=colours)
            points += list(tracks)
            ids += [("track", t.track_id) for t in frame.tracks]
        else:
            self._tracks.setData(pos=np.zeros((0, 3)))
        self._points = np.array(points) if points else np.zeros((0, 3))
        self._point_ids = ids
        self._render_labels(frame, p)

    def _render_labels(self, frame: FrameState, p) -> None:
        """Names beside the objects (the selected one always, the rest while they are few)."""
        gl = self._gl_module
        if not hasattr(gl, "GLTextItem"):
            return
        wanted = {}
        few = len(frame.targets) <= MAX_LABELS
        for index, target in enumerate(frame.targets):
            if few or target.target_id == self.selected_id:
                wanted[target.target_id] = (self._points[index], target.name, target.target_id == self.selected_id)
        for target_id in [k for k in self._labels if k not in wanted]:
            self._gl.removeItem(self._labels.pop(target_id))
        for target_id, (position, name, chosen) in wanted.items():
            item = self._labels.get(target_id)
            if item is None:
                item = gl.GLTextItem(font=mono_font(9))
                self._gl.addItem(item)
                self._labels[target_id] = item
            item.setData(
                pos=np.asarray(position, dtype=float),
                text=name,
                color=tuple(int(255 * c) for c in _rgba(p.accent if chosen else p.text_muted)),
            )

    def _to_screen(self, points: np.ndarray) -> np.ndarray:
        """Pixel positions of scene points in the widget (nan behind the camera)."""
        view = self._gl
        matrix = view.projectionMatrix() * view.viewMatrix()
        m = np.array(matrix.data(), dtype=float).reshape(4, 4).T
        homogeneous = np.c_[points, np.ones(len(points))] @ m.T
        w = homogeneous[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndc = homogeneous[:, :2] / w[:, None]
        ndc[w <= 0.0] = np.nan
        return np.c_[(ndc[:, 0] + 1.0) / 2.0 * view.width(), (1.0 - ndc[:, 1]) / 2.0 * view.height()]

    def pick(self, x: float, y: float) -> None:
        """Select the object or track drawn nearest to the pixel (x, y)."""
        if self._gl is None or len(self._points) == 0:
            self.cleared.emit()
            return
        try:
            screen = self._to_screen(self._points)
        except Exception:  # an older pyqtgraph with another matrix interface
            return
        distance = np.hypot(screen[:, 0] - x, screen[:, 1] - y)
        distance[~np.isfinite(distance)] = np.inf
        best = int(np.argmin(distance))
        if distance[best] > PICK_RADIUS_PX:
            self.cleared.emit()
            return
        kind, identifier = self._point_ids[best]
        (self.target_clicked if kind == "target" else self.track_clicked).emit(identifier)
