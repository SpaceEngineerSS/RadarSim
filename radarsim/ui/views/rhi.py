"""
Range-height indicator along one azimuth.

Shows the terrain profile (with the 4/3-Earth bulge applied relative to the
radar), the horizontal through the antenna, the elevation beam, and the
objects and height-estimating tracks within a few beamwidths of the chosen
azimuth. The azimuth follows the selected object, or the antenna when
nothing is selected.
"""

from typing import Dict, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from radarsim.physics.constants import EARTH_RADIUS_EFFECTIVE
from radarsim.physics.geometry import wrap_to_pi
from radarsim.simulation.frame import FrameState

from ..i18n import tr
from ..theme import affiliation_colour, scope_palette
from .base import ScopeView, pen, qcolor
from .ppi import SYMBOLS

PROFILE_POINTS = 160
PROFILE_CACHE = 720  # terrain cuts kept, one per half degree of azimuth


class RHIView(ScopeView):
    title = "RHI"

    def __init__(self, parent=None):
        super().__init__(parent, axes=True)
        p = scope_palette()
        self.terrain = None
        self.max_range_km = 100.0
        self.plot.setLabel("bottom", tr("Ground range"), units="km")
        self.plot.setLabel("left", tr("Height"), units="km")
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self._ground = pg.PlotDataItem(pen=pen(p.text_faint, 1), fillLevel=-1.0,
                                       brush=pg.mkBrush(qcolor(p.raised, 1.0)))
        self.plot.addItem(self._ground)
        self._horizon = self.plot.plot(pen=pen(p.text_faint, 1, style=Qt.PenStyle.DashLine))
        self._beam = self.plot.plot(pen=pen(p.sweep, 1, 0.5), connect="finite")
        self._tracks = pg.ScatterPlotItem(size=8, symbol="s", brush=pg.mkBrush(qcolor(p.text, 0.85)), pen=pen(p.text))
        self.plot.addItem(self._tracks)
        self._targets = pg.ScatterPlotItem(size=9)
        self.plot.addItem(self._targets)
        self._names: Dict[int, pg.TextItem] = {}
        self._profiles: Dict[tuple, np.ndarray] = {}
        self._shown_key = None
        self._cursor = None
        self.plot.scene().sigMouseMoved.connect(self._on_move)

    def set_max_range(self, km: float) -> None:
        self.max_range_km = float(km)
        self._profiles.clear()
        self._shown_key = None

    def set_terrain(self, terrain) -> None:
        self.terrain = terrain
        self._profiles.clear()
        self._shown_key = None

    def reset(self) -> None:
        super().reset()
        self._shown_key = None

    def _on_move(self, scene_pos) -> None:
        if self.plot.sceneBoundingRect().contains(scene_pos):
            point = self.view_box.mapSceneToView(scene_pos)
            self._cursor = (point.x(), point.y())
        else:
            self._cursor = None

    def _profile(self, azimuth: float, origin: Tuple[float, float]) -> Tuple[tuple, np.ndarray]:
        """Ground height [m] along the azimuth, to the nearest half degree; cut once, then kept."""
        half_degrees = int(round(np.degrees(azimuth) * 2.0)) % 720
        key = (half_degrees, origin)
        heights = self._profiles.get(key)
        if heights is None:
            ground = np.linspace(0.0, self.max_range_km * 1000, PROFILE_POINTS)
            if self.terrain is None:
                heights = np.zeros_like(ground)
            else:
                cut = np.radians(half_degrees / 2.0)
                heights = np.array(
                    [
                        self.terrain.get_elevation(origin[0] + d * np.sin(cut), origin[1] + d * np.cos(cut))
                        for d in ground
                    ]
                )
            if len(self._profiles) >= PROFILE_CACHE:
                self._profiles.clear()
            self._profiles[key] = heights
        return key, heights

    def render(self, frame: FrameState, extrapolate_s: float) -> None:
        p = scope_palette()
        radar = frame.radar
        selected = frame.target(self.selected_id) if self.selected_id is not None else None
        azimuth = selected.azimuth if selected is not None else radar.antenna_azimuth
        r_max = self.max_range_km
        rx, ry, rz = radar.position

        key, heights = self._profile(azimuth, (rx, ry))
        if key != self._shown_key:
            self._shown_key = key
            ground = np.linspace(0.0, r_max * 1000, PROFILE_POINTS)
            bulge = ground**2 / (2 * EARTH_RADIUS_EFFECTIVE)
            self._ground.setData(ground / 1000, (heights - bulge) / 1000)
            # Heights are drawn relative to the radar's tangent plane, so a
            # horizontal ray stays at antenna height while the ground curves away.
            self._horizon.setData([0, r_max], [rz / 1000, rz / 1000])
            top = max(15.0, rz / 1000 + 2)
            self.view_box.setRange(xRange=(0, r_max), yRange=(-1.0, top), padding=0)

        half = radar.beamwidth_el / 2
        centre = selected.elevation if selected is not None else 0.0
        bx, by = [], []
        for el in (centre + half, centre - half):
            bx += [0, r_max, np.nan]
            by += [rz / 1000, rz / 1000 + r_max * np.tan(el), np.nan]
        self._beam.setData(bx, by)

        def drawn_height(height_m: float, ground_range_m: float) -> float:
            return (height_m - ground_range_m**2 / (2 * EARTH_RADIUS_EFFECTIVE)) / 1000

        xs, ys, symbols, pens = [], [], [], []
        names: Dict[int, tuple] = {}
        width = 3 * radar.beamwidth_az + np.radians(2)
        for target in frame.targets:
            chosen = target.target_id == self.selected_id
            if abs(wrap_to_pi(target.azimuth - azimuth)) > width and not chosen:
                continue
            ground_range = float(np.hypot(target.position[0] - rx, target.position[1] - ry))
            x, y = ground_range / 1000, drawn_height(target.altitude, ground_range)
            xs.append(x)
            ys.append(y)
            symbols.append(SYMBOLS.get(target.affiliation, "p"))
            colour = p.accent if chosen else affiliation_colour(p, target.affiliation, target.target_type)
            pens.append(pen(colour, 1.4, 0.5 if target.masked else 1.0))
            names[target.target_id] = (x, y, f"{target.name}  {target.altitude:.0f} m", colour)
        self._targets.setData(xs, ys, symbol=symbols, pen=pens, brush=None)
        for target_id in [k for k in self._names if k not in names]:
            self.plot.removeItem(self._names.pop(target_id))
        for target_id, (x, y, text, colour) in names.items():
            item = self._names.get(target_id)
            if item is None:
                item = self.label(text, colour, 9)
                item.setAnchor((-0.1, 1.2))
                self._names[target_id] = item
            elif item.toPlainText() != text:
                item.setText(text, color=colour)
            item.setPos(x, y)

        # Tracks whose filter estimates height, at the height it estimates.
        tx, ty = [], []
        for track in frame.tracks:
            if track.altitude is None:
                continue
            dx, dy = track.position[0] - rx, track.position[1] - ry
            if abs(wrap_to_pi(np.arctan2(dx, dy) - azimuth)) > width:
                continue
            ground_range = float(np.hypot(dx, dy))
            tx.append(ground_range / 1000)
            ty.append(drawn_height(track.altitude, ground_range))
        self._tracks.setData(tx, ty)

        self.set_hint(f"AZ {np.degrees(azimuth) % 360:05.1f}°")
        if self._cursor is not None and 0.0 <= self._cursor[0] <= r_max:
            ground_range = self._cursor[0] * 1000
            height = self._cursor[1] * 1000 + ground_range**2 / (2 * EARTH_RADIUS_EFFECTIVE)
            self.set_readout(f"RNG {self._cursor[0]:6.1f} km   ALT {height:7.0f} m")
        else:
            self.set_readout("")
