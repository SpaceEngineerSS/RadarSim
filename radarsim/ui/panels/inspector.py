"""
Inspector: live readout of the selected object or track; in the scenario
editor the selected object's properties and route can be changed.
"""

from typing import Optional

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget

from radarsim.simulation.frame import FrameState, TargetFrame

from ..i18n import tr
from ..theme import SPACE, palette
from ..widgets import ChoiceBox, NumberField, Section, ValueGrid, caption

READOUT = (
    "Range", "Azimuth", "Elevation", "Altitude", "Speed", "Heading",
    "Radial velocity", "RCS", "SNR (last look)", "Pd (last look)",
    "Clutter loss", "Jamming loss", "Status",
)
TRACK_READOUT = (
    "Status", "Range", "Bearing", "Speed", "Heading", "Altitude",
    "Position accuracy", "Quality", "Updates / misses", "Turning",
)


class Inspector(QWidget):
    edited = Signal(int, dict)  # target id, changed fields (SI units)
    delete_requested = Signal(int)
    route_mode_requested = Signal(bool)  # clicks on the PPI add waypoints

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.section = Section(tr("Selection"))
        layout.addWidget(self.section)
        self._empty = caption(tr("Select an object or a track on the scope or in the lists."))
        self._empty.setWordWrap(True)
        self.section.add_widget(self._empty)
        self._name = caption("", "title")
        self.section.add_widget(self._name)
        self._grid = ValueGrid([tr(text) for text in READOUT])
        self.section.add_widget(self._grid)
        self._track_grid = ValueGrid([tr(text) for text in TRACK_READOUT])
        self.section.add_widget(self._track_grid)
        self._editor = self._build_editor()
        self.section.add_widget(self._editor)
        self._target_id: Optional[int] = None
        self._track_id: Optional[int] = None
        self._editing = False
        self._show()

    def _build_editor(self) -> QWidget:
        box = QWidget()
        form = QVBoxLayout(box)
        form.setContentsMargins(0, SPACE.s, 0, 0)
        form.setSpacing(SPACE.s)
        self.edit_name = QLineEdit()
        self.edit_affiliation = ChoiceBox([(tr(a.capitalize()), a) for a in ("hostile", "friend", "neutral", "unknown")])
        self.edit_rcs = NumberField("m²", 1e-4, 1e5, 3)
        self.edit_swerling = ChoiceBox([(f"Swerling {i}", i) for i in range(5)])
        self.edit_altitude = NumberField("m", 0, 30000, 0, step=100)
        self.edit_speed = NumberField("m/s", 0, 3000, 0, step=10)
        self.edit_heading = NumberField("°", 0, 360, 0, step=5)
        self.edit_turn = NumberField("°/s", -30, 30, 1, step=0.5)
        self.edit_load = NumberField("g", 1.1, 12, 1, step=0.5)
        rows = [
            (tr("Name"), self.edit_name), (tr("Affiliation"), self.edit_affiliation),
            (tr("RCS"), self.edit_rcs), (tr("Fluctuation"), self.edit_swerling),
            (tr("Altitude"), self.edit_altitude), (tr("Speed"), self.edit_speed),
            (tr("Heading"), self.edit_heading), (tr("Turn rate"), self.edit_turn),
            (tr("Turns on the route"), self.edit_load),
        ]
        for label, widget in rows:
            widget.setAccessibleName(label)
            row = QHBoxLayout()
            row.addWidget(caption(label), 1)
            row.addWidget(widget, 1)
            form.addLayout(row)
        self._route_text = caption("")
        self._route_text.setWordWrap(True)
        form.addWidget(self._route_text)
        route = QHBoxLayout()
        self.route_button = QPushButton(tr("Add waypoints"))
        self.route_button.setCheckable(True)
        self.route_button.setToolTip(tr("Click on the PPI to add waypoints the object flies to in turn."))
        self.route_button.toggled.connect(self.route_mode_requested)
        route.addWidget(self.route_button)
        self.clear_route = QPushButton(tr("Clear route"))
        self.clear_route.setProperty("variant", "ghost")
        self.clear_route.clicked.connect(lambda: self._emit(waypoints=[]))
        route.addWidget(self.clear_route)
        form.addLayout(route)
        delete = QPushButton(tr("Delete object"))
        delete.setProperty("variant", "ghost")
        delete.clicked.connect(lambda: self._target_id is not None and self.delete_requested.emit(self._target_id))
        form.addWidget(delete)

        self.edit_name.editingFinished.connect(self._name_edited)
        self.edit_affiliation.chosen.connect(lambda v: self._emit(affiliation=v))
        self.edit_rcs.committed.connect(lambda v: self._emit(rcs_m2=v))
        self.edit_swerling.chosen.connect(lambda v: self._emit(swerling=v))
        self.edit_altitude.committed.connect(lambda v: self._emit(altitude_m=v))
        self.edit_speed.committed.connect(lambda v: self._emit(speed_mps=v))
        self.edit_heading.committed.connect(lambda v: self._emit(heading_deg=v))
        self.edit_turn.committed.connect(lambda v: self._emit(turn_rate_deg_s=v))
        self.edit_load.committed.connect(lambda v: self._emit(load_factor_g=v))
        return box

    def _name_edited(self) -> None:
        # Leaving the field without a change is not an edit (and not an undo entry).
        if self.edit_name.isModified():
            self.edit_name.setModified(False)
            self._emit(name=self.edit_name.text())

    def _emit(self, **fields) -> None:
        if self._target_id is not None:
            self.edited.emit(self._target_id, fields)

    def set_editing(self, editing: bool) -> None:
        self._editing = editing
        if not editing:
            self.route_button.setChecked(False)
        self._show()

    def _show(self) -> None:
        has_target = self._target_id is not None
        has_track = self._track_id is not None and not has_target
        self._empty.setVisible(not has_target and not has_track)
        self._name.setVisible(has_target or has_track)
        self._grid.setVisible(has_target and not self._editing)
        self._track_grid.setVisible(has_track)
        self._editor.setVisible(has_target and self._editing)

    def set_target(self, target_id: Optional[int]) -> None:
        if target_id != self._target_id:
            self.route_button.setChecked(False)
        self._target_id = target_id
        if target_id is not None:
            self._track_id = None
        self._grid.clear()
        self._show()

    def set_track(self, track_id: Optional[int]) -> None:
        self._track_id = track_id
        if track_id is not None:
            self._target_id = None
        self._track_grid.clear()
        self._show()

    def update_frame(self, frame: FrameState) -> None:
        if self._target_id is None:
            self._update_track(frame)
            return
        target = frame.target(self._target_id)
        if target is None:
            self.set_target(None)
            return
        self._name.setText(
            tr("{name} · {affiliation} {type}").format(
                name=target.name, affiliation=tr(target.affiliation), type=tr(target.target_type)
            )
        )
        if self._editing:
            self._fill_editor(target)
            return
        p = palette()
        g = self._grid
        g.set(tr("Range"), f"{target.range_m / 1000:8.2f} km")
        g.set(tr("Azimuth"), f"{np.degrees(target.azimuth) % 360:6.1f}°")
        g.set(tr("Elevation"), f"{np.degrees(target.elevation):6.2f}°")
        g.set(tr("Altitude"), f"{target.altitude:8.0f} m")
        g.set(tr("Speed"), f"{target.speed:6.0f} m/s")
        g.set(tr("Heading"), f"{np.degrees(target.heading) % 360:6.1f}°")
        g.set(tr("Radial velocity"), f"{target.radial_velocity:+7.1f} m/s")
        g.set(tr("RCS"), f"{target.rcs_m2:g} m²")
        snr = "–" if not np.isfinite(target.snr_db) or target.masked else f"{target.snr_db:6.1f} dB"
        g.set(tr("SNR (last look)"), snr)
        g.set(tr("Pd (last look)"), f"{target.pd:5.2f}", p.ok if target.pd >= 0.9 else None)
        g.set(tr("Clutter loss"), f"{target.clutter_loss_db:5.1f} dB")
        g.set(tr("Jamming loss"), f"{target.jammer_loss_db:5.1f} dB", p.error if target.jammer_loss_db > 10 else None)
        if target.masked:
            status, colour = tr("hidden by terrain"), p.text_faint
        elif not np.isfinite(target.last_look_time):
            status, colour = tr("not looked at yet"), p.text_faint
        else:
            ago = max(frame.time - target.last_look_time, 0.0)
            outcome = tr("detected") if target.last_look_detected else tr("missed")
            status = f"{outcome} · {ago:.0f} s"
            colour = None if target.last_look_detected else p.accent
        g.set(tr("Status"), status, colour)

    def _update_track(self, frame: FrameState) -> None:
        if self._track_id is None:
            return
        track = next((t for t in frame.tracks if t.track_id == self._track_id), None)
        if track is None:
            self._name.setText(tr("Track {track} is no longer held").format(track=self._track_id))
            self._track_grid.clear()
            return
        p = palette()
        self._name.setText(tr("Track {track}").format(track=track.track_id))
        dx = track.position[0] - frame.radar.position[0]
        dy = track.position[1] - frame.radar.position[1]
        g = self._track_grid
        g.set(tr("Status"), tr(track.status), p.accent if track.status == "coasting" else None)
        g.set(tr("Range"), f"{np.hypot(dx, dy) / 1000:8.2f} km")
        g.set(tr("Bearing"), f"{np.degrees(np.arctan2(dx, dy)) % 360:6.1f}°")
        g.set(tr("Speed"), f"{track.speed:6.0f} m/s")
        g.set(tr("Heading"), f"{np.degrees(track.heading) % 360:6.1f}°")
        if track.altitude is None:
            altitude = tr("not estimated")
        elif track.altitude_sigma is not None and np.isfinite(track.altitude_sigma):
            altitude = f"{track.altitude:7.0f} ± {track.altitude_sigma:.0f} m"
        else:
            altitude = f"{track.altitude:7.0f} m"
        g.set(tr("Altitude"), altitude)
        # Radius of the circle with the area of the 1-sigma ellipse.
        determinant = max(float(np.linalg.det(np.array(track.covariance))), 0.0)
        g.set(tr("Position accuracy"), f"{determinant ** 0.25:6.0f} m (1σ)")
        g.set(tr("Quality"), f"{track.quality:5.2f}")
        g.set(tr("Updates / misses"), f"{track.hits} / {track.misses}")
        turning = "–" if track.turn_probability is None else f"{100.0 * track.turn_probability:3.0f} %"
        g.set(tr("Turning"), turning)

    def _fill_editor(self, target: TargetFrame) -> None:
        if not self.edit_name.hasFocus():
            self.edit_name.setText(target.name)
        self.edit_affiliation.set_data_silent(target.affiliation)
        self.edit_swerling.set_data_silent(target.swerling_case)
        for field, value in (
            (self.edit_rcs, target.rcs_m2),
            (self.edit_altitude, target.altitude),
            (self.edit_speed, target.speed),
            (self.edit_heading, np.degrees(target.heading) % 360),
            (self.edit_turn, np.degrees(target.turn_rate)),
            (self.edit_load, target.load_factor_g),
        ):
            if not field.hasFocus():
                field.set_si(value)
        count = len(target.waypoints)
        self._route_text.setText(
            tr("Route: {count} waypoints").format(count=count) if count else tr("No route: flies straight or turns at the rate above.")
        )
        self.clear_route.setEnabled(count > 0)
        self.edit_turn.setEnabled(count == 0)
        self.edit_load.setEnabled(count > 0)
