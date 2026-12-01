"""
Transport bar: play/pause, single step, restart, speed, the simulated time
with the scenario's progress, record with its running time, and the replay
scrubber.
"""

from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QSlider, QToolButton

from ..i18n import tr
from ..theme import SPACE, palette
from ..theme.icons import icon
from ..widgets import Segmented

SPEEDS = (0.5, 1.0, 2.0, 5.0, 10.0)


def clock_text(seconds: float) -> str:
    h, rem = divmod(int(max(seconds, 0.0)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _button(name: str, tip: str, checkable: bool = False) -> QToolButton:
    button = QToolButton()
    button.setIcon(icon(name, 18))
    button.setIconSize(QSize(18, 18))
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.setCheckable(checkable)
    button.setAutoRaise(True)
    return button


class TransportBar(QFrame):
    play_toggled = Signal()
    step_requested = Signal()
    restart_requested = Signal()
    speed_changed = Signal(float)
    record_toggled = Signal(bool)
    seek_requested = Signal(float)
    exit_replay = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")
        self.setProperty("rule", "top")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(SPACE.m, SPACE.xs, SPACE.m, SPACE.xs)
        layout.setSpacing(SPACE.xs)

        self.play = _button("pause", tr("Play / pause (Space)"))
        self.play.clicked.connect(self.play_toggled)
        self.step = _button("step", tr("Single step (.)"))
        self.step.clicked.connect(self.step_requested)
        self.restart = _button("reset", tr("Restart scenario (R)"))
        self.restart.clicked.connect(self.restart_requested)
        for widget in (self.play, self.step, self.restart):
            layout.addWidget(widget)

        layout.addSpacing(SPACE.m)
        self.speed = Segmented([(f"{s:g}×", s) for s in SPEEDS])
        self.speed.set_value(1.0)
        self.speed.selected.connect(lambda value: self.speed_changed.emit(float(value)))
        layout.addWidget(self.speed)

        layout.addSpacing(SPACE.m)
        self.clock = QLabel("T+00:00:00")
        self.clock.setProperty("role", "value")
        self.clock.setToolTip(tr("Simulated time, and the length of the scenario"))
        layout.addWidget(self.clock)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(120, 6)
        self.progress.setAccessibleName(tr("Scenario progress"))
        layout.addWidget(self.progress)

        layout.addSpacing(SPACE.m)
        self.scrub = QSlider(Qt.Orientation.Horizontal)
        self.scrub.setRange(0, 1000)
        self.scrub.setAccessibleName(tr("Position in the recording"))
        self.scrub.sliderMoved.connect(lambda v: self.seek_requested.emit(v / 1000.0 * self._duration))
        self.scrub.setVisible(False)
        layout.addWidget(self.scrub, 1)
        self._spacer_index = layout.count()
        layout.addStretch(1)

        self.replay_label = QLabel("")
        self.replay_label.setProperty("role", "value")
        self.replay_label.setVisible(False)
        layout.addWidget(self.replay_label)
        self.leave_replay = _button("close", tr("Leave replay"))
        self.leave_replay.clicked.connect(self.exit_replay)
        self.leave_replay.setVisible(False)
        layout.addWidget(self.leave_replay)

        self.record_label = QLabel("")
        self.record_label.setProperty("role", "value")
        self.record_label.setStyleSheet(f"color: {palette().error};")
        self.record_label.setVisible(False)
        layout.addWidget(self.record_label)
        self.record = _button("record", tr("Record the session (Ctrl+R)"), checkable=True)
        self.record.toggled.connect(self.record_toggled)
        layout.addWidget(self.record)
        self._duration = 1.0
        self._time = 0.0
        self._record_start: Optional[float] = None
        self._replaying = False

    def set_running(self, running: bool) -> None:
        self.play.setIcon(icon("pause" if running else "play", 18))
        self.step.setEnabled(not running)

    def set_time(self, seconds: float, scenario_duration_s: Optional[float]) -> None:
        """Simulated time now; the bar fills over the scenario's nominal length."""
        self._time = seconds
        text = f"T+{clock_text(seconds)}"
        has_length = bool(scenario_duration_s) and not self._replaying
        if has_length:
            text += f" / {clock_text(scenario_duration_s)}"
            self.progress.setValue(int(min(seconds / scenario_duration_s, 1.0) * 1000))
        self.progress.setVisible(has_length)
        if self.clock.text() != text:
            self.clock.setText(text)
        if self._record_start is not None:
            recorded = f"REC {clock_text(seconds - self._record_start)[3:]}"
            if self.record_label.text() != recorded:
                self.record_label.setText(recorded)

    def set_recording(self, recording: bool) -> None:
        self.record.blockSignals(True)
        self.record.setChecked(recording)
        self.record.blockSignals(False)
        self.record.setIcon(icon("record", 18, palette().error if recording else None))
        self._record_start = self._time if recording else None
        self.record_label.setText("REC 00:00" if recording else "")
        self.record_label.setVisible(recording)

    def set_replay(self, active: bool) -> None:
        self._replaying = active
        self.scrub.setVisible(active)
        self.replay_label.setVisible(active)
        self.leave_replay.setVisible(active)
        self.record.setVisible(not active)
        self.restart.setVisible(not active)
        self.step.setVisible(not active)
        if active:
            self.progress.setVisible(False)

    def set_replay_position(self, time_s: float, duration_s: float) -> None:
        self._duration = max(duration_s, 1e-6)
        if not self.scrub.isSliderDown():
            self.scrub.setValue(int(time_s / self._duration * 1000))
        self.replay_label.setText(f"{time_s:6.1f} / {duration_s:.1f} s")
