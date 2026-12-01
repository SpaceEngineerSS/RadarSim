"""
RadarSim main window.

Layout: header strip (scenario, mode, radar on display), objects and tracks on
the left, scope tabs with their tools in the centre, inspector and settings on
the right, an analysis/event drawer and the transport bar at the bottom.

Rendering is decoupled from the simulation: frames arrive from the worker at
up to 30 Hz, the active view is redrawn by a display timer that extrapolates
motion between frames and lowers its own rate when the machine is slow.
"""

import logging
import sys
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import (
    QByteArray,
    QLocale,
    QPointF,
    QSettings,
    QSize,
    QStandardPaths,
    Qt,
    QTimer,
    QUrl,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QDesktopServices,
    QKeySequence,
    QPainter,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from radarsim import __version__
from radarsim.io.scenario_loader import BUILTIN_SCENARIOS
from radarsim.simulation.frame import FrameState

from . import motion
from .controller import SimulationController
from .i18n import LANGUAGES, language, tr
from .panels.analysis import CoveragePanel, MonteCarloPanel, TrackingPanel
from .panels.events import EventLog
from .panels.imaging import ImagingWindow
from .panels.inspector import Inspector
from .panels.objects import ObjectsPanel
from .panels.settings import SettingsPanel, engine_snapshot
from .panels.tracks import TrackTable
from .panels.transport import TransportBar
from .theme import SPACE, scope_palette
from .theme.icons import icon
from .views.ascope import AScopeView
from .views.bscope import BScopeView
from .views.ppi import RANGE_PRESETS_KM, PPIView
from .views.range_doppler import RangeDopplerView
from .views.rhi import RHIView
from .views.tactical3d import Tactical3DView
from .widgets import ChoiceBox, ToastHost, caption

logger = logging.getLogger(__name__)

DOCS_URL = "https://spaceengineerss.github.io/RadarSim/"

# Display refresh budgets [ms]; the loop steps down when frames take too long.
FRAME_INTERVALS_MS = (16, 33, 50)
PROFILES = ("auto", "quality", "light")


def scenarios_dir() -> Path:
    """Built-in scenarios shipped inside the package (also in frozen builds)."""
    return BUILTIN_SCENARIOS


def user_scenarios_dir() -> Path:
    """Where the user's own scenarios are saved by default."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    folder = Path(base or Path.home()) / "RadarSim"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def data_dir() -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    return Path(base or Path.home() / ".radarsim")


class HeaderStrip(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")
        self.setProperty("rule", "bottom")
        self.setFixedHeight(44)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(SPACE.lg, 0, SPACE.lg, 0)
        layout.setSpacing(SPACE.m)
        mark = QLabel("RadarSim")
        mark.setProperty("role", "title")
        layout.addWidget(mark)
        divider = QFrame()
        divider.setFixedSize(1, 16)
        divider.setObjectName("Separator")
        divider.setStyleSheet("max-height: 16px; min-width: 1px;")
        layout.addWidget(divider)
        self.scenario = caption("")
        layout.addWidget(self.scenario)
        self.mode = QLabel("LIVE")
        self.mode.setProperty("role", "badge")
        self.mode.setFixedHeight(20)
        layout.addWidget(self.mode, 0, Qt.AlignmentFlag.AlignVCenter)
        # Shown only when the scenario has several radars.
        self.radar_choice = ChoiceBox([])
        self.radar_choice.setToolTip(tr("Radar on display"))
        self.radar_choice.setAccessibleName(tr("Radar on display"))
        self.radar_choice.setVisible(False)
        layout.addWidget(self.radar_choice, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch()
        self.add_object_button = QPushButton(icon("add-target", 16), tr("Place object"))
        self.add_object_button.setCheckable(True)
        self.add_object_button.setVisible(False)
        self.add_object_button.setToolTip(tr("Click on the PPI to place a new object"))
        layout.addWidget(self.add_object_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.editor_badge = QPushButton(tr("Done editing"))
        self.editor_badge.setProperty("variant", "primary")
        self.editor_badge.setVisible(False)
        layout.addWidget(self.editor_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        # Frame rate and drawing time, for looking into a slow display (View menu).
        self.status = caption("", "faint")
        self.status.setVisible(False)
        layout.addWidget(self.status)

    def set_radars(self, names, viewed: int) -> None:
        """List the radars of a network; hide the choice for a single radar."""
        box = self.radar_choice
        current = [box.itemText(i) for i in range(box.count())]
        if current != list(names):
            box.blockSignals(True)
            box.clear()
            for index, name in enumerate(names):
                box.addItem(name, index)
            box.blockSignals(False)
        box.setVisible(len(names) > 1)
        if names and box.currentIndex() != viewed and not box.view().isVisible():
            box.set_data_silent(viewed)

    def set_mode(self, mode: str) -> None:
        self.mode.setText(tr(mode.upper()))
        self.mode.setProperty("state", mode)
        self.mode.style().unpolish(self.mode)
        self.mode.style().polish(self.mode)



def _legend_pixmap(kind: str) -> QPixmap:
    """A scope symbol as it is drawn, on the scope's background, for the legend."""
    p = scope_palette()
    size = 22
    pixmap = QPixmap(QSize(size * 2, size * 2))
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(QColor(p.scope_background))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = size / 2

    def stroke(colour, width=1.4):
        pen = painter.pen()
        pen.setColor(QColor(colour))
        pen.setWidthF(width)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def cross(colour, r=4.0, diagonal=True):
        stroke(colour)
        if diagonal:
            painter.drawLine(QPointF(c - r, c - r), QPointF(c + r, c + r))
            painter.drawLine(QPointF(c + r, c - r), QPointF(c - r, c + r))
        else:
            painter.drawLine(QPointF(c - r, c), QPointF(c + r, c))
            painter.drawLine(QPointF(c, c - r), QPointF(c, c + r))

    def diamond(colour, r=5.0):
        stroke(colour)
        painter.drawPolygon(QPolygonF([QPointF(c, c - r), QPointF(c + r, c), QPointF(c, c + r), QPointF(c - r, c)]))

    if kind == "friend":
        stroke(p.friend)
        painter.drawEllipse(QPointF(c, c), 5, 5)
    elif kind == "hostile":
        diamond(p.hostile)
    elif kind == "neutral":
        stroke(p.neutral)
        painter.drawRect(int(c - 5), int(c - 5), 10, 10)
    elif kind == "unknown":
        stroke(p.unknown)
        painter.drawPolygon(
            QPolygonF([QPointF(c, c - 5.5), QPointF(c + 5.2, c - 1.7), QPointF(c + 3.2, c + 4.5),
                       QPointF(c - 3.2, c + 4.5), QPointF(c - 5.2, c - 1.7)])
        )
    elif kind == "expendable":
        cross(p.expendable)
    elif kind in ("confirmed", "tentative", "coasting"):
        colour = {"confirmed": p.text, "tentative": p.text_muted, "coasting": p.accent}[kind]
        stroke(colour, 1.0)
        if kind == "confirmed":
            painter.setBrush(QColor(colour))
        painter.drawRect(int(c - 4), int(c - 4), 8, 8)
    elif kind in ("plot", "false_plot"):
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.echo if kind == "plot" else p.clutter))
        painter.drawEllipse(QPointF(c, c), 2.2, 2.2)
    elif kind == "false_target":
        cross(p.expendable, 3.5)
    elif kind == "selection":
        stroke(p.accent, 1.5)
        painter.drawEllipse(QPointF(c, c), 8, 8)
    elif kind == "fused":
        diamond(p.friend, 7.0)
    elif kind == "fix":
        cross(p.hostile, 6.0, diagonal=False)
    elif kind == "radar":
        stroke(p.friend)
        painter.drawPolygon(QPolygonF([QPointF(c, c - 5), QPointF(c + 5, c + 4), QPointF(c - 5, c + 4)]))
    elif kind == "strobe":
        painter.setPen(Qt.PenStyle.NoPen)
        fill = QColor(p.hostile)
        fill.setAlphaF(0.35)
        painter.setBrush(fill)
        painter.drawPolygon(QPolygonF([QPointF(2, size - 3), QPointF(size - 2, 3), QPointF(size - 2, 10)]))
    painter.end()
    return pixmap


class MainWindow(QMainWindow):
    def __init__(self, scenario_path: Optional[str] = None):
        super().__init__()
        self.setWindowTitle("RadarSim")
        self.setObjectName("Root")
        self.setMinimumSize(1024, 640)
        self.settings = QSettings("RadarSim", "RadarSim")
        self.controller = SimulationController(data_dir() / "recordings", self)
        self.selected_id: Optional[int] = None
        self.selected_track_id: Optional[int] = None
        self._imaging: Optional[ImagingWindow] = None
        self.editing = False
        self.profile = self.settings.value("view/profile", "auto")
        self._frame_received = 0.0
        self._render_ms = 0.0
        self._interval_index = 0
        self._fps_counter = [0, time.perf_counter(), 0.0]
        self._rendered_frame = None
        self._rendered_at = 0.0
        self._fit_pending = False

        self._build()
        self._build_menu()
        self._connect()
        self.toasts = ToastHost(self, bottom_margin=self.transport.sizeHint().height() + SPACE.lg)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._render)
        self._apply_profile(self.profile)
        self._restore_layout()
        self._restore_session()
        self.stack.currentWidget().setFocus()

        path = scenario_path or self.settings.value("session/scenario", "")
        if not path or not Path(path).exists():
            path = str(scenarios_dir() / "basic_tracking.json")
        if not self.controller.load_scenario(path):
            self.controller.new_scenario()

    # ---------------------------------------------------------------- layout

    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = HeaderStrip()
        outer.addWidget(self.header)

        self.body = QSplitter(Qt.Orientation.Horizontal)
        self.body.setChildrenCollapsible(False)
        left = QFrame()
        left.setObjectName("Panel")
        left.setProperty("rule", "right")
        left.setMinimumWidth(270)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        self.left_split = QSplitter(Qt.Orientation.Vertical)
        self.left_split.setChildrenCollapsible(False)
        self.objects = ObjectsPanel()
        self.objects.setProperty("rule", "")
        self.track_table = TrackTable()
        self.left_split.addWidget(self.objects)
        self.left_split.addWidget(self.track_table)
        self.left_split.setStretchFactor(0, 3)
        self.left_split.setStretchFactor(1, 2)
        left_layout.addWidget(self.left_split)
        self.body.addWidget(left)

        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.setContentsMargins(0, 0, 0, 0)
        centre_layout.setSpacing(0)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        tab_row = QFrame()
        tab_row.setObjectName("Panel")
        tab_row.setProperty("rule", "bottom")
        tab_layout = QHBoxLayout(tab_row)
        tab_layout.setContentsMargins(SPACE.s, 0, SPACE.s, 0)
        tab_layout.addWidget(self.tabs)
        tab_layout.addStretch()

        def tool(name: str, tip: str, checkable: bool = False) -> QToolButton:
            button = QToolButton()
            button.setIcon(icon(name, 16))
            button.setIconSize(QSize(16, 16))
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.setCheckable(checkable)
            button.setAutoRaise(True)
            tab_layout.addWidget(button)
            return button

        self.range_choice = ChoiceBox([(f"{km} km", float(km)) for km in RANGE_PRESETS_KM])
        self.range_choice.setToolTip(tr("Range scale (+ / −)"))
        self.range_choice.setAccessibleName(tr("Range scale"))
        tab_layout.addWidget(self.range_choice)
        self.fit_button = tool("fit", tr("Fit all objects (F)"))
        self.measure_button = tool("ruler", tr("Measure range and bearing between two points (M)"), True)
        self.truth_button = tool("eye", tr("Show ground truth (T)"), True)
        self.truth_button.setChecked(True)
        self.legend_button = tool("layers", tr("Symbols"))
        self.image_button = tool("export", tr("Save the scope as an image"))
        self.editor_badge = self.header.editor_badge
        self.add_object_button = self.header.add_object_button
        centre_layout.addWidget(tab_row)

        self.views = {
            "ppi": PPIView(),
            "bscope": BScopeView(),
            "rhi": RHIView(),
            "ascope": AScopeView(),
            "rd": RangeDopplerView(),
            "3d": Tactical3DView(),
        }
        self.stack = QStackedWidget()
        for view in self.views.values():
            self.tabs.addTab(tr(view.title))
            self.stack.addWidget(view)
        self.vertical = QSplitter(Qt.Orientation.Vertical)
        self.vertical.setChildrenCollapsible(True)
        self.vertical.addWidget(self.stack)
        self.drawer = QTabWidget()
        self.drawer.setDocumentMode(True)
        self.event_log = EventLog()
        self.coverage = CoveragePanel(self.controller)
        self.monte_carlo = MonteCarloPanel(self.controller)
        self.drawer.addTab(self.event_log, tr("Events"))
        self.drawer.addTab(self.coverage, tr("Coverage"))
        self.drawer.addTab(self.monte_carlo, tr("Monte Carlo"))
        self.tracking = TrackingPanel(self.controller)
        self.drawer.addTab(self.tracking, tr("Tracking accuracy"))
        self.vertical.addWidget(self.drawer)
        self.vertical.setStretchFactor(0, 4)
        self.vertical.setStretchFactor(1, 1)
        centre_layout.addWidget(self.vertical, 1)
        self.body.addWidget(centre)

        right = QScrollArea()
        right.setWidgetResizable(True)
        right.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right.setFrameShape(QFrame.Shape.NoFrame)
        right.setMinimumWidth(290)
        right_body = QFrame()
        right_body.setObjectName("Panel")
        right_body.setProperty("rule", "left")
        right_layout = QVBoxLayout(right_body)
        right_layout.setContentsMargins(0, SPACE.xs, 0, SPACE.lg)
        right_layout.setSpacing(0)
        self.inspector = Inspector()
        self.settings_panel = SettingsPanel(self.controller)
        right_layout.addWidget(self.inspector)
        right_layout.addWidget(self.settings_panel)
        right.setWidget(right_body)
        self.body.addWidget(right)
        self.body.setStretchFactor(1, 1)
        self.body.setSizes([290, 840, 310])
        outer.addWidget(self.body, 1)

        self.transport = TransportBar()
        outer.addWidget(self.transport)
        self.setCentralWidget(root)

    def _build_menu(self) -> None:
        bar = self.menuBar()

        def action(menu, text, slot, shortcut=None, checkable=False, checked=False):
            act = QAction(text, self)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            act.setCheckable(checkable)
            act.setChecked(checked)
            act.triggered.connect(slot)
            menu.addAction(act)
            return act

        file_menu = bar.addMenu(tr("&File"))
        action(file_menu, tr("New scenario"), self._new_scenario, "Ctrl+N")
        action(file_menu, tr("Open scenario…"), self._open_scenario, "Ctrl+O")
        builtin = file_menu.addMenu(tr("Built-in scenarios"))
        for path in sorted(scenarios_dir().glob("*.*")):
            if path.suffix.lower() in (".yaml", ".yml", ".json"):
                act = QAction(tr(path.stem.replace("_", " ").capitalize()), self)
                act.triggered.connect(lambda _=False, p=str(path): self._load(p))
                builtin.addAction(act)
        action(file_menu, tr("Save scenario as…"), self._save_scenario, "Ctrl+S")
        file_menu.addSeparator()
        action(file_menu, tr("Export report…"), self._export_report, "Ctrl+E")
        action(file_menu, tr("Save scope image…"), self._export_image, "Ctrl+Shift+S")
        action(file_menu, tr("Open recording…"), self._open_recording)
        file_menu.addSeparator()
        action(file_menu, tr("Quit"), self.close, "Ctrl+Q")

        edit = bar.addMenu(tr("&Edit"))
        stack = self.controller.undo_stack
        self.undo_action = stack.createUndoAction(self, tr("Undo"))
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.redo_action = stack.createRedoAction(self, tr("Redo"))
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        edit.addAction(self.undo_action)
        edit.addAction(self.redo_action)
        edit.addSeparator()
        self.delete_action = action(edit, tr("Delete object"), self._delete_selected, "Del")
        action(edit, tr("Clear selection"), self._escape, "Esc")
        self._set_edit_actions(False)

        sim = bar.addMenu(tr("&Simulation"))
        action(sim, tr("Play / pause"), self.controller.toggle, "Space")
        action(sim, tr("Single step"), self.controller.step, ".")
        action(sim, tr("Restart scenario"), self._restart, "R")

        view = bar.addMenu(tr("&View"))
        for index, key in enumerate(self.views):
            action(view, tr(self.views[key].title), lambda _=False, i=index: self.tabs.setCurrentIndex(i), str(index + 1))
        view.addSeparator()
        action(view, tr("Shorter range scale"), lambda: self._zoom(1), "+")
        action(view, tr("Longer range scale"), lambda: self._zoom(-1), "-")
        action(view, tr("Fit all objects"), self._fit, "F")
        view.addSeparator()
        self.truth_action = action(view, tr("Show ground truth"), self._toggle_truth, "T", True, True)
        self.ellipse_action = action(
            view, tr("Show track uncertainty"), self._toggle_ellipses, None, True, True
        )
        action(view, tr("Symbols…"), self._show_legend)
        action(view, tr("Toggle event drawer"), self._toggle_drawer, "Ctrl+J")
        self.stats_action = action(
            view, tr("Frame statistics"), self._toggle_stats, "Ctrl+Shift+D", True,
            self.settings.value("view/stats", False, type=bool),
        )
        self.header.status.setVisible(self.stats_action.isChecked())
        view.addSeparator()
        perf = view.addMenu(tr("Performance"))
        group = QActionGroup(self)
        labels = {"auto": tr("Automatic"), "quality": tr("Best quality"), "light": tr("Light (slow machines)")}
        for key in PROFILES:
            act = action(perf, labels[key], lambda _=False, k=key: self._apply_profile(k), checkable=True,
                         checked=key == self.profile)
            group.addAction(act)
        reduced = self.settings.value("view/reduced_motion", False, type=bool)
        motion.set_reduced_motion(reduced)
        action(view, tr("Reduce motion"), self._toggle_motion, checkable=True, checked=reduced)
        theme_menu = view.addMenu(tr("Theme"))
        theme_group = QActionGroup(self)
        current_theme = self.settings.value("view/theme", "dark")
        for key, name in (("dark", tr("Dark")), ("light", tr("Light"))):
            act = action(theme_menu, name, lambda _=False, k=key: self._set_theme(k), checkable=True,
                         checked=key == current_theme)
            theme_group.addAction(act)
        lang_menu = view.addMenu(tr("Language"))
        lang_group = QActionGroup(self)
        for code, name in LANGUAGES.items():
            act = action(lang_menu, name, lambda _=False, c=code: self._set_language(c), checkable=True,
                         checked=code == language())
            lang_group.addAction(act)

        tools = bar.addMenu(tr("&Tools"))
        self.editor_action = action(tools, tr("Scenario editor"), self._toggle_editor, "Ctrl+Shift+E", True)
        action(tools, tr("Detection coverage"), lambda: self._open_drawer(1))
        action(tools, tr("Monte Carlo check"), lambda: self._open_drawer(2))
        action(tools, tr("Tracking accuracy (OSPA)"), lambda: self._open_drawer(3))
        action(tools, tr("Imaging (SAR / ISAR)…"), self._open_imaging, "Ctrl+I")
        self.measure_action = action(tools, tr("Measure"), self._toggle_measure, "M", True)
        self.record_action = action(tools, tr("Record session"), self._toggle_record, "Ctrl+R", True)

        help_menu = bar.addMenu(tr("&Help"))
        action(help_menu, tr("Keyboard shortcuts"), self._show_shortcuts, "F1")
        action(help_menu, tr("Documentation"), lambda: QDesktopServices.openUrl(QUrl(DOCS_URL)))
        action(help_menu, tr("About RadarSim"), self._show_about)

    def _connect(self) -> None:
        c = self.controller
        c.frame.connect(self._on_frame)
        c.scenario_loaded.connect(self._on_scenario_loaded)
        c.mode_changed.connect(self._on_mode)
        c.notice.connect(lambda text, kind: self.toasts.show(text, kind))
        c.recording_changed.connect(self._on_recording)
        c.replay_position.connect(self.transport.set_replay_position)
        c.replay_jumped.connect(self._replay_jumped)
        c.settings_changed.connect(self._resync_settings)
        c.dirty_changed.connect(self._on_dirty)
        c.undo_stack.indexChanged.connect(lambda _index: self._after_undo())
        self.tabs.currentChanged.connect(self._on_tab)
        self.objects.target_selected.connect(self._select)
        self.track_table.track_selected.connect(self._select_track)
        self.event_log.target_activated.connect(self._select)
        self.event_log.track_activated.connect(self._select_track)
        for view in self.views.values():
            view.target_clicked.connect(self._select)
            view.track_clicked.connect(self._select_track)
            view.cleared.connect(self._clear_selection)
        self.views["rd"].enable_requested.connect(lambda: c.set_pulse_doppler(True))
        ppi = self.views["ppi"]
        ppi.point_picked.connect(self._place_object)
        ppi.waypoint_picked.connect(self._add_waypoint)
        ppi.drag_started.connect(c.begin_change)
        ppi.drag_finished.connect(c.end_change)
        ppi.object_moved.connect(lambda i, x, y: c.edit_object(i, {"position": (x, y)}))
        ppi.velocity_dragged.connect(lambda i, vx, vy: c.edit_object(i, {"velocity": (vx, vy)}))
        ppi.range_scale_changed.connect(self._on_range_scale)
        self.range_choice.chosen.connect(self._set_range_scale)
        self.fit_button.clicked.connect(self._fit)
        self.measure_button.toggled.connect(self._toggle_measure)
        self.truth_button.toggled.connect(self._toggle_truth)
        self.legend_button.clicked.connect(self._show_legend)
        self.image_button.clicked.connect(self._export_image)
        self.inspector.edited.connect(c.edit_object)
        self.inspector.delete_requested.connect(self._delete_object)
        self.inspector.route_mode_requested.connect(self._route_mode)
        t = self.transport
        t.play_toggled.connect(c.toggle)
        t.step_requested.connect(c.step)
        t.restart_requested.connect(self._restart)
        t.speed_changed.connect(self._set_speed)
        t.record_toggled.connect(lambda on: c.start_recording() if on else c.stop_recording())
        t.seek_requested.connect(c.seek)
        t.exit_replay.connect(lambda: c.close_replay())
        self.editor_badge.clicked.connect(lambda: self.editor_action.trigger())
        self.header.radar_choice.chosen.connect(self._select_radar)
        self.add_object_button.toggled.connect(self._place_mode)

    # ------------------------------------------------------------ simulation

    def _on_scenario_loaded(self, config) -> None:
        self.selected_id = None
        self.selected_track_id = None
        self.track_table.clear()
        self.objects.set_scenario(config.name, config.description)
        self.header.scenario.setText(config.name)
        self.event_log.clear()
        self.inspector.set_target(None)
        for view in self.views.values():
            view.reset()
        terrain = self.controller.terrain
        self.views["rhi"].set_terrain(terrain)
        self.views["3d"].set_terrain(terrain)
        self.settings_panel.sync(self.controller.call(engine_snapshot))
        self._fit_pending = True
        if self.controller.scenario_path:
            self.settings.setValue("session/scenario", self.controller.scenario_path)

    def _resync_settings(self) -> None:
        if self.controller.engine is not None:
            self.settings_panel.sync(self.controller.call(engine_snapshot))

    def _on_dirty(self, dirty: bool) -> None:
        name = self.controller.config.name if self.controller.config else ""
        self.header.scenario.setText(f"{name} *" if dirty else name)

    def _confirm_discard(self) -> bool:
        """Ask before an action that would lose unsaved editor changes."""
        if not self.controller.dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle(tr("Unsaved changes"))
        box.setText(tr("The scenario has changes that are not saved."))
        save = box.addButton(tr("Save…"), QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton(tr("Discard"), QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return self._save_scenario()
        return box.clickedButton() is discard

    def _load(self, path: str) -> None:
        if self._confirm_discard():
            self.controller.load_scenario(path)

    def _reset_views(self) -> None:
        """Empty the displays of what they remember (plots, labels); the selection stays."""
        for view in self.views.values():
            view.reset()
            view.set_selected(self.selected_id)
            view.set_selected_track(self.selected_track_id)

    def _replay_jumped(self) -> None:
        self._reset_views()
        self.event_log.clear()

    def _select_radar(self, index) -> None:
        if index is None:
            return
        self.controller.select_radar(int(index))
        # Plots and afterglow belong to the radar that made them.
        self._reset_views()
        self._fit_pending = True
        self.controller.refresh()

    def _on_frame(self, frame: FrameState) -> None:
        self._frame_received = time.perf_counter()
        if frame.events:
            self.event_log.add(frame.events)
        if frame.plots:
            for view in self.views.values():
                view.ingest(frame)
        if self._fit_pending:
            self._fit_pending = False
            self.views["ppi"].fit_to(frame)
            self._on_range_scale(self.views["ppi"].max_range_km)

    def _on_mode(self, mode: str) -> None:
        if self.editing:
            mode = "edit"
        self.header.set_mode(mode)
        self.transport.set_running(mode == "live" or (mode == "replay" and not self.controller.paused))
        self.transport.set_replay(self.controller.replaying)

    def _on_recording(self, recording: bool) -> None:
        self.transport.set_recording(recording)
        self.record_action.setChecked(recording)

    def _render(self) -> None:
        frame = self.controller.latest
        if frame is None or self.isMinimized():
            return
        started = time.perf_counter()
        running = not self.controller.paused and not self.editing
        # A still picture is redrawn ten times a second: enough for the cursor
        # readout and a drag, and the machine is left alone.
        if not running and frame is self._rendered_frame and started - self._rendered_at < 0.1:
            return
        self._rendered_frame, self._rendered_at = frame, started
        extrapolate = 0.0
        if running and not self.controller.replaying:
            extrapolate = min((started - self._frame_received) * self.controller.speed, 0.25)
        view = self.stack.currentWidget()
        view.render(frame, extrapolate)
        duration = self.controller.config.duration_s if self.controller.config else None
        self.transport.set_time(frame.time + extrapolate, duration)
        self._slow_updates(frame)
        self._measure(time.perf_counter() - started)

    def _slow_updates(self, frame: FrameState) -> None:
        """Panels refresh at ~5 Hz; they do not need display-rate updates."""
        now = time.perf_counter()
        if now - getattr(self, "_last_slow", 0.0) < 0.2:
            return
        self._last_slow = now
        network = frame.network
        self.header.set_radars(network.names if network else (), network.viewed if network else 0)
        self.objects.update_frame(frame)
        self.track_table.update_frame(frame)
        self.inspector.update_frame(frame)

    def _measure(self, seconds: float) -> None:
        self._render_ms = 0.9 * self._render_ms + 0.1 * seconds * 1000
        counter = self._fps_counter
        counter[0] += 1
        now = time.perf_counter()
        if now - counter[1] >= 1.0:
            counter[2] = counter[0] / (now - counter[1])
            counter[0], counter[1] = 0, now
            if self.header.status.isVisible():
                self.header.status.setText(f"{counter[2]:.0f} fps · {self._render_ms:.1f} ms")
            if self.profile == "auto":
                self._adapt_rate()

    def _adapt_rate(self) -> None:
        budget = FRAME_INTERVALS_MS[self._interval_index]
        if self._render_ms > 0.7 * budget and self._interval_index < len(FRAME_INTERVALS_MS) - 1:
            self._interval_index += 1
        elif self._interval_index > 0 and self._render_ms < 0.3 * FRAME_INTERVALS_MS[self._interval_index - 1]:
            self._interval_index -= 1
        self._timer.setInterval(FRAME_INTERVALS_MS[self._interval_index])

    def _apply_profile(self, profile: str) -> None:
        import pyqtgraph as pg

        self.profile = profile
        self.settings.setValue("view/profile", profile)
        light = profile == "light"
        pg.setConfigOptions(antialias=not light)
        self.views["ppi"].afterglow = not light
        self._interval_index = 1 if light else 0
        self._timer.start(FRAME_INTERVALS_MS[self._interval_index])

    # -------------------------------------------------------------- actions

    def _on_tab(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        key = list(self.views)[index]
        if key != "3d":  # Qt cannot apply a graphics effect to an OpenGL widget
            motion.fade_in(self.stack.currentWidget())
        # The map and the range profile are computed only while they are looked at.
        self.controller.set_include_rd_map(key == "rd")
        self.controller.set_include_range_profile(key == "ascope")
        self.measure_button.setEnabled(key == "ppi")
        self.measure_action.setEnabled(key == "ppi")
        if key != "ppi" and self.measure_action.isChecked():
            self.measure_action.setChecked(False)
            self._toggle_measure(False)
        self.settings.setValue("session/tab", index)
        self._rendered_frame = None

    def _select(self, target_id: Optional[int]) -> None:
        self.selected_id = target_id
        if target_id is not None:
            self.selected_track_id = None
        for view in self.views.values():
            view.set_selected(target_id)
            view.set_selected_track(self.selected_track_id)
        self.objects.select(target_id)
        self.track_table.select(self.selected_track_id)
        self.inspector.set_target(target_id)
        if target_id is None:
            self.inspector.set_track(self.selected_track_id)
        self._set_edit_actions(self.editing)
        self._rendered_frame = None
        if self.controller.latest is not None:
            self.inspector.update_frame(self.controller.latest)

    def _select_track(self, track_id: Optional[int]) -> None:
        self.selected_track_id = track_id
        if track_id is not None:
            self.selected_id = None
        for view in self.views.values():
            view.set_selected(self.selected_id)
            view.set_selected_track(track_id)
        self.objects.select(self.selected_id)
        self.track_table.select(track_id)
        if track_id is not None:
            self.inspector.set_track(track_id)
        elif self.selected_id is None:
            self.inspector.set_track(None)
        self._set_edit_actions(self.editing)
        self._rendered_frame = None
        if self.controller.latest is not None:
            self.inspector.update_frame(self.controller.latest)

    def _clear_selection(self) -> None:
        if self.selected_id is not None or self.selected_track_id is not None:
            self.selected_track_id = None
            self._select(None)

    def _escape(self) -> None:
        """Esc leaves a mode first (placing, measuring), then clears the selection."""
        if self.add_object_button.isChecked():
            self.add_object_button.setChecked(False)
        elif self.inspector.route_button.isChecked():
            self.inspector.route_button.setChecked(False)
        elif self.measure_action.isChecked():
            self.measure_action.setChecked(False)
            self._toggle_measure(False)
        elif not self.views["ppi"].cancel():
            self._clear_selection()

    def _zoom(self, direction: int) -> None:
        self.views["ppi"].step_range(direction)

    def _set_range_scale(self, km) -> None:
        if km is not None:
            self.views["ppi"].set_max_range(float(km))
            self._on_range_scale(float(km))

    def _on_range_scale(self, km: float) -> None:
        """The PPI's range scale changed: the other scopes and the selector follow."""
        for key in ("bscope", "rhi", "ascope", "3d"):
            self.views[key].set_max_range(km)
        self.range_choice.set_data_silent(float(km), f"{km:g} km")
        self.settings.setValue("session/range_km", float(km))
        self._rendered_frame = None

    def _fit(self) -> None:
        if self.controller.latest is not None:
            self.views["ppi"].fit_to(self.controller.latest)
            self._on_range_scale(self.views["ppi"].max_range_km)

    def _toggle_truth(self, on: bool) -> None:
        self.views["ppi"].show_truth = on
        self.views["bscope"].show_truth = on
        for control in (self.truth_action, self.truth_button):
            control.blockSignals(True)
            control.setChecked(on)
            control.blockSignals(False)
        self.settings.setValue("view/truth", on)
        self._rendered_frame = None

    def _toggle_ellipses(self, on: bool) -> None:
        self.views["ppi"].show_ellipses = on
        self.settings.setValue("view/ellipses", on)
        self._rendered_frame = None

    def _toggle_measure(self, on: bool) -> None:
        for control in (self.measure_action, self.measure_button):
            control.blockSignals(True)
            control.setChecked(on)
            control.blockSignals(False)
        ppi = self.views["ppi"]
        if on:
            self.add_object_button.setChecked(False)
            self.inspector.route_button.setChecked(False)
            self.tabs.setCurrentIndex(0)
            ppi.set_interaction("measure")
        elif ppi.interaction == "measure":
            ppi.set_interaction("select")

    def _toggle_stats(self, on: bool) -> None:
        self.header.status.setVisible(on)
        self.header.status.setText("")
        self.settings.setValue("view/stats", on)

    def _set_speed(self, factor: float) -> None:
        self.controller.set_speed(factor)
        self.settings.setValue("session/speed", float(factor))

    def _set_theme(self, key: str) -> None:
        self.settings.setValue("view/theme", key)
        self.toasts.show(tr("The new theme is used after a restart."), "info")

    def _show_legend(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("Symbols"))
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(SPACE.xl, SPACE.lg, SPACE.xl, SPACE.lg)
        layout.setSpacing(SPACE.xs)
        groups = (
            (tr("Ground truth"), (
                ("friend", tr("Friend")), ("hostile", tr("Hostile")), ("neutral", tr("Neutral")),
                ("unknown", tr("Unknown")), ("expendable", tr("Chaff or decoy")),
            )),
            (tr("What the radar holds"), (
                ("plot", tr("Detection (plot), fading over one scan")),
                ("false_plot", tr("Plot made by noise or clutter (with ground truth on)")),
                ("tentative", tr("Tentative track")), ("confirmed", tr("Confirmed track")),
                ("coasting", tr("Coasting track: no update on the last scans")),
                ("false_target", tr("False echo of a repeater jammer")),
                ("strobe", tr("Bearing of a noise jammer")),
            )),
            (tr("Network"), (
                ("radar", tr("Another radar of the network")),
                ("fused", tr("Track held by two or more radars")),
                ("fix", tr("Jammer located by crossed bearings")),
            )),
            (tr("Display"), (("selection", tr("Selected object")),)),
        )
        for title, rows in groups:
            layout.addWidget(caption(title.upper(), "section"))
            for kind, text in rows:
                row = QHBoxLayout()
                glyph = QLabel()
                glyph.setPixmap(_legend_pixmap(kind))
                row.addWidget(glyph)
                row.addWidget(QLabel(text), 1)
                layout.addLayout(row)
        note = caption(tr("A line from a symbol shows where it will be after the time given at the bottom of the PPI."))
        note.setWordWrap(True)
        layout.addWidget(note)
        close = QPushButton(tr("Close"))
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _toggle_drawer(self) -> None:
        sizes = self.vertical.sizes()
        self.vertical.setSizes([sizes[0] + sizes[1], 0] if sizes[1] > 0 else [int(sum(sizes) * 0.72), int(sum(sizes) * 0.28)])

    def _open_imaging(self) -> None:
        if self._imaging is None:
            self._imaging = ImagingWindow(self.controller, lambda: self.selected_id, self)
        self._imaging.show()
        self._imaging.raise_()
        self._imaging.activateWindow()

    def _open_drawer(self, index: int) -> None:
        self.drawer.setCurrentIndex(index)
        sizes = self.vertical.sizes()
        if sizes[1] < 160:
            self.vertical.setSizes([int(sum(sizes) * 0.62), int(sum(sizes) * 0.38)])

    def _toggle_motion(self, on: bool) -> None:
        motion.set_reduced_motion(on)
        self.settings.setValue("view/reduced_motion", on)

    def _set_language(self, code: str) -> None:
        self.settings.setValue("view/language", code)
        self.toasts.show(tr("The new language is used after a restart."), "info")

    def _restart(self) -> None:
        if self.controller.replaying:
            self.controller.seek(0.0)
        else:
            self.event_log.clear()
            self._reset_views()
            self.controller.restart()

    def _toggle_record(self, on: bool) -> None:
        if on:
            self.controller.start_recording()
        else:
            self.controller.stop_recording()

    # --------------------------------------------------------------- editor

    def _toggle_editor(self, on: bool) -> None:
        self.editing = on
        self.views["ppi"].editing = on
        self.inspector.set_editing(on)
        self.editor_badge.setVisible(on)
        self.add_object_button.setVisible(on)
        self._set_edit_actions(on)
        if on:
            self.controller.begin_editing()
            self.event_log.clear()
            self._reset_views()
            self.tabs.setCurrentIndex(0)
            self.header.set_mode("edit")
            self.toasts.show(
                tr("Editing the scenario's start. Drag objects and the ends of their vectors; changes can be undone."),
                "info",
            )
        else:
            self.add_object_button.setChecked(False)
            self.views["ppi"].set_interaction("select")
            self._on_mode("paused")
        self._rendered_frame = None

    def _set_edit_actions(self, editing: bool) -> None:
        self.undo_action.setVisible(editing)
        self.redo_action.setVisible(editing)
        self.delete_action.setEnabled(editing and self.selected_id is not None)

    def _after_undo(self) -> None:
        """Undo or redo may have removed the selected object."""
        frame = self.controller.latest
        if self.selected_id is not None and frame is not None and frame.target(self.selected_id) is None:
            self._select(None)
        self._rendered_frame = None

    def _place_mode(self, on: bool) -> None:
        if on:
            self.inspector.route_button.setChecked(False)
            self.measure_action.setChecked(False)
            self._toggle_measure(False)
        ppi = self.views["ppi"]
        if on:
            ppi.set_interaction("place")
        elif ppi.interaction == "place":
            ppi.set_interaction("select")

    def _route_mode(self, on: bool) -> None:
        if on:
            self.add_object_button.setChecked(False)
            self.measure_action.setChecked(False)
            self._toggle_measure(False)
        ppi = self.views["ppi"]
        if on:
            ppi.set_interaction("route")
        elif ppi.interaction == "route":
            ppi.set_interaction("select")

    def _place_object(self, x_m: float, y_m: float) -> None:
        target_id = self.controller.add_object(x_m, y_m)
        self.add_object_button.setChecked(False)
        self._select(target_id)

    def _add_waypoint(self, x_m: float, y_m: float) -> None:
        if self.selected_id is not None:
            self.controller.add_waypoint(self.selected_id, x_m, y_m)

    def _delete_object(self, target_id: int) -> None:
        self.controller.remove_object(target_id)
        self._select(None)

    def _delete_selected(self) -> None:
        if self.editing and self.selected_id is not None:
            self._delete_object(self.selected_id)

    # ----------------------------------------------------------------- files

    def _new_scenario(self) -> None:
        if not self._confirm_discard():
            return
        self.controller.new_scenario()
        if not self.editing:
            self.editor_action.trigger()

    def _folder(self, key: str, default) -> str:
        """The folder a file dialog last used for this kind of file."""
        saved = self.settings.value(f"folders/{key}", "")
        return saved if saved and Path(saved).is_dir() else str(default)

    def _remember_folder(self, key: str, path: str) -> None:
        self.settings.setValue(f"folders/{key}", str(Path(path).parent))

    def _open_scenario(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open scenario"), self._folder("scenario", scenarios_dir()),
            tr("Scenarios (*.yaml *.yml *.json)"),
        )
        if path:
            self._remember_folder("scenario", path)
            self._load(path)

    def _save_scenario(self) -> bool:
        current = self.controller.scenario_path
        if current and scenarios_dir() not in Path(current).parents:
            start = Path(current)
        else:
            # Built-in scenarios live inside the package, which may be read-only.
            start = user_scenarios_dir() / (Path(current).name if current else "scenario.yaml")
        path, _ = QFileDialog.getSaveFileName(self, tr("Save scenario"), str(start.with_suffix(".yaml")),
                                              tr("YAML scenario (*.yaml)"))
        if not path:
            return False
        name, ok = QInputDialog.getText(self, tr("Scenario name"), tr("Name"),
                                        text=self.controller.config.name if self.controller.config else "")
        return bool(ok and self.controller.export_scenario(path, name))

    def _export_report(self) -> None:
        start = Path(self._folder("report", Path.home())) / "radarsim_report.csv"
        path, _ = QFileDialog.getSaveFileName(self, tr("Export report"), str(start),
                                              tr("CSV (*.csv);;JSON (*.json)"))
        if path:
            self._remember_folder("report", path)
            self.controller.export_report(path)

    def _export_image(self) -> None:
        key = list(self.views)[self.stack.currentIndex()]
        start = Path(self._folder("image", Path.home())) / f"radarsim_{key}.png"
        filters = tr("PNG image (*.png)") if key == "3d" else tr("PNG image (*.png);;SVG drawing (*.svg)")
        path, _ = QFileDialog.getSaveFileName(self, tr("Save scope image"), str(start), filters)
        if path:
            self._remember_folder("image", path)
            self.save_scope_image(path)

    def save_scope_image(self, path: str) -> bool:
        """Write the scope on display to ``path`` (.png, or .svg for the 2D scopes)."""
        view = self.stack.currentWidget()
        try:
            if hasattr(view, "export_image"):
                view.export_image(path)
            elif not view.grab().save(path):
                raise OSError(path)
        except Exception as exc:
            self.toasts.show(tr("Could not save the image: {error}").format(error=exc), "error")
            return False
        self.toasts.show(tr("Image saved to {name}").format(name=Path(path).name), "ok")
        return True

    def _open_recording(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open recording"), self._folder("recording", self.controller.output_dir),
            tr("Recordings (*.h5)"),
        )
        if path:
            self._remember_folder("recording", path)
            self.controller.open_replay(path)

    # --------------------------------------------------------------- dialogs

    def _dialog(self, title: str, rows) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(SPACE.xl, SPACE.lg, SPACE.xl, SPACE.lg)
        for left, right in rows:
            row = QHBoxLayout()
            label = QLabel(left)
            label.setProperty("role", "value" if right else "title")
            row.addWidget(label)
            row.addStretch()
            if right:
                row.addWidget(caption(right))
            layout.addLayout(row)
        close = QPushButton(tr("Close"))
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _show_shortcuts(self) -> None:
        self._dialog(tr("Keyboard shortcuts"), [
            ("Space", tr("Play / pause")), (".", tr("Single step while paused")),
            ("R", tr("Restart scenario")), ("1 … 6", tr("Switch scope")),
            ("+ / −", tr("Range scale")), (tr("Wheel · drag"), tr("Zoom about the cursor · move the picture")),
            ("F", tr("Fit all objects")), ("M", tr("Measure")),
            ("T", tr("Ground truth on/off")), ("Ctrl+J", tr("Event drawer")),
            ("Ctrl+O / Ctrl+S", tr("Open / save scenario")), ("Ctrl+E", tr("Export report")),
            ("Ctrl+Shift+S", tr("Save scope image")), ("Ctrl+I", tr("Imaging (SAR / ISAR)")),
            ("Ctrl+R", tr("Record session")), ("Ctrl+Shift+E", tr("Scenario editor")),
            ("Ctrl+Z / Ctrl+Y", tr("Undo / redo (editor)")), ("Del", tr("Delete object (editor)")),
            ("Esc", tr("Leave a mode, then clear the selection")), ("F11", tr("Full screen")),
        ])

    def _show_about(self) -> None:
        self._dialog(tr("About RadarSim"), [
            (f"RadarSim {__version__}", ""),
            (tr("Physics-based radar simulation and analysis"), ""),
            ("Mehmet Gümüş", tr("Author")),
            ("MIT", tr("Licence")),
            ("IBM Plex", tr("Typeface (SIL OFL 1.1)")),
        ])

    # ---------------------------------------------------------------- window

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "toasts"):
            self.toasts.relayout()

    def _restore_layout(self) -> None:
        for key, widget in (
            ("window/geometry", self),
            ("window/body", self.body),
            ("window/vertical", self.vertical),
            ("window/left", self.left_split),
        ):
            value = self.settings.value(key)
            if isinstance(value, QByteArray):
                (widget.restoreGeometry if widget is self else widget.restoreState)(value)
        if not self.settings.value("window/vertical"):
            self.vertical.setSizes([700, 0])

    def _restore_session(self) -> None:
        """What the user had chosen last time: scope, speed, what is drawn."""
        value = self.settings.value
        tab = value("session/tab", 0, type=int)
        if 0 < tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)
        speed = value("session/speed", 1.0, type=float)
        self.transport.speed.set_value(speed)
        self.controller.set_speed(speed)
        if not value("view/truth", True, type=bool):
            self._toggle_truth(False)
        if not value("view/ellipses", True, type=bool):
            self.ellipse_action.setChecked(False)
            self._toggle_ellipses(False)
        self.drawer.setCurrentIndex(min(value("session/drawer", 0, type=int), self.drawer.count() - 1))

    def closeEvent(self, event) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/body", self.body.saveState())
        self.settings.setValue("window/vertical", self.vertical.saveState())
        self.settings.setValue("window/left", self.left_split.saveState())
        self.settings.setValue("session/drawer", self.drawer.currentIndex())
        self._timer.stop()
        self.controller.shutdown()
        event.accept()


def ensure_application(argv=None) -> QApplication:
    """Create (or reuse) the QApplication with fonts, theme and language."""
    from .i18n import set_language
    from .theme import DARK, LIGHT, palette, set_palette
    from .theme.fonts import load_fonts, ui_font
    from .theme.icons import tinted_svg_file
    from .theme.qss import build_stylesheet

    app = QApplication.instance() or QApplication(argv or [sys.argv[0]])
    app.setApplicationName("RadarSim")
    app.setOrganizationName("RadarSim")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    # Numbers use the decimal point everywhere, whatever the system locale.
    QLocale.setDefault(QLocale.c())
    load_fonts()
    app.setFont(ui_font())
    from PySide6.QtGui import QIcon

    from .theme import ASSETS

    app.setWindowIcon(QIcon(str(ASSETS / "radarsim.png")))
    saved = QSettings("RadarSim", "RadarSim")
    set_palette(LIGHT if saved.value("view/theme", "dark") == "light" else DARK)
    cache = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    arrow = ""
    try:  # the combo-box arrow is an image file the stylesheet points to
        arrow = tinted_svg_file("chevron-down", palette().text_muted, Path(cache or Path.home()) / "radarsim-ui")
    except OSError:
        logger.warning("Could not write the interface images to %s", cache)
    app.setStyleSheet(build_stylesheet(palette(), arrow))
    set_language(saved.value("view/language", "en"))
    return app
