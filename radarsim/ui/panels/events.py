"""Event log: what happened and when, with a category filter."""

from typing import List, Optional

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QHeaderView, QTableView, QVBoxLayout, QWidget

from radarsim.simulation.events import EventKind, SimEvent

from ..i18n import tr
from ..theme import SPACE, palette
from ..theme.fonts import mono_font
from ..widgets import ChoiceBox

MAX_ROWS = 2000

CATEGORIES = {
    "all": None,
    "tracks": {EventKind.TRACK_INITIATED, EventKind.TRACK_CONFIRMED, EventKind.TRACK_LOST},
    "detections": {EventKind.FIRST_DETECTION, EventKind.DEPLOYED, EventKind.RANGE_AMBIGUOUS},
    "ew": {EventKind.JAMMED, EventKind.BURN_THROUGH, EventKind.JAMMER_LOCATED},
    "terrain": {EventKind.MASKED, EventKind.UNMASKED},
    "model": {EventKind.MODEL_LIMIT},
}

# Sentence for each event, by kind and, where a kind has several, by "what".
# The values come from the event's params; the engine's English text is used
# for an event that carries none (an older recording).
_TEMPLATES = {
    (EventKind.DEPLOYED, None): "{name} deployed",
    (EventKind.FIRST_DETECTION, None): "{name} first detected at {range_km} km",
    (EventKind.TRACK_INITIATED, None): "Track {track} initiated",
    (EventKind.TRACK_CONFIRMED, None): "Track {track} confirmed",
    (EventKind.TRACK_LOST, None): "Track {track} lost",
    (EventKind.MASKED, "terrain"): "{name} hidden by terrain",
    (EventKind.MASKED, "horizon"): "{name} below the radar horizon",
    (EventKind.UNMASKED, "visible"): "{name} in line of sight",
    (EventKind.JAMMED, None): "Jamming costs {loss_db} dB on {name}",
    (EventKind.BURN_THROUGH, None): "Burn-through on {name} at {range_km} km",
    (EventKind.JAMMER_LOCATED, None): "Jammer located by {radars}, ± {sigma_km} km",
    (EventKind.RANGE_AMBIGUOUS, None): (
        "{name} at {range_km} km is beyond the unambiguous range and shows at {shown_km} km"
    ),
    (EventKind.MODEL_LIMIT, "rain_rayleigh"): (
        "Rain echo at {ghz} GHz is computed with Rayleigh scattering, which overestimates it"
    ),
    (EventKind.MODEL_LIMIT, "sea_band"): "Sea clutter ignored: {ghz} GHz is outside 0.5–35 GHz",
}

_KIND_NAMES = {
    EventKind.DEPLOYED: "Deployed",
    EventKind.FIRST_DETECTION: "First detection",
    EventKind.TRACK_INITIATED: "Track initiated",
    EventKind.TRACK_CONFIRMED: "Track confirmed",
    EventKind.TRACK_LOST: "Track lost",
    EventKind.MASKED: "Masked",
    EventKind.UNMASKED: "Unmasked",
    EventKind.JAMMED: "Jammed",
    EventKind.BURN_THROUGH: "Burn-through",
    EventKind.MODEL_LIMIT: "Model limit",
    EventKind.JAMMER_LOCATED: "Jammer located",
    EventKind.RANGE_AMBIGUOUS: "Range ambiguous",
}


def describe_event(event: SimEvent) -> str:
    """The event as a sentence in the interface language."""
    template = _TEMPLATES.get((event.kind, event.params.get("what")))
    if template is None or not event.params:
        return event.message
    try:
        return tr(template).format(**event.params)
    except (KeyError, IndexError):
        return event.message


def kind_name(kind: EventKind) -> str:
    return tr(_KIND_NAMES.get(kind, kind.value))


def _colour(kind: EventKind) -> str:
    p = palette()
    return {
        EventKind.TRACK_CONFIRMED: p.ok,
        EventKind.TRACK_LOST: p.accent,
        EventKind.JAMMED: p.hostile,
        EventKind.BURN_THROUGH: p.ok,
        EventKind.JAMMER_LOCATED: p.ok,
        EventKind.MASKED: p.text_faint,
        EventKind.MODEL_LIMIT: p.accent,
    }.get(kind, p.text)


class EventModel(QAbstractTableModel):
    """The events of one category, newest last; rows are added and dropped, never rebuilt."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.events: List[SimEvent] = []  # everything, whatever the filter
        self._rows: List[SimEvent] = []
        self._allowed = None
        self._headers = [tr("Time"), tr("Event"), tr("Detail")]

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else 3

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self._headers[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        event = self._rows[index.row()]
        column = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if column == 0:
                return f"{int(event.time // 60):02d}:{event.time % 60:05.2f}"
            return kind_name(event.kind) if column == 1 else describe_event(event)
        if role == Qt.ItemDataRole.ForegroundRole:
            if column == 0:
                return QColor(palette().text_muted)
            if column == 1:
                return QColor(_colour(event.kind))
        if role == Qt.ItemDataRole.FontRole and column == 0:
            return mono_font(11)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        return None

    def event_at(self, row: int) -> Optional[SimEvent]:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def _passes(self, event: SimEvent) -> bool:
        return self._allowed is None or event.kind in self._allowed

    def set_filter(self, allowed) -> None:
        self.beginResetModel()
        self._allowed = allowed
        self._rows = [event for event in self.events if self._passes(event)]
        self.endResetModel()

    def clear(self) -> None:
        self.beginResetModel()
        self.events = []
        self._rows = []
        self.endResetModel()

    def add(self, events) -> None:
        self.events.extend(events)
        if len(self.events) > MAX_ROWS:
            del self.events[: len(self.events) - MAX_ROWS]
        fresh = [event for event in events if self._passes(event)]
        if fresh:
            start = len(self._rows)
            self.beginInsertRows(QModelIndex(), start, start + len(fresh) - 1)
            self._rows.extend(fresh)
            self.endInsertRows()
        extra = len(self._rows) - MAX_ROWS
        if extra > 0:
            self.beginRemoveRows(QModelIndex(), 0, extra - 1)
            del self._rows[:extra]
            self.endRemoveRows()


class EventLog(QWidget):
    target_activated = Signal(int)  # a row about an object was clicked
    track_activated = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(SPACE.m, SPACE.xs, SPACE.m, 0)
        bar = QHBoxLayout()
        self.filter = ChoiceBox(
            [(tr("All events"), "all"), (tr("Tracks"), "tracks"), (tr("Detections"), "detections"),
             (tr("Electronic attack"), "ew"), (tr("Terrain"), "terrain"), (tr("Model limits"), "model")]
        )
        self.filter.setAccessibleName(tr("Event category"))
        self.filter.chosen.connect(lambda key: self.model.set_filter(CATEGORIES[key]))
        bar.addWidget(self.filter)
        bar.addStretch()
        layout.addLayout(bar)
        self.model = EventModel(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setAccessibleName(tr("Events"))
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 84)
        self.table.setColumnWidth(1, 150)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.clicked.connect(self._on_clicked)
        layout.addWidget(self.table)

    @property
    def events(self) -> List[SimEvent]:
        return self.model.events

    def clear(self) -> None:
        self.model.clear()

    def add(self, events) -> None:
        if not events:
            return
        bar = self.table.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        self.model.add(events)
        if at_end:  # someone reading further up is not pulled away
            self.table.scrollToBottom()

    def _on_clicked(self, index) -> None:
        event = self.model.event_at(index.row())
        if event is None:
            return
        if event.target_id is not None and event.target_id >= 0:
            self.target_activated.emit(event.target_id)
        elif event.track_id is not None:
            self.track_activated.emit(event.track_id)
