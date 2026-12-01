"""Track table: what the tracker holds, one row per track."""

from typing import Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from radarsim.simulation.frame import FrameState, TrackFrame

from ..i18n import tr
from ..theme import SPACE, palette
from ..theme.fonts import mono_font
from ..widgets import caption

COLUMNS = ("ID", "Range", "Bearing", "Speed", "Status")


def track_cells(track: TrackFrame, radar_position) -> tuple:
    """The row of a track: id, range km, bearing deg, speed m/s, status."""
    dx, dy = track.position[0] - radar_position[0], track.position[1] - radar_position[1]
    return (
        f"T{track.track_id}",
        f"{np.hypot(dx, dy) / 1000:.1f}",
        f"{np.degrees(np.arctan2(dx, dy)) % 360:05.1f}",
        f"{track.speed:.0f}",
        tr(track.status),
    )


class TrackTable(QFrame):
    track_selected = Signal(object)  # track id, or None when the selection is cleared

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACE.xs)
        header = caption(tr("TRACKS"), "section")
        header.setContentsMargins(SPACE.lg, SPACE.m, SPACE.lg, 0)
        layout.addWidget(header)
        self._list = QTreeWidget()
        self._list.setAccessibleName(tr("Tracks"))
        self._list.setColumnCount(len(COLUMNS))
        self._list.setHeaderLabels([tr(name) for name in COLUMNS])
        self._list.headerItem().setToolTip(1, "km")
        self._list.headerItem().setToolTip(2, tr("degrees from north"))
        self._list.headerItem().setToolTip(3, "m/s")
        self._list.setStyleSheet("QTreeView::item { padding: 3px 3px; }")
        self._list.setRootIsDecorated(False)
        self._list.setIndentation(0)
        self._list.setUniformRowHeights(True)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.header().setStretchLastSection(True)
        for column in range(len(COLUMNS) - 1):
            self._list.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self._list.itemSelectionChanged.connect(self._on_selection)
        layout.addWidget(self._list, 1)
        self._empty = caption(tr("No tracks yet."))
        self._empty.setContentsMargins(SPACE.lg, 0, SPACE.lg, SPACE.m)
        layout.addWidget(self._empty)
        self._items: Dict[int, QTreeWidgetItem] = {}
        self._muted = False

    def clear(self) -> None:
        self._list.clear()
        self._items.clear()

    def update_frame(self, frame: FrameState) -> None:
        p = palette()
        colours = {"confirmed": p.text, "coasting": p.accent, "tentative": p.text_muted}
        present = set()
        for track in frame.tracks:
            present.add(track.track_id)
            cells = track_cells(track, frame.radar.position)
            item = self._items.get(track.track_id)
            if item is None:
                item = QTreeWidgetItem(list(cells))
                item.setData(0, Qt.ItemDataRole.UserRole, track.track_id)
                for column in range(len(COLUMNS) - 1):
                    item.setFont(column, mono_font(11))
                    if column > 0:
                        item.setTextAlignment(
                            column, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                self._list.addTopLevelItem(item)
                self._items[track.track_id] = item
            else:
                for column, text in enumerate(cells):
                    if item.text(column) != text:
                        item.setText(column, text)
            colour = QColor(colours.get(track.status, p.text))
            if item.foreground(0).color() != colour:
                for column in range(len(COLUMNS)):
                    item.setForeground(column, colour)
        for track_id in [t for t in self._items if t not in present]:
            item = self._items.pop(track_id)
            self._list.takeTopLevelItem(self._list.indexOfTopLevelItem(item))
        self._empty.setVisible(not self._items)

    def select(self, track_id: Optional[int]) -> None:
        self._muted = True
        self._list.clearSelection()
        item = self._items.get(track_id) if track_id is not None else None
        if item is not None:
            item.setSelected(True)
            self._list.scrollToItem(item)
        self._muted = False

    def _on_selection(self) -> None:
        if self._muted:
            return
        items = self._list.selectedItems()
        self.track_selected.emit(int(items[0].data(0, Qt.ItemDataRole.UserRole)) if items else None)
