"""Desktop interface: moving about the PPI, measuring, selecting, editing with undo."""

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QPointF, QSettings  # noqa: E402

from radarsim.simulation.objects import MotionModel  # noqa: E402
from radarsim.ui.main_window import MainWindow, ensure_application  # noqa: E402
from radarsim.ui.panels.events import describe_event, kind_name  # noqa: E402
from radarsim.ui.panels.tracks import track_cells  # noqa: E402

SCENARIOS = Path(__file__).parents[1] / "radarsim" / "scenarios"


@pytest.fixture(scope="module")
def app():
    QSettings("RadarSim", "RadarSim").clear()
    return ensure_application()


def spin(app, condition=lambda: False, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def window(app):
    win = MainWindow(str(SCENARIOS / "basic_tracking.json"))
    win.resize(1280, 800)
    win.show()
    assert spin(app, lambda: win.controller.latest is not None)
    yield win
    win.controller._set_dirty(False)  # no question about unsaved changes
    win.close()
    app.processEvents()


def _engine_target(window, target_id):
    return window.controller.call(
        lambda engine: next(
            (
                (t.position.copy(), t.velocity.copy(), t.motion_model, len(t.waypoints))
                for t in engine.targets
                if t.target_id == target_id
            ),
            None,
        )
    )


# ----------------------------------------------------------------- the view


def test_wheel_zooms_about_the_point_under_the_cursor(app, window):
    ppi = window.views["ppi"]
    spin(app, timeout=0.3)
    scene_point = ppi.view_box.mapViewToScene(QPointF(20.0, 15.0))
    span = ppi._span_km
    ppi.on_wheel(1, scene_point)
    assert ppi._span_km == pytest.approx(span / 1.25)
    after = ppi.view_box.mapSceneToView(scene_point)
    assert (after.x(), after.y()) == pytest.approx((20.0, 15.0), abs=0.05)
    for _ in range(60):
        ppi.on_wheel(1, scene_point)
    assert ppi._span_km == pytest.approx(0.25)  # no closer than this
    ppi.reset_view()
    assert ppi._centre is None and ppi._span_km == pytest.approx(ppi.max_range_km * 1.12)


def test_range_scale_steps_through_the_presets_and_the_other_scopes_follow(app, window):
    ppi = window.views["ppi"]
    window._set_range_scale(100.0)
    window._zoom(1)
    assert ppi.max_range_km == 75.0 and window.views["bscope"].max_range_km == 75.0
    assert window.range_choice.currentData() == 75.0
    window._zoom(-1)
    window._zoom(-1)
    assert ppi.max_range_km == 150.0 and window.views["rhi"].max_range_km == 150.0
    assert window.settings.value("session/range_km", type=float) == 150.0


def test_velocity_leaders_shorten_as_the_picture_is_zoomed_in(app, window):
    ppi = window.views["ppi"]
    window._set_range_scale(100.0)
    long_leader = ppi._leader_s
    window._set_range_scale(10.0)
    assert ppi._leader_s < long_leader
    # A 250 m/s object's leader stays within a quarter of the half-picture.
    assert 250.0 * ppi._leader_s / 1000.0 <= 0.25 * ppi._span_km + 1e-9


def test_cursor_readout_gives_range_and_bearing_from_the_radar(app, window):
    ppi = window.views["ppi"]
    window.controller.pause()
    spin(app, timeout=0.3)
    ppi._on_move(ppi.view_box.mapViewToScene(QPointF(30.0, 30.0)))
    window._rendered_frame = None
    spin(app, timeout=0.3)
    text = ppi._readout.text()
    assert "RNG   42.4 km" in text and "BRG 045.0°" in text


def test_measuring_line_gives_distance_bearing_and_time_at_the_objects_speed(app, window):
    ppi = window.views["ppi"]
    window.controller.pause()
    spin(app, timeout=0.3)
    frame = window.controller.latest
    target = frame.targets[0]
    window.measure_action.trigger()
    assert ppi.interaction == "measure" and window.measure_button.isChecked()
    ppi._measure = [
        {"x": 0.0, "y": 0.0, "kind": "target", "id": target.target_id},
        {"x": frame.radar.position[0] / 1000, "y": frame.radar.position[1] / 1000, "kind": None, "id": None},
    ]
    distance, bearing, seconds, _, speed = ppi.measurement(frame)
    ground = np.hypot(target.position[0] - frame.radar.position[0], target.position[1] - frame.radar.position[1])
    assert distance == pytest.approx(ground / 1000, rel=1e-9)  # in the plane of the picture
    assert bearing == pytest.approx((np.degrees(target.azimuth) + 180.0) % 360.0, abs=0.01)
    assert seconds == pytest.approx(distance * 1000 / target.speed)
    window._escape()  # leaves the mode
    assert ppi.interaction == "select" and not window.measure_action.isChecked()
    window._escape()  # drops the line
    assert ppi.measurement(frame) is None


def test_labels_do_not_cover_each_other(app, window):
    ppi = window.views["ppi"]
    window.controller.pause()
    spin(app, timeout=0.5)
    window._rendered_frame = None
    spin(app, timeout=0.5)
    rects = []
    for item in ppi._labels.values():
        box = item.mapRectToScene(item.boundingRect())
        rects.append((box.left(), box.top(), box.right(), box.bottom()))
    assert len(rects) == len(window.controller.latest.targets) == 3
    for index, a in enumerate(rects):
        for b in rects[index + 1 :]:
            assert min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1])


# ---------------------------------------------------------------- selection


def test_tracks_can_be_selected_and_shown_in_the_inspector(app, window):
    window.controller.set_speed(10.0)
    assert spin(app, lambda: any(t.status == "confirmed" for t in window.controller.latest.tracks), timeout=20.0)
    window.controller.set_speed(1.0)
    track = next(t for t in window.controller.latest.tracks if t.status == "confirmed")
    window._select(window.controller.latest.targets[0].target_id)
    window._select_track(track.track_id)
    assert window.selected_id is None and window.selected_track_id == track.track_id
    assert window.views["ppi"].selected_track_id == track.track_id
    spin(app, timeout=0.5)
    assert window.inspector._name.text() == f"Track {track.track_id}"
    assert window.inspector._track_grid.isVisible() and not window.inspector._grid.isVisible()
    assert ("track", track.track_id) in window.views["ppi"]._labels  # named while selected
    window._escape()
    assert window.selected_track_id is None
    spin(app, timeout=0.5)
    assert ("track", track.track_id) not in window.views["ppi"]._labels


def test_track_table_lists_what_the_tracker_holds(app, window):
    window.controller.set_speed(10.0)
    assert spin(app, lambda: len(window.controller.latest.tracks) >= 2, timeout=20.0)
    window.controller.pause()
    spin(app, timeout=0.6)
    frame = window.controller.latest
    table = window.track_table
    table.update_frame(frame)
    assert set(table._items) == {t.track_id for t in frame.tracks}
    track = frame.tracks[0]
    cells = track_cells(track, frame.radar.position)
    item = table._items[track.track_id]
    assert [item.text(column) for column in range(5)] == list(cells)
    dx, dy = track.position[0] - frame.radar.position[0], track.position[1] - frame.radar.position[1]
    assert float(cells[1]) == pytest.approx(np.hypot(dx, dy) / 1000, abs=0.06)
    assert float(cells[2]) == pytest.approx(np.degrees(np.arctan2(dx, dy)) % 360, abs=0.06)
    item.setSelected(True)
    assert window.selected_track_id == track.track_id


def test_a_click_on_nothing_clears_the_selection(app, window):
    window._select(window.controller.latest.targets[0].target_id)
    window.views["ppi"].cleared.emit()
    assert window.selected_id is None


# ------------------------------------------------------------------- editor


def test_dragging_moves_an_object_and_one_undo_takes_the_whole_drag_back(app, window):
    window.editor_action.trigger()
    spin(app, timeout=0.3)
    ppi = window.views["ppi"]
    assert ppi.editing
    target = window.controller.latest.targets[0]
    start = np.array(target.position[:2])
    ppi.drag_started.emit()
    for step in range(1, 6):
        ppi.object_moved.emit(target.target_id, start[0] + 1000.0 * step, start[1] - 500.0 * step)
    ppi.drag_finished.emit("Move object")
    position, _, _, _ = _engine_target(window, target.target_id)
    np.testing.assert_allclose(position[:2], start + [5000.0, -2500.0])
    assert window.controller.undo_stack.count() == 1 and window.controller.dirty
    assert window.undo_action.text().endswith("Move object")
    window.controller.undo()
    position, _, _, _ = _engine_target(window, target.target_id)
    np.testing.assert_allclose(position[:2], start)
    window.controller.redo()
    position, _, _, _ = _engine_target(window, target.target_id)
    np.testing.assert_allclose(position[:2], start + [5000.0, -2500.0])
    # The edit is of the scenario's start: a restart comes back to it.
    window.controller.restart()
    position, _, _, _ = _engine_target(window, target.target_id)
    np.testing.assert_allclose(position[:2], start + [5000.0, -2500.0])


def test_dragging_the_end_of_the_leader_sets_course_and_speed(app, window):
    window.editor_action.trigger()
    spin(app, timeout=0.3)
    ppi = window.views["ppi"]
    target = window.controller.latest.targets[0]
    window._select(target.target_id)
    tip = QPointF(
        (target.position[0] + target.velocity[0] * ppi._leader_s) / 1000,
        (target.position[1] + target.velocity[1] * ppi._leader_s) / 1000,
    )
    assert ppi._drag_kind(ppi.view_box.mapViewToScene(tip)) == ("velocity", target.target_id)
    here = QPointF(target.position[0] / 1000, target.position[1] / 1000)
    assert ppi._drag_kind(ppi.view_box.mapViewToScene(here)) == ("move", target.target_id)
    assert ppi._drag_kind(ppi.view_box.mapViewToScene(QPointF(-90.0, -90.0))) == ("pan", -1)
    ppi.drag_started.emit()
    ppi.velocity_dragged.emit(target.target_id, 0.0, -300.0)
    ppi.drag_finished.emit("Set course and speed")
    _, velocity, _, _ = _engine_target(window, target.target_id)
    np.testing.assert_allclose(velocity[:2], [0.0, -300.0], atol=1e-9)
    spin(app, timeout=0.5)
    assert window.inspector.edit_heading.value() == pytest.approx(180.0)
    assert window.inspector.edit_speed.value() == pytest.approx(300.0)


def test_outside_the_editor_a_drag_only_moves_the_picture(app, window):
    ppi = window.views["ppi"]
    target = window.controller.latest.targets[0]
    here = QPointF(target.position[0] / 1000, target.position[1] / 1000)
    assert ppi._drag_kind(ppi.view_box.mapViewToScene(here)) == ("pan", -1)


def test_waypoints_make_a_route_and_can_be_undone_and_cleared(app, window):
    window.editor_action.trigger()
    spin(app, timeout=0.3)
    target = window.controller.latest.targets[0]
    window._select(target.target_id)
    window.inspector.route_button.setChecked(True)
    assert window.views["ppi"].interaction == "route"
    window.views["ppi"].waypoint_picked.emit(10_000.0, 20_000.0)
    spin(app, timeout=0.3)
    window.views["ppi"].waypoint_picked.emit(-5_000.0, 30_000.0)
    spin(app, timeout=0.3)
    _, _, motion, count = _engine_target(window, target.target_id)
    assert motion is MotionModel.ROUTE and count == 2
    shown = window.controller.latest.target(target.target_id).waypoints
    assert shown[1] == (-5_000.0, 30_000.0, target.altitude)
    assert "2" in window.inspector._route_text.text()
    window.controller.undo()
    assert _engine_target(window, target.target_id)[3] == 1
    window._escape()
    assert window.views["ppi"].interaction == "select" and not window.inspector.route_button.isChecked()
    window.inspector.clear_route.click()
    _, _, motion, count = _engine_target(window, target.target_id)
    assert count == 0 and motion is MotionModel.CONSTANT_VELOCITY


def test_delete_and_undo_bring_the_object_back_as_it_was(app, window):
    window.editor_action.trigger()
    spin(app, timeout=0.3)
    target = window.controller.latest.targets[1]
    window._select(target.target_id)
    assert window.delete_action.isEnabled()
    window.delete_action.trigger()
    assert spin(app, lambda: window.controller.latest.target(target.target_id) is None)
    assert window.selected_id is None and not window.delete_action.isEnabled()
    window.undo_action.trigger()
    assert spin(app, lambda: window.controller.latest.target(target.target_id) is not None)
    back = window.controller.latest.target(target.target_id)
    assert back.name == target.name and back.position == pytest.approx(target.position)
    # Placing an object and undoing it leaves no trace, and deselects it.
    new_id = window.controller.add_object(5_000.0, 5_000.0)
    window._select(new_id)
    window.undo_action.trigger()
    assert spin(app, lambda: window.controller.latest.target(new_id) is None)
    assert window.selected_id is None


def test_loading_a_scenario_empties_the_undo_list(app, window):
    window.editor_action.trigger()
    window.controller.add_object(5_000.0, 5_000.0)
    assert window.controller.undo_stack.count() == 1
    window.controller._set_dirty(False)
    window.controller.load_scenario(str(SCENARIOS / "basic_tracking.json"))
    assert window.controller.undo_stack.count() == 0 and not window.controller.dirty


# ------------------------------------------------------------------- scopes


def test_range_profile_is_computed_only_while_the_a_scope_is_shown(app, window):
    assert spin(app, lambda: window.controller.latest.time > 0.3)
    assert window.controller.latest.range_profile is None
    window.tabs.setCurrentIndex(3)
    assert spin(app, lambda: window.controller.latest.range_profile is not None)
    spin(app, timeout=0.4)
    view = window.views["ascope"]
    xs, ys = view._trace.getData()
    profile = window.controller.latest.range_profile
    assert len(xs) > 100 and len(xs) <= len(profile.range_m) and np.all(np.isfinite(ys))
    assert xs[-1] <= window.views["ppi"].max_range_km
    assert "Pfa" in view._info.toPlainText()
    window.tabs.setCurrentIndex(0)
    spin(app, timeout=0.5)
    assert spin(app, lambda: window.controller.latest.range_profile is None)


def test_scope_image_is_written_as_png_and_svg(app, window, tmp_path):
    spin(app, timeout=0.3)
    assert window.save_scope_image(str(tmp_path / "ppi.png"))
    assert (tmp_path / "ppi.png").stat().st_size > 2000
    assert window.save_scope_image(str(tmp_path / "ppi.svg"))
    assert "<svg" in (tmp_path / "ppi.svg").read_text(encoding="utf-8")
    assert not window.save_scope_image(str(tmp_path / "no_such_folder" / "ppi.png"))


def test_transport_shows_time_progress_and_recording_time(app, window):
    bar = window.transport
    bar.set_time(75.0, 300.0)
    assert bar.clock.text() == "T+00:01:15 / 00:05:00" and bar.progress.value() == 250
    bar.set_recording(True)
    bar.set_time(87.0, 300.0)
    assert bar.record_label.text() == "REC 00:12" and bar.record_label.isVisible()
    bar.set_recording(False)
    assert not bar.record_label.isVisible()
    bar.set_time(10.0, None)
    assert bar.clock.text() == "T+00:00:10" and not bar.progress.isVisible()


def test_legend_draws_every_symbol(app):
    from radarsim.ui.main_window import _legend_pixmap

    blank = _legend_pixmap("no such symbol").toImage()
    for kind in (
        "friend", "hostile", "neutral", "unknown", "expendable", "plot", "false_plot", "tentative",
        "confirmed", "coasting", "false_target", "strobe", "radar", "fused", "fix", "selection",
    ):
        assert _legend_pixmap(kind).toImage() != blank, kind


def test_session_choices_come_back_in_a_new_window(app, window):
    window.tabs.setCurrentIndex(1)
    window._set_speed(5.0)
    window.truth_button.click()
    assert not window.views["ppi"].show_truth and not window.truth_action.isChecked()
    window.close()
    app.processEvents()
    again = MainWindow(str(SCENARIOS / "basic_tracking.json"))
    try:
        assert again.tabs.currentIndex() == 1 and again.controller.speed == 5.0
        assert not again.views["ppi"].show_truth and not again.truth_button.isChecked()
    finally:
        again.truth_button.click()
        again.tabs.setCurrentIndex(0)
        again._set_speed(1.0)
        again.close()
        app.processEvents()


# ------------------------------------------------------------------- events


def test_events_are_worded_from_their_values(app, window):
    window.controller.set_speed(10.0)
    assert spin(app, lambda: len(window.event_log.events) >= 4, timeout=20.0)
    events = window.event_log.events
    first = next(e for e in events if e.kind.value == "first_detection")
    assert describe_event(first) == first.message
    assert first.params["name"] in describe_event(first) and kind_name(first.kind) == "First detection"
    model = window.event_log.model
    assert model.rowCount() == len(events)
    window.event_log.filter.setCurrentIndex(1)  # tracks
    assert 0 < model.rowCount() < len(events)
    assert all(model.event_at(row).track_id is not None for row in range(model.rowCount()))
    # A row about a track selects it.
    row = model.rowCount() - 1
    window.event_log.table.clicked.emit(model.index(row, 2))
    assert window.selected_track_id == model.event_at(row).track_id
