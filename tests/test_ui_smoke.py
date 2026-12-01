"""Desktop interface: construction, scenario loading, views, panels and editor."""

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import QSettings  # noqa: E402

from radarsim.ui.main_window import MainWindow, ensure_application  # noqa: E402

SCENARIOS = Path(__file__).parents[1] / "radarsim" / "scenarios"


@pytest.fixture(scope="module")
def app():
    # Settings live in the sandbox set up by conftest.py, never in the user's own.
    QSettings("RadarSim", "RadarSim").clear()
    application = ensure_application()
    yield application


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
    win.show()
    assert spin(app, lambda: win.controller.latest is not None)
    yield win
    win.close()
    app.processEvents()


def test_window_runs_a_scenario(app, window):
    assert window.controller.config.name == "Basic Tracking"
    first = window.controller.latest.time
    assert spin(app, lambda: window.controller.latest.time > first + 0.5)
    assert window.header.mode.text() == "LIVE"


def test_every_view_renders(app, window):
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        spin(app, timeout=0.3)
    window.tabs.setCurrentIndex(0)


@pytest.mark.parametrize("name", sorted(p.name for p in SCENARIOS.glob("*.*")))
def test_all_scenarios_load_and_keep_their_radar(app, window, name):
    assert window.controller.load_scenario(str(SCENARIOS / name))
    assert spin(app, lambda: window.controller.latest is not None)
    shown = window.settings_panel.frequency.value() * 1e9
    actual = window.controller.call(lambda engine: engine.radar.frequency_hz)
    assert shown == pytest.approx(actual, rel=1e-3)


def test_settings_change_the_engine(app, window):
    window.settings_panel.power.setValue(250.0)  # kW
    window.settings_panel.mti.click()
    assert spin(app, lambda: window.controller.call(lambda e: e.radar.power_watts) == 250e3)
    assert window.controller.call(lambda e: e.mti_enabled) is True


def test_selection_fills_inspector(app, window):
    target_id = window.controller.latest.targets[0].target_id
    window._select(target_id)
    spin(app, timeout=0.5)
    assert window.inspector._name.text().startswith("Target 1")


def test_pause_step_and_restart(app, window):
    window.controller.pause()
    assert spin(app, lambda: window.controller.paused)
    paused_at = window.controller.call(lambda e: e.current_time)
    spin(app, timeout=0.3)
    assert window.controller.call(lambda e: e.current_time) == paused_at
    window.controller.step()
    assert spin(app, lambda: window.controller.call(lambda e: e.current_time) > paused_at)
    window._restart()
    assert spin(app, lambda: window.controller.latest is not None and window.controller.latest.time < 0.5)


def test_editor_adds_edits_saves_and_reloads(app, window, tmp_path):
    window.editor_action.trigger()
    target_id = window.controller.add_object(20_000.0, 30_000.0)
    window.controller.edit_object(target_id, {"name": "Raider", "speed_mps": 300.0, "heading_deg": 90.0})
    spin(app, timeout=0.3)
    path = tmp_path / "edited.yaml"
    assert window.controller.export_scenario(str(path), "Edited")
    window.editor_action.trigger()
    assert window.controller.load_scenario(str(path))
    raider = window.controller.call(lambda e: next(t for t in e.targets if t.name == "Raider"))
    assert raider.velocity[0] == pytest.approx(300.0)
    assert raider.position[0] == pytest.approx(20_000.0)


def test_report_export(app, window, tmp_path):
    spin(app, timeout=1.0)
    path = tmp_path / "report.json"
    assert window.controller.export_report(str(path))
    assert '"objects"' in path.read_text(encoding="utf-8")


def test_bad_scenario_keeps_current_run(app, window, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("simulation: {pfa: 5}\n", encoding="utf-8")
    engine = window.controller.engine
    assert window.controller.load_scenario(str(bad)) is False
    assert window.controller.engine is engine
    assert window.controller.thread.isRunning()


def test_recording_and_replay(app, window):
    from radarsim.io.recording import Recording

    window.controller.set_speed(10.0)
    window.controller.start_recording()
    start = window.controller.latest.time
    assert spin(app, lambda: window.controller.latest.time > start + 15.0, timeout=20.0)
    live = window.controller.latest
    path = window.controller.stop_recording()
    window.controller.set_speed(1.0)
    assert path and Path(path).exists() and Path(path).name.startswith("basic_tracking_")
    recording = Recording(path)
    assert recording.scenario_name == "Basic Tracking" and len(recording.plots) > 0

    assert window.controller.open_replay(path)
    assert spin(app, lambda: window.controller.replaying and window.controller.latest.targets)
    # The replay shows what the radar showed: its plots and its tracks.
    window.controller.seek(recording.duration)
    # The frame of the jump itself carries the plots of the last seconds; a
    # frame of the replay timer after it would only have what is new.
    jump = window.controller.latest
    assert jump.time == pytest.approx(recording.times[-1])
    assert jump.plots
    assert spin(app, lambda: window.controller.latest.time == pytest.approx(recording.times[-1]))
    last = window.controller.latest
    assert last.tracks and len(last.tracks) == len(recording.frame(recording.frame_count - 1).tracks)
    assert {t.name for t in last.targets} == {t.name for t in live.targets}
    window.controller.seek(0.0)
    assert spin(app, lambda: window.controller.latest.time == pytest.approx(recording.times[0]))
    window.controller.close_replay()
    assert not window.controller.replaying


def test_a_recording_with_nothing_in_it_leaves_no_file(app, window):
    window.controller.pause()
    spin(app, timeout=0.3)
    before = set(window.controller.output_dir.glob("*.h5"))
    window.controller.start_recording()
    assert window.controller.stop_recording() is None
    assert set(window.controller.output_dir.glob("*.h5")) == before
    window.controller.play()


def test_network_scenario_shows_the_other_radar_and_switches_between_them(app, window):
    assert window.controller.load_scenario(str(SCENARIOS / "radar_network.yaml"))
    window.controller.set_speed(8.0)
    def picture():
        frame = window.controller.latest
        return None if frame is None else frame.network

    assert spin(app, lambda: picture() is not None)
    assert spin(app, lambda: picture() is not None and bool(picture().jammer_fixes), timeout=20.0)
    network = window.controller.latest.network
    assert network.names == ("North site", "South site") and network.viewed == 0
    assert [other.name for other in network.others] == ["South site"]
    assert spin(app, lambda: window.header.radar_choice.isVisible())
    assert window.header.radar_choice.count() == 2

    window.header.radar_choice.setCurrentIndex(1)
    assert spin(app, lambda: picture() is not None and picture().viewed == 1)
    assert window.controller.latest.radar.name == "South site"
    assert window.controller.latest.network.viewed == 1
    assert spin(app, lambda: window.settings_panel.frequency.value() == pytest.approx(3.1))
    # A radar setting goes to the radar on display, the weather to both.
    window.controller.set_radar(power_watts=123e3)
    window.controller.set_engine(rain_rate_mm_hr=4.0)
    powers = window.controller.call(lambda e: [m.radar.power_watts for m in e.network_engines])
    rain = window.controller.call(lambda e: [m.rain_rate_mm_hr for m in e.network_engines])
    assert powers == [400e3, 123e3] and rain == [4.0, 4.0]

    assert window.controller.load_scenario(str(SCENARIOS / "basic_tracking.json"))
    assert spin(app, lambda: window.controller.latest is not None and picture() is None)
    assert spin(app, lambda: not window.header.radar_choice.isVisible())


def test_every_view_takes_frames_with_plots(app, window):
    # The window hands each frame with detections to every view, shown or not.
    frame = window.controller.latest
    for view in window.views.values():
        view.ingest(frame)
        view.reset()


def test_imaging_window_makes_an_isar_and_a_sar_image(app, window):
    assert window.controller.load_scenario(str(SCENARIOS / "close_air_combat.yaml"))
    assert spin(app, lambda: window.controller.latest is not None and window.controller.latest.time > 1.0)
    window._open_imaging()
    imaging = window._imaging
    assert imaging.isVisible()
    imaging.compute()
    assert "Select an object" in imaging.summary.text()

    bandit = window.controller.latest.targets[0]
    window._select(bandit.target_id)
    imaging.compute()
    assert spin(app, lambda: imaging.result is not None, timeout=20.0)
    assert imaging.result.kind == "isar" and imaging.result.title == bandit.name
    assert "Resolution" in imaging.summary.text()

    imaging.mode.set_value("sar")
    imaging._set_mode("sar")
    imaging.swath.setValue(200)
    imaging.result = None
    imaging.compute()
    assert spin(app, lambda: imaging.result is not None, timeout=40.0)
    assert imaging.result.kind == "sar"
    assert imaging.run.isEnabled()
    imaging.close()


def test_number_fields_have_room_for_their_number(app, window):
    from radarsim.ui.widgets import NumberField

    fields = [f for f in window.findChildren(NumberField) if f.isVisible()]
    assert len(fields) >= 9
    for field in fields:
        assert field.lineEdit().width() > 0.6 * field.width(), field.text()
