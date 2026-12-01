"""Recording format 2: frames go to the file and come back as they were."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("h5py")

from radarsim.io.exporter import scenario_dict  # noqa: E402
from radarsim.io.recording import (  # noqa: E402
    FORMAT_VERSION,
    Recording,
    RecordingWriter,
    default_recording_path,
    recording_version,
)
from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario  # noqa: E402
from radarsim.simulation.frame import build_frame  # noqa: E402


def _record(tmp_path, scenario, seconds, flush_every=64, stride=1):
    loader = ScenarioLoader(resolve_scenario(scenario))
    engine = loader.create_simulation_engine()
    engine.seed = 5
    path = tmp_path / f"{scenario}.h5"
    frames = []
    description = scenario_dict(engine, loader.get_config().name)
    with RecordingWriter(str(path), description, seed=engine.seed, dt=engine.dt, flush_every=flush_every) as writer:
        for step in range(int(seconds / engine.dt)):
            engine.step()
            if (step + 1) % stride == 0:
                frame = build_frame(engine, engine.dt * stride, include_rd_map=False)
                frames.append(frame)
                writer.write(frame)
    return path, frames, engine


def _same(a, b):
    """Equality of two frame dataclasses, nan equal to nan, floats to 1e-9."""
    if dataclasses.is_dataclass(a):
        assert type(a) is type(b)
        for item in dataclasses.fields(a):
            _same(getattr(a, item.name), getattr(b, item.name))
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), (a, b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            assert a is b
        elif np.isnan(a) or np.isnan(b):
            assert np.isnan(a) and np.isnan(b)
        else:
            assert a == pytest.approx(b, rel=1e-9, abs=1e-9)
    else:
        assert a == b, (a, b)


@pytest.mark.parametrize("scenario", ["f16_vs_sa6", "radar_network", "close_air_combat"])
def test_every_frame_comes_back_as_it_was_written(tmp_path, scenario):
    path, frames, _ = _record(tmp_path, scenario, 40.0, stride=3)
    assert recording_version(str(path)) == FORMAT_VERSION
    recording = Recording(str(path))
    assert recording.frame_count == len(frames)
    assert recording.duration == pytest.approx(frames[-1].time - frames[0].time)
    for index in (0, 1, len(frames) // 2, len(frames) - 1):
        original = frames[index]
        restored = recording.frame(index)
        # History is rebuilt from the frames that were written.
        strip = lambda frame: dataclasses.replace(  # noqa: E731
            frame, tracks=tuple(dataclasses.replace(t, history=()) for t in frame.tracks)
        )
        _same(strip(original), strip(restored))
    assert any(frame.tracks for frame in frames) and any(frame.plots for frame in frames)
    assert sum(len(frame.plots) for frame in frames) == len(recording.plots)
    assert sum(len(frame.events) for frame in frames) == len(recording.events)


def test_recording_carries_the_scenario_and_the_seed(tmp_path):
    path, _, engine = _record(tmp_path, "basic_tracking", 5.0)
    recording = Recording(str(path))
    assert recording.seed == 5 and recording.scenario_name == "Basic Tracking"
    assert recording.dt == pytest.approx(engine.dt)
    again = ScenarioLoader.from_dict(recording.scenario).create_simulation_engine()
    assert again.radar.frequency_hz == engine.radar.frequency_hz
    assert len(again.targets) == len(engine.targets)


def test_replaying_the_scenario_with_the_seed_gives_the_recorded_plots(tmp_path):
    path, frames, _ = _record(tmp_path, "basic_tracking", 20.0)
    recording = Recording(str(path))
    engine = ScenarioLoader.from_dict(recording.scenario).create_simulation_engine()
    engine.seed = recording.seed
    plots = []
    for _ in frames:
        engine.step()
        plots += build_frame(engine, engine.dt, include_rd_map=False).plots
    assert len(plots) == len(recording.plots) > 5
    np.testing.assert_allclose([p.range_m for p in plots], recording.plots["range_m"], rtol=1e-9)


def test_frame_at_follows_time_and_can_gather_plots_and_events(tmp_path):
    path, frames, _ = _record(tmp_path, "f16_vs_sa6", 60.0, stride=2)
    recording = Recording(str(path))
    start = frames[0].time
    assert recording.frame_at(-5.0).time == frames[0].time
    assert recording.frame_at(1e9).time == frames[-1].time
    middle = frames[len(frames) // 2]
    assert recording.frame_at(middle.time - start + 1e-6).time == middle.time
    assert recording.frame_at(middle.time - start - 1e-6).time == frames[len(frames) // 2 - 1].time

    window = recording.frame_at(40.0, plots_window_s=12.0, all_events=True)
    expected_plots = [p for f in frames for p in f.plots if window.time - 12.0 < p.time <= window.time]
    assert len(window.plots) == len(expected_plots) > 0
    expected_events = [e for f in frames for e in f.events if e.time <= window.time]
    assert [e.message for e in window.events] == [e.message for e in expected_events]
    assert len(expected_events) > 0


def test_track_history_is_rebuilt_from_the_looks_at_the_track(tmp_path):
    path, frames, _ = _record(tmp_path, "basic_tracking", 60.0)
    recording = Recording(str(path))
    original = max(frames[-1].tracks, key=lambda t: t.hits)
    restored = next(t for t in recording.frame(len(frames) - 1).tracks if t.track_id == original.track_id)
    assert len(restored.history) >= 5
    # The same points, whatever their number: the engine keeps one per look too.
    count = min(len(original.history), len(restored.history))
    np.testing.assert_allclose(restored.history[-count:], original.history[-count:], atol=1e-6)


def test_rows_reach_the_file_while_the_run_goes_on(tmp_path):
    import h5py

    engine = ScenarioLoader(resolve_scenario("basic_tracking")).create_simulation_engine()
    path = tmp_path / "stream.h5"
    writer = RecordingWriter(str(path), scenario_dict(engine), seed=1, dt=engine.dt, flush_every=10)
    for _ in range(25):
        engine.step()
        writer.write(build_frame(engine, engine.dt, include_rd_map=False))
    # Twenty frames are on disk, five are waiting; nothing piles up beyond that.
    assert writer._tables["frames"].shape[0] == 20
    assert len(writer._buffers["frames"]) == 5
    assert writer.close() == str(path)
    with h5py.File(path, "r") as handle:
        assert handle["frames"].shape[0] == 25
    with pytest.raises(ValueError):
        writer.write(build_frame(engine, engine.dt, include_rd_map=False))
    writer.close()  # closing twice is harmless


def test_tables_are_plain_arrays_for_analysis(tmp_path):
    path, frames, _ = _record(tmp_path, "basic_tracking", 30.0)
    recording = Recording(str(path))
    detected = recording.targets[recording.targets["detected"]]
    assert len(detected) == sum(t.detected for f in frames for t in f.targets) > 0
    assert set(np.unique(recording.targets["target_id"])) == {t.target_id for t in frames[0].targets}
    confirmed = recording.tracks[recording.tracks["status"] == 1]
    assert len(confirmed) > 0 and np.all(confirmed["hits"] >= 3)


def test_bad_files_are_refused_with_a_reason(tmp_path):
    import h5py

    old = tmp_path / "old.h5"
    with h5py.File(old, "w") as handle:
        handle.create_group("config")
    assert recording_version(str(old)) == 1
    with pytest.raises(ValueError, match="format 1"):
        Recording(str(old))
    empty = tmp_path / "empty.h5"
    RecordingWriter(str(empty), {"scenario": {"name": "x"}}).close()
    with pytest.raises(ValueError, match="no frames"):
        Recording(str(empty))


def test_default_path_is_made_of_the_scenario_name(tmp_path):
    path = default_recording_path(str(tmp_path), "F-16 vs SA-6 Air Defense")
    assert path.parent == tmp_path and path.suffix == ".h5"
    assert path.name.startswith("f_16_vs_sa_6_air_defense_")
    assert default_recording_path(str(tmp_path)).name.startswith("recording_")
