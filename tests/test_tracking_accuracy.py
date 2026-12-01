"""
The tracker inside the engine: what a plot carries, the OSPA distance, and the
scenario keys that choose the filter.
"""

import copy

import numpy as np
import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario
from radarsim.simulation.analysis import ospa_distance, tracking_accuracy, tracking_accuracy_runs
from radarsim.simulation.frame import build_frame


def _engine(name, **tracker):
    loader = ScenarioLoader(resolve_scenario(name))
    if tracker:
        data = copy.deepcopy(loader.data)
        data.setdefault("simulation", {}).setdefault("tracker", {}).update(tracker)
        loader = ScenarioLoader.from_dict(data)
    engine = loader.create_simulation_engine()
    engine.seed = 4
    return engine


# ---------------------------------------------------------------------- OSPA


def test_ospa_of_hand_worked_cases():
    assert ospa_distance([], []) == 0.0
    assert ospa_distance([(0.0, 0.0)], [], cutoff_m=500.0) == 500.0
    assert ospa_distance([], [(0.0, 0.0)], cutoff_m=500.0) == 500.0
    # One target, one track 300 m away.
    assert ospa_distance([(0.0, 0.0)], [(300.0, 0.0)], cutoff_m=500.0) == pytest.approx(300.0)
    # Farther than the cutoff costs the cutoff.
    assert ospa_distance([(0.0, 0.0)], [(9_000.0, 0.0)], cutoff_m=500.0) == pytest.approx(500.0)
    # Two targets, one track 300 m from the first: sqrt((300^2 + 500^2) / 2).
    truth = [(0.0, 0.0), (10_000.0, 0.0)]
    assert ospa_distance(truth, [(300.0, 0.0)], cutoff_m=500.0) == pytest.approx(
        np.sqrt((300.0**2 + 500.0**2) / 2.0)
    )
    # The pairing is the best one, not the order given.
    crossed = [(10_000.0, 40.0), (0.0, 30.0)]
    assert ospa_distance(truth, crossed, cutoff_m=500.0) == pytest.approx(
        np.sqrt((30.0**2 + 40.0**2) / 2.0)
    )
    assert ospa_distance(truth, crossed, cutoff_m=500.0, order=1.0) == pytest.approx(35.0)


def test_ospa_is_a_metric():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b, c = (rng.uniform(-3_000.0, 3_000.0, (rng.integers(0, 5), 2)) for _ in range(3))
        assert ospa_distance(a, b) == pytest.approx(ospa_distance(b, a))
        assert ospa_distance(a, c) <= ospa_distance(a, b) + ospa_distance(b, c) + 1e-9
        assert ospa_distance(a, a) == 0.0
    with pytest.raises(ValueError):
        ospa_distance([], [], cutoff_m=0.0)


def test_tracking_accuracy_falls_from_the_cutoff_as_tracks_form():
    result = tracking_accuracy(_engine("basic_tracking"), 60.0, cutoff_m=2_000.0)
    assert result.ospa_m[0] == pytest.approx(2_000.0)  # nothing confirmed after one scan
    settled = result.ospa_m[-3:]
    assert np.all(settled < 2_000.0)
    assert result.tracks[-1] >= 1
    assert result.mean_ospa_m == pytest.approx(np.mean(result.ospa_m))
    with pytest.raises(ValueError):
        tracking_accuracy(_engine("basic_tracking"), 0.0)


# --------------------------------------------------------------- engine plots


def test_plot_handed_to_the_tracker_carries_the_measurement_covariance():
    engine = _engine("basic_tracking")
    looks = []
    for _ in range(600):
        looks += [look for look in engine.step() if look.is_detected and look.target_id >= 0]
        if len(looks) >= 3:
            break
    look = looks[0]
    plot = engine._tracker_plot(look)
    assert plot.source_id == look.target_id
    assert plot.sensor_xy == (engine.radar.position[0], engine.radar.position[1])
    values = np.sort(np.linalg.eigvalsh(plot.covariance))
    ground_range = plot.ground_range_m
    cross_range_sigma = ground_range * look.azimuth_sigma_rad
    assert np.sqrt(values[1]) == pytest.approx(max(cross_range_sigma, plot.range_sigma_m), rel=0.02)
    assert np.sqrt(values[0]) == pytest.approx(min(cross_range_sigma, plot.range_sigma_m), rel=0.02)
    # The long axis of the ellipse lies across the line of sight.
    line_of_sight = np.array([np.sin(plot.azimuth_rad), np.cos(plot.azimuth_rad)])
    along = line_of_sight @ plot.covariance @ line_of_sight
    assert along == pytest.approx(plot.range_sigma_m**2, rel=0.05)


def test_tracks_in_the_frame_report_quality_and_the_filter_in_use():
    engine = _engine("basic_tracking", filter="imm")
    assert engine.track_manager.filter_type == "imm"
    for _ in range(int(40.0 / engine.dt)):
        engine.step()
    frame = build_frame(engine, engine.dt, include_rd_map=False)
    tracks = engine.track_manager.get_confirmed_tracks()
    assert tracks
    assert all(0.0 < track.quality <= 1.0 for track in tracks)
    assert all(track.turn_probability is not None for track in tracks)
    established = [track for track in frame.tracks if track.status != "tentative"]
    assert established and all(track.turn_probability is not None for track in established)
    assert all(0.0 < track.quality <= 1.0 for track in established)


# ------------------------------------------------------------- scenario keys


def test_tracker_keys_survive_export_and_reload():
    engine = _engine("basic_tracking", filter="ekf", association="pda", confirm_hits=2, confirm_window=4)
    manager = engine.track_manager
    assert (manager.filter_type, manager.association) == ("ekf", "pda")
    assert (manager.confirm_hits, manager.confirm_window) == (2, 4)
    exported = scenario_dict(engine)["simulation"]["tracker"]
    assert exported["filter"] == "ekf" and exported["association"] == "pda"
    assert exported["confirm_window"] == 4
    again = ScenarioLoader.from_dict(scenario_dict(engine)).create_simulation_engine()
    assert again.track_manager.filter_type == "ekf"
    assert again.track_manager.association == "pda"
    assert again.track_manager.confirm_window == 4


@pytest.mark.parametrize(
    "tracker",
    [{"filter": "particle"}, {"association": "mht"}, {"confirm_hits": 3, "confirm_window": 2}],
)
def test_invalid_tracker_keys_are_rejected(tracker):
    with pytest.raises(ValueError):
        _engine("basic_tracking", **tracker)


@pytest.mark.parametrize("filter_type", ["kalman", "ekf", "imm"])
def test_every_filter_tracks_the_basic_scenario(filter_type):
    result = tracking_accuracy(_engine("basic_tracking", filter=filter_type), 80.0, cutoff_m=2_000.0)
    assert result.tracks[-1] == result.targets[-1]
    assert result.ospa_m[-1] < 600.0


# ------------------------------------------------------------- repeated runs


def test_repeated_runs_average_the_single_runs():
    engine = _engine("basic_tracking")
    runs = tracking_accuracy_runs(engine, runs=3, duration_s=40.0, cutoff_m=1500.0, seed=11)
    singles = []
    for seed in (11, 12, 13):
        trial = copy.deepcopy(engine)
        trial.seed = seed
        trial.reset()
        singles.append(tracking_accuracy(trial, 40.0, 1500.0).ospa_m)
    np.testing.assert_allclose(runs.mean_ospa_m, np.mean(singles, axis=0))
    assert runs.runs == 3
    assert np.all(runs.low_ospa_m <= runs.mean_ospa_m + 1e-9)
    assert np.all(runs.mean_ospa_m <= runs.high_ospa_m + 1e-9)
    assert np.all(runs.high_ospa_m <= 1500.0)
    assert runs.mean_ospa_m_overall == pytest.approx(float(np.mean(runs.mean_ospa_m)))


def test_repeated_runs_leave_the_engine_where_it_was():
    engine = _engine("basic_tracking")
    for _ in range(50):
        engine.step(0.05)
    time_before, frames_before = engine.current_time, engine._frame_count
    seen = []
    tracking_accuracy_runs(engine, runs=2, duration_s=20.0, progress=lambda done, total: seen.append((done, total)))
    assert (engine.current_time, engine._frame_count) == (time_before, frames_before)
    assert seen == [(1, 2), (2, 2)]


def test_repeated_runs_need_a_run():
    with pytest.raises(ValueError):
        tracking_accuracy_runs(_engine("basic_tracking"), runs=0)
