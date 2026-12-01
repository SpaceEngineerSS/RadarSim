"""
Several radars on one scene: shared targets, fused tracks with lasting numbers,
jammers located by crossing bearings, and the ghosts two radars cannot resolve.
"""

import copy

import numpy as np
import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario
from radarsim.physics.geometry import azimuth_from_enu
from radarsim.simulation.events import EventKind
from radarsim.simulation.network_manager import (
    NetworkManager,
    NetworkTrack,
    StrobeReport,
    StrobeTriangulator,
)


def _network(seconds=0.0, **changes):
    data = copy.deepcopy(ScenarioLoader(resolve_scenario("radar_network")).data)
    data.update(changes)
    engine = ScenarioLoader.from_dict(data).create_simulation_engine()
    for _ in range(int(round(seconds / engine.dt))):
        engine.step()
    return engine


def _strobe(node, radar_xy, point, sigma=0.002, error=0.0):
    bearing = azimuth_from_enu(point[0] - radar_xy[0], point[1] - radar_xy[1]) + error
    return StrobeReport(node, np.array(radar_xy, dtype=float), bearing, 0.0, bearing_sigma_rad=sigma)


# -------------------------------------------------------------------- engine


def test_peers_share_the_targets_and_the_clock_of_the_leader():
    engine = _network(5.0)
    (peer,) = engine.peers
    assert [e.radar.radar_id for e in engine.network_engines] == ["North site", "South site"]
    assert peer.targets is engine.targets
    assert peer.current_time == pytest.approx(engine.current_time)
    assert peer.leader is engine and peer.ecm_active == engine.ecm_active
    # Targets moved once per step, not once per radar.
    jammer = engine.targets[0]
    assert jammer.position[1] == pytest.approx(8_000.0 - 120.0 * 5.0, abs=1e-6)
    # Each receiver has its own noise.
    assert peer.seed == engine.seed + 1


def test_both_sites_track_the_strikers_and_the_fused_tracks_keep_their_numbers():
    engine = _network(45.0)
    both = [track for track in engine.fused_tracks if len(set(track.source_nodes)) == 2]
    assert len(both) >= 2
    numbers = {}
    for striker in engine.targets[1:]:
        nearest = min(both, key=lambda f: np.hypot(*(f.state[:2] - striker.position[:2])))
        assert np.hypot(*(nearest.state[:2] - striker.position[:2])) < 400.0
        numbers[striker.name] = nearest.fused_id
    for _ in range(int(30.0 / engine.dt)):
        engine.step()
    for striker in engine.targets[1:]:
        nearest = min(engine.fused_tracks, key=lambda f: np.hypot(*(f.state[:2] - striker.position[:2])))
        assert nearest.fused_id == numbers[striker.name]


def test_jammer_is_located_by_crossing_bearings_within_its_stated_error():
    engine = _network(20.0)
    jammer = engine.targets[0]
    misses, sigmas = [], []
    for step in range(int(80.0 / engine.dt)):
        engine.step()
        if step % 40 == 0 and engine.jammer_fixes:
            (fix,) = engine.jammer_fixes
            assert not fix.ambiguous and set(fix.node_ids) == {"North site", "South site"}
            misses.append(np.hypot(*(fix.position - jammer.position[:2])))
            sigmas.append(fix.sigma_m)
    assert len(misses) > 30
    # The bearings of the two sites are up to one revolution (6 s) apart, in
    # which the jammer flies 720 m: that adds to the error of the bearings.
    assert np.sqrt(np.mean(np.square(misses))) < np.mean(sigmas) + 720.0
    assert np.mean(sigmas) < 1_500.0
    located = [event for event in engine.event_log if event.kind == EventKind.JAMMER_LOCATED]
    assert len(located) == 1


def test_no_strobe_without_a_jammer_and_reset_clears_the_picture():
    engine = _network(30.0)
    assert engine.jammer_fixes and engine.fused_tracks
    engine.set_ecm_mode(False)
    for _ in range(int(15.0 / engine.dt)):
        engine.step()
    assert engine.peers[0].ecm_active is False
    assert engine.jammer_fixes == []
    engine.reset()
    assert engine.current_time == 0.0 and engine.peers[0].current_time == 0.0
    assert engine.fused_tracks == [] and engine.jammer_fixes == []
    assert engine.peers[0].tracks == []
    assert engine.targets[0].position[1] == pytest.approx(8_000.0)


def test_network_run_is_reproducible_and_survives_export():
    first, second = _network(25.0), _network(25.0)
    assert [np.round(t.state, 6).tolist() for t in first.fused_tracks] == [
        np.round(t.state, 6).tolist() for t in second.fused_tracks
    ]
    exported = scenario_dict(first)
    assert "radar" not in exported and len(exported["radars"]) == 2
    assert exported["network"]["link_delay_ms"] == pytest.approx(200.0)
    again = ScenarioLoader.from_dict(exported).create_simulation_engine()
    assert [e.radar.radar_id for e in again.network_engines] == ["North site", "South site"]
    assert again.peers[0].radar.frequency_hz == pytest.approx(3.1e9)


def test_a_target_added_to_the_leader_is_seen_by_every_radar():
    engine = _network(1.0)
    template = copy.deepcopy(engine.targets[1])
    template.target_id = 99
    template.name = "Late arrival"
    engine.add_target(template)
    engine.step()
    assert 99 in engine.peers[0].state.targets
    engine.targets = [t for t in engine.targets if t.target_id != 99]
    engine.state.remove_target(99)
    engine.step()
    assert 99 not in engine.peers[0].state.targets


def test_invalid_networks_are_rejected():
    data = ScenarioLoader(resolve_scenario("radar_network")).data
    twin = copy.deepcopy(data)
    twin["radars"][1]["name"] = "North site"
    with pytest.raises(ValueError, match="own name"):
        ScenarioLoader.from_dict(twin)
    both = copy.deepcopy(data)
    both["radar"] = both["radars"][0]
    with pytest.raises(ValueError, match="not both"):
        ScenarioLoader.from_dict(both)
    engine = _network()
    with pytest.raises(ValueError):
        engine.add_peer(engine)
    with pytest.raises(ValueError):
        _network().add_peer(engine.peers[0])


def test_single_radar_scenarios_have_no_network():
    engine = ScenarioLoader(resolve_scenario("basic_tracking")).create_simulation_engine()
    for _ in range(50):
        engine.step()
    assert engine.network is None and engine.peers == [] and engine.strobes == []
    assert engine.fused_tracks == [] and engine.jammer_fixes == []


# ----------------------------------------------------------------- bearings


def test_fix_covariance_is_range_times_bearing_error_at_a_right_angle():
    point = (40_000.0, 40_000.0)
    strobes = [_strobe("A", (0.0, 40_000.0), point), _strobe("B", (40_000.0, 0.0), point)]
    covariance = StrobeTriangulator.position_covariance(strobes, np.array(point))
    np.testing.assert_allclose(covariance, np.eye(2) * (40_000.0 * 0.002) ** 2, rtol=1e-9, atol=1e-6)
    # A shallow crossing stretches the fix along the bearings.
    far = (400_000.0, 20_000.0)
    shallow = [_strobe("A", (0.0, 0.0), far), _strobe("B", (0.0, 40_000.0), far)]
    stretched = np.sqrt(np.linalg.eigvalsh(StrobeTriangulator.position_covariance(shallow, np.array(far))))
    assert stretched[1] > 10.0 * stretched[0]
    parallel = [_strobe("A", (0.0, 0.0), (0.0, 1e5)), _strobe("B", (10.0, 0.0), (10.0, 1e5))]
    unknown = StrobeTriangulator.position_covariance(parallel, np.array([5.0, 1e5]))
    assert unknown[1, 1] > (1_000_000.0) ** 2  # along the bearings: anywhere


def test_monte_carlo_fix_errors_match_the_stated_covariance():
    rng = np.random.default_rng(2)
    point, sites = np.array([90_000.0, 10_000.0]), {"A": (0.0, 30_000.0), "B": (0.0, -30_000.0)}
    normalised = []
    for _ in range(2_000):
        strobes = [_strobe(n, xy, point, 0.003, 0.003 * rng.standard_normal()) for n, xy in sites.items()]
        ((position, _, members, ambiguous),) = StrobeTriangulator.locate(strobes)
        covariance = StrobeTriangulator.position_covariance(members, position)
        error = position - point
        normalised.append(error @ np.linalg.solve(covariance, error))
        assert not ambiguous
    assert np.mean(normalised) == pytest.approx(2.0, abs=0.2)


def test_two_radars_cannot_tell_two_jammers_from_their_ghosts():
    jammers = [(80_000.0, 20_000.0), (90_000.0, -15_000.0)]
    sites = {"A": (0.0, 30_000.0), "B": (0.0, -30_000.0)}
    strobes = [_strobe(n, xy, j) for n, xy in sites.items() for j in jammers]
    fixes = StrobeTriangulator.locate(strobes)
    assert len(fixes) == 4 and all(ambiguous for *_, ambiguous in fixes)
    for jammer in jammers:
        assert min(np.hypot(*(position - jammer)) for position, *_ in fixes) < 1.0


def test_a_third_radar_removes_the_ghosts():
    jammers = [(80_000.0, 20_000.0), (90_000.0, -15_000.0)]
    sites = {"A": (0.0, 30_000.0), "B": (0.0, -30_000.0), "C": (40_000.0, 60_000.0)}
    rng = np.random.default_rng(4)
    strobes = [
        _strobe(n, xy, j, 0.002, 0.002 * rng.standard_normal()) for n, xy in sites.items() for j in jammers
    ]
    fixes = StrobeTriangulator.locate(strobes)
    assert len(fixes) == 2 and not any(ambiguous for *_, ambiguous in fixes)
    for position, residual, members, _ in fixes:
        assert len({member.node_id for member in members}) == 3
        assert min(np.hypot(*(position - jammer)) for jammer in jammers) < 800.0
        assert residual < 400.0


def test_bearings_that_cross_behind_a_radar_are_no_fix():
    diverging = [
        StrobeReport("A", np.array([0.0, 0.0]), np.radians(80.0), 0.0),
        StrobeReport("B", np.array([0.0, 10_000.0]), np.radians(60.0), 0.0),
    ]
    assert StrobeTriangulator.locate(diverging) == []
    same_site = [_strobe("A", (0.0, 0.0), (5e4, 0.0)), _strobe("A", (0.0, 0.0), (0.0, 5e4))]
    assert StrobeTriangulator.locate(same_site) == []


def test_fused_track_number_outlives_a_source_track():
    manager = NetworkManager(link_delay_ms=0.0)
    for name in ("A", "B"):
        manager.register_node(name, np.zeros(2))
    covariance = np.diag([100.0, 100.0, 4.0, 4.0])

    def submit(node, local_id, x, now):
        track = NetworkTrack(f"{node}:{local_id}", node, np.array([x, 0.0, 10.0, 0.0]), covariance, now)
        manager.submit_tracks(node, [track], now)

    submit("A", 1, 1_000.0, 0.0)
    submit("B", 7, 1_005.0, 0.0)
    (fused,) = manager.fuse(0.0)
    number = fused.fused_id
    # Site A renumbers its track; B still holds the aircraft.
    submit("A", 2, 1_010.0, 1.0)
    submit("B", 7, 1_015.0, 1.0)
    (fused,) = manager.fuse(1.0)
    assert fused.fused_id == number and sorted(fused.source_nodes) == ["A", "B"]
    # Only A is left.
    manager.submit_tracks("B", [], 2.0)
    submit("A", 2, 1_020.0, 2.0)
    (fused,) = manager.fuse(2.0)
    assert fused.fused_id == number and fused.source_nodes == ["A"]
    # A second aircraft gets a number of its own.
    track_far = NetworkTrack("B:9", "B", np.array([50_000.0, 0.0, 0.0, 0.0]), covariance, 3.0)
    manager.submit_tracks("B", [track_far], 3.0)
    submit("A", 2, 1_030.0, 3.0)
    assert sorted(f.fused_id for f in manager.fuse(3.0)) == [number, number + 1]
    manager.reset()
    assert manager.fused_tracks == [] and manager.fuse(4.0) == []


@pytest.mark.parametrize("correlation", [-0.95, -0.5, 0.0, 0.5, 0.95])
def test_covariance_intersection_never_understates_the_error_whatever_the_correlation(correlation):
    # Two estimates with a cross-covariance the fusion is not told. The error
    # of x = K1 x1 + K2 x2 has the covariance written out below; the stated
    # one may not be smaller in any direction.
    from scipy.linalg import sqrtm

    from radarsim.simulation.network_manager import CovarianceIntersection

    p1 = np.array([[900.0, 200.0], [200.0, 250000.0]])  # good in x, poor in y
    p2 = np.array([[160000.0, -300.0], [-300.0, 400.0]])  # the other way round
    cross = correlation * np.real(sqrtm(p1)) @ np.real(sqrtm(p2))
    _, stated, omega = CovarianceIntersection.fuse_two(np.zeros(2), p1, np.zeros(2), p2)
    k1 = omega * stated @ np.linalg.inv(p1)
    k2 = (1.0 - omega) * stated @ np.linalg.inv(p2)
    actual = k1 @ p1 @ k1.T + k2 @ p2 @ k2.T + k1 @ cross @ k2.T + k2 @ cross.T @ k1.T
    assert np.linalg.eigvalsh(stated - actual).min() >= -1e-6 * np.trace(stated)
    # Complementary geometry: the fused estimate is better than either source.
    assert np.trace(stated) < min(np.trace(p1), np.trace(p2))
