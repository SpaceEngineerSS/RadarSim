"""Waypoint routes: turns at the stated load factor, points taken in order."""

import numpy as np
import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.simulation.frame import build_frame
from radarsim.simulation.objects import MotionModel, Target, route_step

G = 9.80665
SPEED = 250.0
DT = 0.05


def _target(waypoints, load_factor=3.0, position=(0.0, 0.0, 3000.0), velocity=(0.0, SPEED, 0.0)):
    return Target(
        target_id=1,
        position=np.array(position),
        velocity=np.array(velocity),
        motion_model=MotionModel.ROUTE,
        waypoints=waypoints,
        load_factor_g=load_factor,
    )


def _fly(target, seconds):
    track = []
    for _ in range(int(round(seconds / DT))):
        target.update(DT)
        track.append((target.position.copy(), target.velocity.copy(), target.waypoint_index))
    return track


def test_turn_rate_is_that_of_a_level_turn_at_the_load_factor():
    """omega = g sqrt(n^2 - 1) / V; at 250 m/s and 3 g that is 6.36 deg/s."""
    target = _target([(40_000.0, 0.0, 3000.0)])  # due east: a 90-degree right turn
    track = _fly(target, 6.0)
    headings = np.unwrap([np.arctan2(v[0], v[1]) for _, v, _ in track])
    rate = np.diff(headings) / DT
    expected = G * np.sqrt(3.0**2 - 1.0) / SPEED
    assert np.degrees(expected) == pytest.approx(6.357, abs=0.001)
    np.testing.assert_allclose(rate[:100], expected, rtol=1e-9)
    # ... which is a radius of V / omega.
    radius = SPEED / expected
    centre = np.array([radius, 0.0])
    distances = [np.hypot(*(p[:2] - centre)) for p, _, _ in track[:100]]
    np.testing.assert_allclose(distances, radius, rtol=1e-9)


def test_ground_speed_stays_what_it_was():
    target = _target([(20_000.0, 10_000.0, 3000.0), (0.0, 30_000.0, 3000.0), (-20_000.0, 0.0, 3000.0)])
    for _, velocity, _ in _fly(target, 400.0):
        assert np.hypot(velocity[0], velocity[1]) == pytest.approx(SPEED, rel=1e-9)


def test_waypoints_are_taken_in_order_within_a_turn_radius():
    waypoints = [(20_000.0, 10_000.0, 3000.0), (0.0, 30_000.0, 3000.0), (-20_000.0, 0.0, 3000.0)]
    target = _target(waypoints)
    track = _fly(target, 500.0)
    radius = SPEED / (G * np.sqrt(8.0) / SPEED)
    indices = [index for _, _, index in track]
    assert indices == sorted(indices) and indices[-1] == 3
    for number, waypoint in enumerate(waypoints):
        reached = next(step for step, index in enumerate(indices) if index > number)
        miss = np.hypot(*(track[reached][0][:2] - np.array(waypoint[:2])))
        assert miss <= radius + SPEED * DT
    # After the last point: straight and level on the heading it arrived with.
    _, velocity_a, _ = track[-200]
    _, velocity_b, _ = track[-1]
    np.testing.assert_allclose(velocity_a, velocity_b, atol=1e-9)
    assert velocity_b[2] == 0.0


def test_a_waypoint_inside_the_turn_circle_is_not_circled_for_ever():
    radius = SPEED / (G * np.sqrt(8.0) / SPEED)
    target = _target([(0.6 * radius, 0.3 * radius, 3000.0), (0.0, 50_000.0, 3000.0)])
    track = _fly(target, 300.0)
    assert track[-1][2] == 2
    headings = np.unwrap([np.arctan2(v[0], v[1]) for _, v, _ in track])
    assert abs(headings[-1] - headings[0]) < 2.0 * np.pi  # less than one full circle


def test_it_climbs_to_the_height_of_the_waypoint_and_no_steeper_than_a_fifth_of_its_speed():
    target = _target([(0.0, 60_000.0, 9000.0)])
    track = _fly(target, 240.0)
    climb = [v[2] for _, v, _ in track]
    assert max(climb) <= 0.2 * SPEED + 1e-9 and min(climb) >= 0.0
    arrival = next(p for p, _, index in track if index == 1)
    assert arrival[2] == pytest.approx(9000.0, abs=450.0)  # one turn radius short of the point
    steep = _target([(0.0, 5_000.0, 9000.0)])
    assert max(v[2] for _, v, _ in _fly(steep, 10.0)) == pytest.approx(0.2 * SPEED)


def test_a_gentler_load_factor_turns_wider():
    def radius(load_factor):
        target = _target([(60_000.0, 0.0, 3000.0)], load_factor)
        track = _fly(target, 5.0)
        headings = np.unwrap([np.arctan2(v[0], v[1]) for _, v, _ in track])
        return SPEED / ((headings[-1] - headings[0]) / (5.0 - DT))

    assert radius(2.0) / radius(6.0) == pytest.approx(np.sqrt(35.0 / 3.0), rel=1e-6)


def test_an_object_that_stands_still_or_has_no_route_left_is_not_turned():
    position, velocity = np.array([0.0, 0.0, 100.0]), np.zeros(3)
    new_position, new_velocity, index = route_step(position, velocity, [np.ones(3)], 0, 3.0, 1.0)
    np.testing.assert_array_equal(new_position, position)
    assert index == 0
    with pytest.raises(ValueError, match="load_factor_g"):
        _target([(1.0, 1.0, 1.0)], load_factor=1.0)
    with pytest.raises(ValueError, match="waypoint"):
        _target([(1.0, 1.0)])


SCENARIO = {
    "scenario": {"name": "Route", "duration_seconds": 300},
    "radar": {"frequency_hz": 3e9, "power_watts": 200e3, "prf_hz": 1000, "pulse_width_s": 1e-6},
    "targets": [
        {
            "name": "Patrol",
            "initial_position": {"x_m": 0, "y_m": 30_000, "z_m": 4000},
            "velocity": {"vx_mps": 200, "vy_mps": 0, "vz_mps": 0},
            "waypoints": [
                {"x_m": 20_000, "y_m": 30_000, "z_m": 4000},
                {"x_m": 20_000, "y_m": 50_000, "z_m": 6000},
            ],
            "load_factor_g": 2.5,
        }
    ],
    "ecm": {
        "decoys": [{"name": "Decoy", "deployed_by": "Patrol", "deploy_time_s": 150.0, "rcs_m2": 5.0}]
    },
}


def test_scenario_route_round_trip_and_reset():
    engine = ScenarioLoader.from_dict(SCENARIO).create_simulation_engine()
    patrol = engine.targets[0]
    assert patrol.motion_model is MotionModel.ROUTE and patrol.load_factor_g == 2.5
    assert len(patrol.waypoints) == 2
    description = scenario_dict(engine, "Route")
    assert description["targets"][0]["waypoints"][1] == {"x_m": 20_000.0, "y_m": 50_000.0, "z_m": 6000.0}
    again = ScenarioLoader.from_dict(description).create_simulation_engine()
    np.testing.assert_array_equal(again.targets[0].waypoints, patrol.waypoints)

    frame = build_frame(engine, engine.dt)
    assert len(frame.targets[0].waypoints) == 2
    for _ in range(int(120.0 / engine.dt)):
        engine.step()
    assert patrol.waypoint_index == 1
    assert len(build_frame(engine, engine.dt).targets[0].waypoints) == 1
    engine.reset()
    assert patrol.waypoint_index == 0
    np.testing.assert_allclose(patrol.position, [0.0, 30_000.0, 4000.0])


def test_expendable_is_released_where_the_route_has_taken_its_carrier():
    engine = ScenarioLoader.from_dict(SCENARIO).create_simulation_engine()
    decoy = next(t for t in engine.targets if t.name == "Decoy")
    for _ in range(int(round(150.0 / engine.dt))):
        engine.step()
    carrier = engine.targets[0]
    # The loader flew the route in its own steps: the two agree to a few metres.
    assert np.linalg.norm(decoy.state.position - carrier.position) < 60.0


def test_routes_and_fixed_turns_do_not_mix():
    bad = {**SCENARIO, "targets": [{**SCENARIO["targets"][0], "turn_rate_deg_s": 2.0}]}
    with pytest.raises(ValueError, match="waypoints cannot be combined"):
        ScenarioLoader.from_dict(bad)
