"""
Mean RCS: aspect profile, frequency table and the conducting sphere.

The sphere is checked against the three textbook landmarks of its Mie curve
(Rayleigh slope, first resonance, optical limit); the rest against hand values.
"""

import numpy as np
import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.physics.rcs import (
    ASPECT_PRESETS,
    AspectProfile,
    SwerlingModel,
    interpolate_rcs_table,
    sphere_rcs_m2,
)
from radarsim.simulation.engine import SimulationEngine
from radarsim.simulation.objects import Radar, Target

C = 299_792_458.0


def _normalised_sphere(ka: float) -> float:
    return sphere_rcs_m2(1.0, 2.0 * np.pi / ka) / np.pi


# -------------------------------------------------------------------- sphere


@pytest.mark.parametrize("ka", [0.01, 0.05, 0.1])
def test_sphere_follows_the_rayleigh_law_when_small(ka):
    assert _normalised_sphere(ka) == pytest.approx(9.0 * ka**4, rel=0.01)


def test_sphere_first_resonance():
    # The curve peaks at 3.65 pi a^2 for a circumference of 1.03 wavelengths.
    ka = np.linspace(0.5, 2.0, 3001)
    values = np.array([_normalised_sphere(x) for x in ka])
    assert ka[values.argmax()] == pytest.approx(1.03, abs=0.01)
    assert values.max() == pytest.approx(3.65, abs=0.01)
    # ... and dips to about 0.29 near ka = 1.75 before the oscillation dies out.
    assert values[ka > 1.2].min() == pytest.approx(0.29, abs=0.02)


@pytest.mark.parametrize("ka", [60.0, 200.0])
def test_sphere_tends_to_its_projected_area(ka):
    assert _normalised_sphere(ka) == pytest.approx(1.0, abs=0.01)


def test_sphere_series_is_converged():
    wavelength = 2.0 * np.pi / 7.3
    assert sphere_rcs_m2(1.0, wavelength) == pytest.approx(
        sphere_rcs_m2(1.0, wavelength, terms=80), rel=1e-9
    )
    with pytest.raises(ValueError):
        sphere_rcs_m2(0.0, 0.03)


# ------------------------------------------------------------ aspect, table


def test_aspect_profile_interpolates_in_decibels_and_is_symmetric():
    profile = AspectProfile((0.0, 90.0, 180.0), (0.0, 10.0, 4.0))
    assert profile.factor(0.0) == pytest.approx(1.0)
    assert profile.factor(np.radians(90.0)) == pytest.approx(10.0)
    assert profile.factor(np.radians(45.0)) == pytest.approx(10.0**0.5)
    assert profile.factor(np.radians(135.0)) == pytest.approx(10.0**0.7)
    assert profile.factor(np.radians(-90.0)) == profile.factor(np.radians(270.0)) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        AspectProfile((0.0, 90.0), (0.0,))
    with pytest.raises(ValueError):
        AspectProfile((90.0, 0.0), (0.0, 1.0))


def test_frequency_table_is_a_power_law_between_its_points():
    table = ((1e9, 1.0), (10e9, 0.01))  # falls as f^-2
    assert interpolate_rcs_table(1e9, table) == pytest.approx(1.0)
    assert interpolate_rcs_table(10 ** 9.5, table) == pytest.approx(0.1)
    assert interpolate_rcs_table(0.2e9, table) == pytest.approx(1.0)  # held outside
    assert interpolate_rcs_table(35e9, table) == pytest.approx(0.01)


def test_target_rcs_is_the_same_from_every_side_unless_given_a_profile():
    radar_position = np.zeros(3)

    def rcs(velocity, **kwargs):
        target = Target(1, np.array([0.0, 20_000.0, 3_000.0]), np.array(velocity, float), rcs_m2=2.0, **kwargs)
        return target.mean_rcs(radar_position, 10e9)

    assert rcs([0.0, -200.0, 0.0]) == rcs([200.0, 0.0, 0.0]) == 2.0
    profile = ASPECT_PRESETS["aircraft"]
    assert rcs([0.0, -200.0, 0.0], rcs_aspect=profile) == pytest.approx(2.0)  # nose-on
    assert rcs([200.0, 0.0, 0.0], rcs_aspect=profile) == pytest.approx(2.0 * 10.0**1.2)  # broadside
    assert rcs([0.0, 200.0, 0.0], rcs_aspect=profile) == pytest.approx(2.0 * 10.0**0.3)  # tail-on


def test_engine_uses_the_rcs_at_the_radar_frequency():
    def looked_at(frequency_hz, **kwargs):
        radar = Radar("r", np.array([0.0, 0.0, 10.0]), frequency_hz=frequency_hz, scan_rate_rpm=0.0)
        target = Target(
            1, np.array([0.0, 20_000.0, 3_000.0]), np.zeros(3),
            swerling_model=SwerlingModel.SWERLING_0, **kwargs,
        )
        engine = SimulationEngine(radar, [target], scan_gated_detection=False, seed=1)
        return engine.step()[0].true_rcs_m2

    table = ((0.2e9, 5.0), (10e9, 0.005))
    assert looked_at(10e9, rcs_table=table) == pytest.approx(0.005)
    assert looked_at(0.2e9, rcs_table=table) == pytest.approx(5.0)
    assert looked_at(3e9, rcs_m2=4.0) == 4.0
    # A 5 cm sphere: optical at 35 GHz, in the Rayleigh region at 150 MHz.
    assert looked_at(35e9, sphere_radius_m=0.05) == pytest.approx(np.pi * 0.05**2, rel=0.03)
    ka = 2.0 * np.pi * 0.05 * 150e6 / C
    assert looked_at(150e6, sphere_radius_m=0.05) == pytest.approx(
        9.0 * np.pi * 0.05**2 * ka**4, rel=0.03
    )


def test_target_rejects_inconsistent_rcs_descriptions():
    position = np.array([0.0, 1000.0, 100.0])
    with pytest.raises(ValueError):
        Target(1, position, rcs_table=[(1e9, 1.0)])
    with pytest.raises(ValueError):
        Target(1, position, rcs_table=[(1e9, 1.0), (2e9, -1.0)])
    with pytest.raises(ValueError):
        Target(1, position, sphere_radius_m=0.0)
    with pytest.raises(ValueError):
        Target(1, position, rcs_table=[(1e9, 1.0), (2e9, 1.0)], sphere_radius_m=0.1)


# ------------------------------------------------------------------ scenario


def test_rcs_keys_survive_a_scenario_round_trip():
    def target(name, **extra):
        return {
            "name": name,
            "initial_position": {"x_m": 0, "y_m": 30000, "z_m": 3000},
            "velocity": {"vx_mps": 0, "vy_mps": -200, "vz_mps": 0},
            **extra,
        }

    data = {
        "radar": {"position": {"x_m": 0, "y_m": 0, "z_m": 15}},
        "targets": [
            target("preset", rcs_m2=3.0, rcs_aspect="aircraft"),
            target(
                "points",
                rcs_aspect=[
                    {"aspect_deg": 180, "relative_db": 6},
                    {"aspect_deg": 0, "relative_db": 0},
                    {"aspect_deg": 90, "relative_db": 15},
                ],
            ),
            target(
                "table",
                rcs_table=[
                    {"frequency_hz": 10e9, "rcs_m2": 0.001},
                    {"frequency_hz": 0.15e9, "rcs_m2": 1.0},
                ],
            ),
            target("sphere", sphere_radius_m=0.25),
        ],
    }
    loader = ScenarioLoader.from_dict(data)
    assert loader.warnings == []
    engine = loader.create_simulation_engine()
    preset, points, table, sphere = engine.targets
    assert preset.rcs_aspect is ASPECT_PRESETS["aircraft"]
    assert points.rcs_aspect == AspectProfile((0.0, 90.0, 180.0), (0.0, 15.0, 6.0))
    assert table.rcs_table == ((0.15e9, 1.0), (10e9, 0.001))
    assert sphere.sphere_radius_m == 0.25

    exported = scenario_dict(engine)
    assert exported["targets"][0]["rcs_aspect"] == "aircraft"
    again = ScenarioLoader.from_dict(exported)
    assert again.warnings == []
    for before, after in zip(engine.targets, again.create_simulation_engine().targets):
        assert (after.rcs_aspect, after.rcs_table, after.sphere_radius_m) == (
            before.rcs_aspect, before.rcs_table, before.sphere_radius_m,
        )

    bad = dict(data, targets=[target("x", rcs_aspect="saucer")])
    with pytest.raises(ValueError, match="unknown rcs_aspect"):
        ScenarioLoader.from_dict(bad).create_simulation_engine()
