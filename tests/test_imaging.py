"""ISAR and SAR images made from a scenario."""

import numpy as np
import pytest

from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario
from radarsim.physics.constants import SPEED_OF_LIGHT
from radarsim.simulation.imaging import (
    TARGET_SIZES_M,
    aspect_and_rotation,
    isar_image,
    sar_image,
    target_scatterers,
)


def _engine(name, seconds=5.0):
    engine = ScenarioLoader(resolve_scenario(name)).create_simulation_engine()
    engine.seed = 2
    for _ in range(int(seconds / engine.dt)):
        engine.step()
    return engine


def _scene(target):
    """A ground radar and one target, on a flat Earth."""
    return ScenarioLoader.from_dict(
        {
            "scenario": {"name": "imaging", "duration_seconds": 10, "update_rate_hz": 10},
            "radar": {
                "frequency_hz": 10e9, "power_watts": 100e3, "prf_hz": 1000, "pulse_width_s": 1e-6,
                "antenna": {"gain_db": 35, "beamwidth_az_deg": 1.5, "beamwidth_el_deg": 10},
                "position": {"x_m": 0, "y_m": 0, "z_m": 20},
            },
            "targets": [target],
            "simulation": {"seed": 1, "earth_curvature": False},
        }
    ).create_simulation_engine()


@pytest.mark.parametrize("target_type", [*TARGET_SIZES_M, "balloon"])
def test_scatterers_share_the_rcs_and_fill_the_size_of_the_type(target_type):
    points, amplitudes = target_scatterers(target_type, 7.5)
    assert np.sum(amplitudes**2) == pytest.approx(7.5)
    length, span = TARGET_SIZES_M.get(target_type, (15.0, 10.0))
    assert np.ptp(points[:, 0]) == pytest.approx(length, rel=0.05)
    assert np.ptp(points[:, 1]) == pytest.approx(span, rel=0.25)
    np.testing.assert_allclose(sorted(points[:, 1]), sorted(-points[:, 1]), atol=1e-9)  # symmetric
    with pytest.raises(ValueError):
        target_scatterers(target_type, 0.0)


def test_aspect_rate_is_the_line_of_sight_rate_plus_the_turn():
    radar, still = np.zeros(3), np.zeros(3)
    # 20 km due North, flying East at 200 m/s: the line of sight turns clockwise
    # at v / R, so the aspect, measured from it, turns the other way.
    ground_range, aspect, rate = aspect_and_rotation(radar, still, [0.0, 20_000.0, 3_000.0], [200.0, 0.0, 0.0])
    assert ground_range == pytest.approx(20_000.0)
    assert aspect == pytest.approx(-np.pi / 2)  # nose to the right of the line of sight
    assert rate == pytest.approx(200.0 / 20_000.0)
    # Straight at the radar: head-on, and no rotation at all.
    _, aspect, rate = aspect_and_rotation(radar, still, [0.0, 20_000.0, 0.0], [0.0, -200.0, 0.0])
    assert abs(aspect) == pytest.approx(np.pi) and rate == pytest.approx(0.0, abs=1e-12)
    # A right turn of 3 deg/s on top.
    _, _, turning = aspect_and_rotation(
        radar, still, [0.0, 20_000.0, 0.0], [0.0, -200.0, 0.0], turn_rate_rad_s=np.radians(3.0)
    )
    assert turning == pytest.approx(-np.radians(3.0))
    # A radar flying alongside at the same velocity sees no rotation.
    _, _, alongside = aspect_and_rotation(radar, [200.0, 0.0, 0.0], [0.0, 20_000.0, 0.0], [200.0, 0.0, 0.0])
    assert alongside == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        aspect_and_rotation(radar, still, [0.0, 20_000.0, 0.0], [0.0, 0.0, 0.0])


def test_isar_image_of_a_crossing_fighter():
    engine = _scene(
        {
            "name": "Crosser", "type": "fighter", "rcs_m2": 5.0,
            "initial_position": {"x_m": 0, "y_m": 15000, "z_m": 3000},
            "velocity": {"vx_mps": 250, "vy_mps": 0, "vz_mps": 0},
        }
    )
    result = isar_image(engine, engine.targets[0].target_id, bandwidth_hz=300e6)
    rotation = 250.0 / 15_000.0
    assert result.parameters["rotation_deg_s"] == pytest.approx(np.degrees(rotation), rel=1e-3)
    assert result.range_resolution_m == pytest.approx(SPEED_OF_LIGHT / 600e6)
    wavelength = SPEED_OF_LIGHT / 10e9
    assert result.cross_range_resolution_m == pytest.approx(
        wavelength / (2.0 * rotation * result.parameters["cpi_s"]), rel=1e-6
    )
    # Chosen so that the two resolutions match.
    assert result.cross_range_resolution_m == pytest.approx(result.range_resolution_m, rel=0.05)
    assert result.image_db.shape == (len(result.cross_range_axis_m), len(result.range_axis_m))
    assert result.image_db.max() == pytest.approx(0.0)
    # Broadside to the radar: 15 m of fuselage lie across the line of sight,
    # 10 m of wing along it.
    bright = np.argwhere(result.image_db > -12.0)
    across = result.cross_range_axis_m[bright[:, 0]]
    along = result.range_axis_m[bright[:, 1]]
    assert np.ptp(across) == pytest.approx(15.0, abs=2.5)
    assert np.ptp(along) == pytest.approx(10.0, abs=3.0)
    # Away from the target there is only noise, far below it.
    corner = result.image_db[:3, :3]
    assert corner.max() < -25.0
    nose = next(marker for marker in result.markers if marker.label == "nose")
    assert abs(nose.cross_range_m) == pytest.approx(7.5, abs=0.1) and abs(nose.range_m) < 0.1


def test_isar_refuses_what_cannot_be_imaged():
    inbound = _scene(
        {
            "name": "Inbound", "type": "fighter", "rcs_m2": 5.0,
            "initial_position": {"x_m": 0, "y_m": 15000, "z_m": 3000},
            "velocity": {"vx_mps": 0, "vy_mps": -250, "vz_mps": 0},
        }
    )
    with pytest.raises(ValueError, match="hardly turns"):
        isar_image(inbound, inbound.targets[0].target_id)
    with pytest.raises(ValueError, match="no target"):
        isar_image(inbound, 12345)
    hidden = _engine("naval_battlegroup")
    missile = next(t for t in hidden.targets if t.name == "Missile 1")
    with pytest.raises(ValueError, match="not in view"):
        isar_image(hidden, missile.target_id)


def test_sar_image_shows_the_reference_reflectors_where_they_stand():
    engine = _engine("basic_tracking", 1.0)
    result = sar_image(engine, centre_range_m=8_000.0, platform_speed_mps=120.0, swath_m=300.0)
    radar = engine.radar
    antenna = 0.886 * radar.wavelength / radar.beamwidth_rad
    assert result.parameters["antenna_length_m"] == pytest.approx(antenna)
    assert result.cross_range_resolution_m == pytest.approx(antenna / 2.0)
    assert result.range_resolution_m == pytest.approx(SPEED_OF_LIGHT / 300e6)
    assert result.parameters["prf_hz"] >= 1.25 * 2.0 * 120.0 / antenna
    assert "stands still" in result.notes[0]
    image = result.image_db
    assert image.shape == (len(result.cross_range_axis_m), len(result.range_axis_m))
    cross_reflectors = [m for m in result.markers if m.kind == "true" and not m.label]
    assert len(cross_reflectors) == 5
    for marker in cross_reflectors:
        row = int(np.argmin(np.abs(result.cross_range_axis_m - marker.cross_range_m)))
        column = int(np.argmin(np.abs(result.range_axis_m - marker.range_m)))
        assert image[row - 3 : row + 4, column - 3 : column + 4].max() > -3.0
    # Between the reflectors: noise, tens of dB down.
    assert np.median(image) < -40.0


def test_sar_resolves_reflectors_two_and_a_half_cells_apart():
    engine = _engine("basic_tracking", 1.0)
    result = sar_image(engine, centre_range_m=8_000.0, platform_speed_mps=120.0, swath_m=300.0)
    image, arm = result.image_db, 0.3 * 300.0
    # The pair along the track, at half an arm from the centre in both axes.
    column = int(np.argmin(np.abs(result.range_axis_m - 0.5 * arm)))
    start = int(np.argmin(np.abs(result.cross_range_axis_m - (0.5 * arm - 1.0))))
    stop = int(np.argmin(np.abs(result.cross_range_axis_m - (0.5 * arm + 2.5 * result.cross_range_resolution_m + 1.0))))
    cut = image[start:stop, column - 1 : column + 2].max(axis=1)
    peaks = [i for i in range(1, len(cut) - 1) if cut[i] > cut[i - 1] and cut[i] >= cut[i + 1] and cut[i] > -6.0]
    assert len(peaks) == 2
    assert cut[peaks[0] : peaks[1]].min() < min(cut[peaks[0]], cut[peaks[1]]) - 3.0  # a dip between


def test_moving_target_shows_displaced_along_the_track():
    engine = _scene(
        {
            "name": "Truck", "type": "ship", "rcs_m2": 400.0,
            "initial_position": {"x_m": 0, "y_m": 6000, "z_m": 0},
            "velocity": {"vx_mps": 0, "vy_mps": 2.0, "vz_mps": 0},
        }
    )
    truck = engine.targets[0]
    result = sar_image(
        engine, target_id=truck.target_id, platform_speed_mps=150.0, platform_altitude_m=2_000.0, swath_m=300.0
    )
    slant = float(np.hypot(6_000.0, 2_000.0))
    radial = 2.0 * 6_000.0 / slant
    apparent = next(m for m in result.markers if m.kind == "apparent")
    assert apparent.label == "Truck"
    assert apparent.cross_range_m == pytest.approx(-slant * radial / 150.0, rel=1e-3)
    assert any("shows" in note for note in result.notes)
    # The energy of the truck is at the apparent position, not at the true one.
    image = result.image_db

    def brightest_near(cross_range_m, half_width_m=4.0):
        rows = np.abs(result.cross_range_axis_m - cross_range_m) <= half_width_m
        columns = np.abs(result.range_axis_m) <= 6.0
        return float(image[np.ix_(rows, columns)].max())

    # The reference reflector at the scene centre stands where the truck is,
    # so compare with a clear spot the same distance on the other side.
    assert brightest_near(apparent.cross_range_m) > brightest_near(-apparent.cross_range_m) + 15.0


def test_sar_refuses_a_standing_radar_without_a_platform_and_a_scene_too_far():
    engine = _engine("basic_tracking", 1.0)
    with pytest.raises(ValueError, match="moving radar"):
        sar_image(engine, centre_range_m=8_000.0)
    with pytest.raises(ValueError, match="closer scene"):
        sar_image(engine, centre_range_m=200_000.0, platform_speed_mps=150.0)
    with pytest.raises(ValueError, match="no target"):
        sar_image(engine, target_id=999, platform_speed_mps=150.0)
    flying = _engine("close_air_combat", 1.0)
    result = sar_image(flying, centre_range_m=12_000.0, swath_m=300.0)
    assert result.parameters["platform_speed_mps"] == pytest.approx(
        float(np.hypot(*flying.radar.state.velocity[:2]))
    )
    assert not any("stands still" in note for note in result.notes)
