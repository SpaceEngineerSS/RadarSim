"""
The dwell-level detection chain of the engine.

Each test sets up a geometry in which one effect can be isolated and compares
the engine's number with a value worked out independently: a closed form, the
radar equation by hand, or a count with a known Poisson mean.
"""

import numpy as np
import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.physics.dwell import (
    binary_integration_pd,
    first_blind_speed_mps,
    independent_samples,
    integration_improvement_factor,
    optimum_binary_m,
    unambiguous_range_m,
)
from radarsim.physics.ecm import ECMSimulator
from radarsim.physics.propagation import horizon_range_m, lobe_elevations_rad
from radarsim.physics.rcs import SwerlingModel
from radarsim.simulation.engine import CLUTTER_PLOT_ID, FALSE_ALARM_ID, SimulationEngine
from radarsim.simulation.events import EventKind
from radarsim.simulation.objects import Radar, ScanType, Target

C = 299_792_458.0


def _radar(**kwargs) -> Radar:
    defaults = dict(
        radar_id="test",
        position=np.array([0.0, 0.0, 10.0]),
        frequency_hz=3e9,
        power_watts=500e3,
        antenna_gain_db=40.0,
        beamwidth_deg=1.5,
        prf_hz=1000.0,
    )
    defaults.update(kwargs)
    return Radar(**defaults)


def _target(position, velocity=(0.0, 0.0, 0.0), target_id=1, **kwargs) -> Target:
    defaults = dict(rcs_m2=5.0, swerling_model=SwerlingModel.SWERLING_0)
    defaults.update(kwargs)
    return Target(target_id, np.array(position, float), np.array(velocity, float), **defaults)


def _look(engine, position, velocity=(0.0, 0.0, 0.0), rcs=5.0, model=SwerlingModel.SWERLING_0):
    return engine.evaluate_look(
        np.array(position, float), np.array(velocity, float), rcs, model, 1, jammers=[], draw=False
    )


# --------------------------------------------------------------------- dwell


def test_scanning_beam_limits_the_pulses_and_costs_the_beam_shape_loss():
    # 1.5 deg beam, 300 Hz, 5 rpm: 15 hits (Skolnik 2001, Sec. 2.6).
    radar = _radar(prf_hz=300.0, scan_rate_rpm=5.0)
    engine = SimulationEngine(radar, [], pulses_integrated=100, enable_atmospheric=False)
    assert engine.effective_pulses == 15
    staring = SimulationEngine(
        _radar(prf_hz=300.0, scan_rate_rpm=5.0), [], pulses_integrated=100,
        enable_atmospheric=False, scan_gated_detection=False,
    )
    assert staring.effective_pulses == 100
    position = [0.0, 30_000.0, 3_000.0]
    scanned, on_axis = _look(engine, position), _look(staring, position)
    assert scanned.pulses_integrated == 15
    assert scanned.beam_shape_loss_db == pytest.approx(1.6, abs=0.1)  # Blake's value
    assert on_axis.snr_db - scanned.snr_db == pytest.approx(scanned.beam_shape_loss_db, abs=1e-9)

    engine.pulses_integrated = 3  # a fifth of the beamwidth around the axis
    assert 0.0 < _look(engine, position).beam_shape_loss_db < 0.15


def test_staring_beam_makes_one_look_per_dwell():
    radar = _radar(scan_type=ScanType.STARE, stare_azimuth_deg=0.0)
    engine = SimulationEngine(
        radar, [_target([0.0, 30_000.0, 3_000.0])], dt=0.01, pulses_integrated=100, seed=1
    )
    assert engine.dwell_time_s == pytest.approx(0.1)
    looks = [r for _ in range(100) for r in engine.step() if r.illuminated]
    assert len(looks) == 10


def test_probe_look_does_not_touch_the_random_stream():
    engine = SimulationEngine(_radar(), [], seed=5)
    before = engine.rng.bit_generator.state
    result = _look(engine, [0.0, 30_000.0, 3_000.0])
    assert engine.rng.bit_generator.state == before
    assert not result.is_detected and np.isnan(result.measured_range_m)


# ------------------------------------------------------------------- horizon


def test_target_below_the_smooth_earth_horizon_is_not_seen():
    engine = SimulationEngine(_radar(), [], enable_atmospheric=False)
    horizon = horizon_range_m(10.0) + horizon_range_m(100.0)
    assert horizon == pytest.approx(4.12e3 * (np.sqrt(10.0) + np.sqrt(100.0)), rel=2e-3)
    near = _look(engine, [0.0, horizon - 2_000.0, 100.0])
    far = _look(engine, [0.0, horizon + 2_000.0, 100.0])
    assert not near.below_horizon and near.snr_db > 0.0
    assert far.below_horizon and far.terrain_masked and far.pd == pytest.approx(1e-6)

    flat = SimulationEngine(_radar(), [], enable_atmospheric=False, earth_curvature=False)
    assert not _look(flat, [0.0, horizon + 2_000.0, 100.0]).below_horizon


def test_surface_clutter_stops_at_the_clutter_horizon():
    engine = SimulationEngine(_radar(), [], enable_clutter=True, enable_atmospheric=False)
    horizon = horizon_range_m(10.0)  # 13 km
    inside = _look(engine, [0.0, horizon - 3_000.0, 300.0])
    outside = _look(engine, [0.0, horizon + 3_000.0, 300.0])
    assert inside.surface_clutter_model == "constant_gamma" and inside.surface_clutter_rcs_m2 > 0.0
    assert outside.surface_clutter_model == "beyond_clutter_horizon"
    assert outside.surface_clutter_rcs_m2 == 0.0


# ----------------------------------------------------- ambiguity, eclipsing


def test_second_time_around_echo_is_reported_folded():
    radar = _radar(prf_hz=2000.0, scan_rate_rpm=0.0)
    target = _target([0.0, 80_000.0, 5_000.0], rcs_m2=1000.0)
    engine = SimulationEngine(
        radar, [target], seed=2, scan_gated_detection=False, range_noise_std_m=1.0,
        enable_atmospheric=False,
    )
    result = engine.step()[0]
    true_range = float(np.linalg.norm(target.position - radar.position))
    folded = true_range - unambiguous_range_m(2000.0)
    assert result.range_trip == 1 and result.is_detected
    assert result.apparent_range_m == pytest.approx(folded)
    assert result.measured_range_m == pytest.approx(folded, abs=200.0)
    assert [e.kind for e in engine.events].count(EventKind.RANGE_AMBIGUOUS) == 1
    engine.step()
    assert EventKind.RANGE_AMBIGUOUS not in [e.kind for e in engine.events]  # reported once

    radar.resolve_range_ambiguity = True
    radar._instrumented_range_m = 120_000.0
    engine.reset()
    assert engine.step()[0].measured_range_m == pytest.approx(true_range, abs=200.0)
    radar._instrumented_range_m = 60_000.0  # the display stops short of the target
    assert _look(engine, target.position).pd == pytest.approx(1e-6)


def test_eclipsing_loss_is_the_square_of_the_received_pulse_fraction():
    radar = _radar(prf_hz=1000.0, pulse_width_s=100e-6, receiver_bandwidth_hz=1e6)
    engine = SimulationEngine(radar, [], enable_atmospheric=False, scan_gated_detection=False)
    blind = C * 100e-6 / 2.0  # 15 km
    clear = _look(engine, [0.0, 60_000.0, 8_000.0])
    assert clear.eclipsing_loss_db == pytest.approx(0.0, abs=1e-9)
    # A quarter of the pulse is received: 20 log10(1/4) = -12.04 dB of power.
    slant = 0.25 * blind
    near = _look(engine, [0.0, np.sqrt(slant**2 - 90.0**2), 100.0])
    assert near.eclipsing_loss_db == pytest.approx(12.04, abs=0.01)
    # Same fraction on the far side of the next transmitted pulse.
    slant = unambiguous_range_m(1000.0) - 0.25 * blind
    far = _look(engine, [0.0, np.sqrt(slant**2 - 9_990.0**2), 10_000.0])
    assert far.eclipsing_loss_db == pytest.approx(12.04, abs=0.01)


# ----------------------------------------------------------------------- MTI


def test_mti_follows_the_canceller_response_not_a_fixed_notch():
    radar = _radar()
    engine = SimulationEngine(radar, [], enable_atmospheric=False, scan_gated_detection=False)
    blind = first_blind_speed_mps(radar.wavelength, radar.prf_hz)  # 50 m/s
    position = [0.0, 30_000.0, 0.0]
    engine.earth_curvature = False  # keep the line of sight horizontal
    radar.state.position[2] = 0.0
    reference = _look(engine, position, [0.0, -blind / 2, 0.0])
    engine.mti_enabled = True
    mid = _look(engine, position, [0.0, -blind / 2, 0.0])
    assert mid.mti_response_db == pytest.approx(3.01, abs=0.01)
    assert mid.snr_db - reference.snr_db == pytest.approx(3.01, abs=0.01)
    at_blind = _look(engine, position, [0.0, -blind, 0.0])
    assert at_blind.mti_response_db < -100.0 and at_blind.pd == pytest.approx(1e-6)
    tangential = _look(engine, position, [200.0, 0.0, 0.0])
    assert tangential.pd == pytest.approx(1e-6)

    radar.prf_stagger = (25.0, 30.0, 27.0, 31.0)
    assert _look(engine, position, [0.0, -blind, 0.0]).mti_response_db > -15.0


# ------------------------------------------------- clutter and integration


@pytest.mark.parametrize("sigma_v", [0.05, 0.5, 2.0])
def test_independent_samples_match_the_variance_of_simulated_clutter(sigma_v):
    n, prf, wavelength, trials = 16, 1000.0, 0.03, 40_000
    sigma_f = 2.0 * sigma_v / wavelength
    lags = np.arange(n) / prf
    covariance = np.exp(-2.0 * np.pi**2 * sigma_f**2 * (lags[:, None] - lags[None, :]) ** 2)
    factor = np.linalg.cholesky(covariance + 1e-9 * np.eye(n))
    rng = np.random.default_rng(4)
    white = (rng.standard_normal((trials, n)) + 1j * rng.standard_normal((trials, n))) / np.sqrt(2)
    power = np.abs(white @ factor.T) ** 2  # unit mean, unit variance per sample
    measured = 1.0 / np.var(power.mean(axis=1))
    assert independent_samples(n, prf, wavelength, sigma_v) == pytest.approx(measured, rel=0.05)


def test_independent_samples_limits():
    assert independent_samples(1, 1000.0, 0.03, 1.0) == 1.0
    assert independent_samples(32, 1000.0, 0.03, 0.0) == pytest.approx(1.0)
    assert independent_samples(32, 1000.0, 0.03, 50.0) == pytest.approx(32.0, rel=1e-6)


def test_integration_does_not_improve_a_clutter_limited_look():
    def clutter_limited(pulses: int):
        radar = _radar(scan_rate_rpm=0.0, position=np.array([0.0, 0.0, 30.0]))
        engine = SimulationEngine(
            radar, [], enable_clutter=True, enable_atmospheric=False,
            scan_gated_detection=False, pulses_integrated=pulses,
        )
        return _look(engine, [0.0, 12_000.0, 60.0], rcs=0.5)

    one, sixteen = clutter_limited(1), clutter_limited(16)
    assert one.surface_clutter_loss_db > 20.0  # clutter, not noise, sets the SNR
    gain_db = 10.0 * np.log10(integration_improvement_factor(16, 1e-6))
    # Frozen clutter: the SNR after integration is what one pulse had.
    assert sixteen.snr_db + gain_db == pytest.approx(one.snr_db, abs=0.1)
    assert sixteen.pd == pytest.approx(one.pd, abs=0.05)


def test_binary_integration_mode_uses_the_m_of_n_detector():
    engine = SimulationEngine(
        _radar(), [], pulses_integrated=8, enable_atmospheric=False, scan_gated_detection=False
    )
    position = [0.0, 60_000.0, 5_000.0]
    summed = _look(engine, position, model=SwerlingModel.SWERLING_1)
    engine.integration_mode = "binary"
    binary = _look(engine, position, model=SwerlingModel.SWERLING_1)
    assert binary.snr_db == pytest.approx(summed.snr_db)
    assert binary.pd == pytest.approx(
        binary_integration_pd(binary.snr_db, 1e-6, 1, 8, optimum_binary_m(8))
    )
    assert binary.pd < summed.pd


# ------------------------------------------------------------- antenna, sea


def test_pencil_beam_weights_the_echo_with_the_two_way_elevation_pattern():
    radar = _radar(
        beamwidth_el_deg=2.0, elevation_pattern="pencil", elevation_boresight_deg=5.0
    )
    engine = SimulationEngine(radar, [], enable_atmospheric=False, scan_gated_detection=False)
    ground = 40_000.0

    def at(elevation_deg: float):
        return _look(engine, [0.0, ground, 10.0 + ground * np.tan(np.radians(elevation_deg))])

    assert at(5.0).elevation_pattern_loss_db == pytest.approx(0.0, abs=1e-6)
    assert at(6.0).elevation_pattern_loss_db == pytest.approx(6.02, abs=0.01)  # -3 dB each way
    assert at(40.0).elevation_pattern_loss_db == pytest.approx(60.0, abs=1e-6)  # sidelobe floor


def test_multipath_lobes_over_a_smooth_sea():
    radar = _radar(position=np.array([0.0, 0.0, 20.0]), frequency_hz=3e9)
    engine = SimulationEngine(
        radar, [], enable_atmospheric=False, scan_gated_detection=False, terrain_type="sea",
        receiver_full_scale_dbm=30.0,  # keep the 8 km echo out of the limiter
    )
    engine.multipath_enabled = True
    engine.multipath_rms_height_m = 0.0
    ground = 8_000.0
    lobes = lobe_elevations_rad(20.0, radar.wavelength, count=2)
    peak = _look(engine, [0.0, ground, ground * np.tan(lobes[0])])
    # |rho| D is a little under one at this grazing angle: F approaches 2 and
    # F^4 the 12.04 dB of a perfect reflector, from below.
    assert 10.5 < peak.propagation_factor_db < 12.04
    # Between the first two lobes the two rays cancel (the Earth's curvature
    # moves the null a little from its flat-surface elevation).
    between = np.linspace(lobes[0], lobes[1], 200)
    deepest = min(
        _look(engine, [0.0, ground, ground * np.tan(e)]).propagation_factor_db for e in between
    )
    assert deepest < -20.0
    engine.multipath_enabled = False
    free = _look(engine, [0.0, ground, ground * np.tan(lobes[0])])
    assert peak.snr_db - free.snr_db == pytest.approx(peak.propagation_factor_db, abs=1e-6)

    engine.multipath_enabled = True
    engine.multipath_rms_height_m = 2.0  # rough sea: the reflection is diffuse
    rough = _look(engine, [0.0, ground, ground * np.tan(15 * lobes[0])])
    assert abs(rough.propagation_factor_db) < 0.5


# -------------------------------------------------------------------- jamming


def _jamming_engine(jammer_azimuth_deg: float, **radar_kwargs) -> SimulationEngine:
    radar = _radar(scan_rate_rpm=0.0, receiver_bandwidth_hz=1e6, **radar_kwargs)
    az = np.radians(jammer_azimuth_deg)
    victim = _target([0.0, 40_000.0, 4_000.0], rcs_m2=5.0)
    jammer = _target(
        [40_000.0 * np.sin(az), 40_000.0 * np.cos(az), 4_000.0], target_id=2,
        has_jammer=True, jammer_power_watts=500.0, jammer_bandwidth_hz=20e6,
        ecm_type="noise_barrage",
    )
    engine = SimulationEngine(
        radar, [victim, jammer], enable_atmospheric=False, scan_gated_detection=False, seed=1
    )
    engine.set_ecm_mode(True)
    return engine


def test_self_screening_jammer_reproduces_the_jsr_equation():
    engine = _jamming_engine(0.0)
    jammer = engine.targets[1]
    result = engine.step()[1]
    expected = ECMSimulator(engine.radar.wavelength).calculate_jsr(
        radar_pos=engine.radar.position,
        target_pos=jammer.position,
        jammer_pos=jammer.position,
        radar_power=engine.radar.power_watts,
        radar_gain=10.0 ** (engine.radar.antenna_gain_db / 10.0),
        jammer_power=500.0,
        target_rcs=jammer.mean_rcs(engine.radar.position),
        radar_bandwidth=1e6,
        jammer_bandwidth=20e6,
        signal_path_loss_db=engine.radar.system_losses_db,
        jammer_path_loss_db=0.5 * engine.radar.system_losses_db,
    )
    assert result.jammer_jsr_db == pytest.approx(expected, abs=1e-6)


def test_stand_off_jammer_enters_through_the_sidelobes():
    main = _jamming_engine(0.0).step()[0]
    side = _jamming_engine(40.0).step()[0]
    # Same range and power; only the receive gain towards the jammer differs.
    assert main.jammer_jsr_db - side.jammer_jsr_db == pytest.approx(30.0, abs=1e-6)
    lower = _jamming_engine(40.0, sidelobe_level_db=-45.0).step()[0]
    assert side.jammer_jsr_db - lower.jammer_jsr_db == pytest.approx(15.0, abs=1e-6)
    assert lower.snr_db > side.snr_db > main.snr_db

    half_power = _jamming_engine(0.75).step()[0]  # half a beamwidth off the axis
    assert main.jammer_jsr_db - half_power.jammer_jsr_db == pytest.approx(3.01, abs=0.01)


def test_two_jammers_add_in_power():
    engine = _jamming_engine(40.0)
    one = engine.step()[0].jammer_jsr_db
    second = _target(
        [-40_000.0 * np.sin(np.radians(40.0)), 40_000.0 * np.cos(np.radians(40.0)), 4_000.0],
        target_id=3, has_jammer=True, jammer_power_watts=500.0, jammer_bandwidth_hz=20e6,
    )
    engine.add_target(second)
    engine.set_ecm_mode(True)
    assert engine.step()[0].jammer_jsr_db - one == pytest.approx(3.01, abs=0.01)


# ---------------------------------------------------------------- false plots


def _noise_plots(engine, duration_s: float) -> int:
    count = 0
    for _ in range(int(round(duration_s / engine.dt))):
        engine.step()
        count += sum(1 for plot in engine.pending_plots if plot.target_id == FALSE_ALARM_ID)
        engine.pending_plots.clear()
    return count


def test_noise_plots_arrive_at_the_rate_the_false_alarm_probability_sets():
    radar = _radar(prf_hz=1000.0, pulse_width_s=1e-6, scan_rate_rpm=6.0)
    engine = SimulationEngine(radar, [], dt=0.05, probability_false_alarm=1e-4, seed=8)
    engine.enable_tracking = False
    range_cells = (C / 2000.0 - 150.0) / 149.896  # instrumented range over the 150 m cell
    beams_per_scan = 360.0 / 1.5
    expected = 1e-4 * range_cells * beams_per_scan * 10  # ten scans: 240 plots
    assert expected == pytest.approx(240.0, rel=0.01)
    count = _noise_plots(engine, 100.0)
    assert abs(count - expected) < 4.0 * np.sqrt(expected)

    engine.reset()
    engine.false_alarms_enabled = False
    assert _noise_plots(engine, 20.0) == 0


def test_noise_plots_have_their_own_random_stream():
    def detections(false_alarms: bool):
        target = _target(
            [0.0, 60_000.0, 5_000.0], rcs_m2=0.02, swerling_model=SwerlingModel.SWERLING_1
        )
        engine = SimulationEngine(_radar(), [target], dt=0.05, seed=3, probability_false_alarm=1e-4)
        engine.false_alarms_enabled = false_alarms
        engine.enable_tracking = False
        return [r.is_detected for r in engine.run(200.0).detection_history]

    with_alarms, without = detections(True), detections(False)
    assert with_alarms == without and 0 < sum(with_alarms) < len(with_alarms)


def test_repeater_false_target_is_detected_as_an_echo():
    radar = _radar(scan_rate_rpm=0.0)
    target = _target(
        [0.0, 30_000.0, 3_000.0], velocity=[0.0, -200.0, 0.0], has_jammer=True,
        ecm_type="drfm", jammer_power_watts=10.0, drfm_capture_dwell_s=0.0,
    )
    engine = SimulationEngine(radar, [target], dt=0.05, seed=1, scan_gated_detection=False)
    engine.false_alarms_enabled = False
    engine.set_ecm_mode(True)
    ghosts = []
    for _ in range(200):
        engine.step()
        ghosts += [p for p in engine.pending_plots if p.target_id >= 1000]
        engine.pending_plots.clear()
    assert ghosts
    # The repeater walks the false echo outwards from the skin return.
    offsets = [g.measured_range_m - g.true_range_m for g in ghosts]
    assert all(abs(o) < 400.0 for o in offsets)  # measurement noise only
    true_ranges = [g.true_range_m for g in ghosts]
    skin = float(np.linalg.norm(target.position - radar.position))
    assert max(true_ranges) > skin + 200.0


# ------------------------------------------------------- measurement accuracy


def test_measurement_error_grows_as_the_snr_falls():
    radar = _radar(scan_rate_rpm=0.0, pulse_width_s=1e-6)
    engine = SimulationEngine(
        radar, [], seed=1, scan_gated_detection=False, enable_atmospheric=False,
        range_noise_std_m=5.0, angle_noise_std_rad=1e-4,
    )

    def sigma(range_m: float):
        while True:
            look = engine.evaluate_look(
                np.array([0.0, range_m, 3_000.0]), np.zeros(3), 5.0, SwerlingModel.SWERLING_0, 1, jammers=[]
            )
            if look.is_detected:
                return look

    strong, weak = sigma(20_000.0), sigma(150_000.0)
    resolution = C * 1e-6 / 2.0
    for look in (strong, weak):
        snr = 10.0 ** (look.snr_db / 10.0)
        assert look.range_sigma_m == pytest.approx(np.hypot(5.0, resolution / np.sqrt(2 * snr)))
        assert look.azimuth_sigma_rad == pytest.approx(
            np.hypot(1e-4, np.radians(1.5) / (1.6 * np.sqrt(2 * snr)))
        )
    assert weak.range_sigma_m > 2.0 * strong.range_sigma_m
    assert strong.range_sigma_m == pytest.approx(5.0, rel=0.05)  # instrument floor


# ------------------------------------------------------------------ scenario


def test_new_scenario_keys_survive_a_round_trip():
    data = {
        "scenario": {"name": "keys", "duration_seconds": 10, "update_rate_hz": 20},
        "radar": {
            "frequency_hz": 3e9,
            "prf_hz": 4000,
            "prf_stagger": [25, 30, 27, 31],
            "resolve_range_ambiguity": True,
            "instrumented_range_km": 120,
            "position": {"x_m": 0, "y_m": 0, "z_m": 15},
            "antenna": {
                "pattern": "taylor",
                "elevation_pattern": "csc2",
                "elevation_boresight_deg": 1.5,
                "elevation_min_deg": 0.0,
                "elevation_max_deg": 30.0,
            },
        },
        "targets": [
            {"name": "T", "initial_position": {"x_m": 0, "y_m": 30000, "z_m": 3000},
             "velocity": {"vx_mps": 0, "vy_mps": -200, "vz_mps": 0}}
        ],
        "environment": {"terrain_type": "sea", "sea_state": 3},
        "simulation": {
            "mti": {"enabled": True, "order": 2},
            "multipath": {"enabled": True, "rms_height_m": 0.3},
            "false_alarms": False,
            "integration": {"mode": "binary", "m": 3},
            "earth_curvature": False,
            "pulses_integrated": 8,
        },
    }
    loader = ScenarioLoader.from_dict(data)
    assert loader.warnings == []
    engine = loader.create_simulation_engine()
    radar = engine.radar
    assert radar.prf_stagger == (25.0, 30.0, 27.0, 31.0) and radar.resolve_range_ambiguity
    assert radar.instrumented_range_m == 120_000.0 and radar.elevation_pattern == "csc2"
    assert (engine.mti_order, engine.multipath_enabled, engine.multipath_rms_height_m) == (2, True, 0.3)
    assert (engine.integration_mode, engine.binary_m) == ("binary", 3)
    assert not engine.false_alarms_enabled and not engine.earth_curvature

    again = ScenarioLoader.from_dict(scenario_dict(engine))
    assert again.warnings == []
    restored = again.create_simulation_engine()
    assert restored.radar.to_dict() == radar.to_dict()
    for name in (
        "mti_enabled", "mti_order", "multipath_enabled", "multipath_rms_height_m",
        "false_alarms_enabled", "integration_mode", "binary_m", "earth_curvature",
    ):
        assert getattr(restored, name) == getattr(engine, name), name


def test_pre_5_mti_threshold_key_is_accepted_and_ignored():
    data = {
        "radar": {"position": {"x_m": 0, "y_m": 0, "z_m": 15}},
        "targets": [],
        "simulation": {"mti": {"enabled": True, "threshold_mps": 15}},
    }
    loader = ScenarioLoader.from_dict(data)
    assert loader.warnings == []
    assert loader.create_simulation_engine().mti_enabled


def test_clutter_alarms_are_off_unless_asked_for_and_follow_the_clutter():
    def engine_with(enabled: bool, mti: bool = False) -> SimulationEngine:
        radar = _radar(position=np.array([0.0, 0.0, 30.0]), scan_rate_rpm=12.0, power_watts=200.0)
        engine = SimulationEngine(
            radar, [], dt=0.05, seed=6, enable_clutter=True, terrain_type="sea", sea_state=4,
        )
        engine.enable_tracking = False
        engine.clutter_alarms_enabled = enabled
        engine.mti_enabled = mti
        return engine

    def clutter_plots(engine: SimulationEngine) -> list:
        plots = []
        for _ in range(200):  # two scans
            engine.step()
            plots += [p for p in engine.pending_plots if p.target_id == CLUTTER_PLOT_ID]
            engine.pending_plots.clear()
        return plots

    assert clutter_plots(engine_with(False)) == []
    engine = engine_with(True)
    per_beam = engine._clutter_alarm_profile(0.0)[1].sum()
    plots = clutter_plots(engine)
    expected = per_beam * 2 * 360.0 / 1.5  # two scans of 240 beam positions
    assert 20.0 < expected < 1500.0  # below the per-step cap, so the count is a Poisson draw
    assert abs(len(plots) - expected) < 5.0 * np.sqrt(expected)
    horizon = horizon_range_m(30.0)  # 22.6 km: no sea, and no alarms, beyond it
    assert max(p.measured_range_m for p in plots) < horizon + 4_000.0
    # The canceller takes most of the clutter away, and the alarms with it.
    assert engine_with(True, mti=True)._clutter_alarm_profile(0.0)[1].sum() < 0.2 * per_beam


# ------------------------------------------------------- range-Doppler map


def _map_engine(**engine_kwargs) -> SimulationEngine:
    radar = _radar(
        position=np.array([0.0, 0.0, 30.0]), frequency_hz=10e9, prf_hz=4000.0,
        pulse_width_s=10e-6, receiver_bandwidth_hz=2e6, scan_rate_rpm=0.0,
    )
    target = _target([0.0, 12_000.0, 500.0], velocity=[0.0, -20.0, 0.0])
    engine = SimulationEngine(radar, [target], scan_gated_detection=False, seed=5, **engine_kwargs)
    engine.set_pulse_doppler_mode(True, n_pulses=64, mti_order=0)
    return engine


def _one_map(engine: SimulationEngine):
    for _ in range(5):
        engine.radar.antenna_azimuth = 0.0
        engine.step(0.001)
    return engine._rd_map


def test_range_doppler_map_is_built_from_the_radar_waveform():
    engine = _map_engine()
    processor = engine._pd_processor
    assert processor.bandwidth_hz == 2e6 and processor.pulse_width_s == 10e-6
    # 37.5 km unambiguous at 75 m per bin: the whole interval fits.
    assert processor.n_range_bins == 500
    rd = _one_map(engine)
    row, column = np.unravel_index(np.argmax(rd.data_linear), rd.data_linear.shape)
    assert rd.range_axis_m[column] == pytest.approx(12_010.0, abs=80.0)
    assert rd.velocity_axis_mps[row] == pytest.approx(-20.0, abs=1.0)

    engine.radar.receiver_bandwidth_hz = 50e6  # 3 m bins: 12 500 would be needed
    rd = _one_map(engine)
    assert engine._pd_processor.n_range_bins == 2048
    assert rd.range_axis_m[0] > 5_000.0  # the window opened near the target ...
    assert rd.range_axis_m[0] < 12_000.0 < rd.range_axis_m[-1]  # ... and holds it


def test_range_doppler_map_shows_clutter_inside_the_horizon_and_jamming_everywhere():
    quiet = _one_map(_map_engine())
    cluttered = _one_map(_map_engine(enable_clutter=True, terrain_type="rural"))
    zero = np.argmin(np.abs(quiet.velocity_axis_mps))
    near = (quiet.range_axis_m > 3_000.0) & (quiet.range_axis_m < 8_000.0)
    far = quiet.range_axis_m > 28_000.0  # beyond the 22.6 km horizon of a 30 m mast
    assert cluttered.data_linear[zero, near].mean() > 100.0 * quiet.data_linear[zero, near].mean()
    assert cluttered.data_linear[zero, far].mean() == pytest.approx(
        quiet.data_linear[zero, far].mean(), rel=0.5
    )

    jammed_engine = _map_engine()
    jammed_engine.add_target(
        _target([0.0, 30_000.0, 3_000.0], target_id=2, has_jammer=True, jammer_power_watts=50.0,
                jammer_bandwidth_hz=20e6)
    )
    jammed_engine.set_ecm_mode(True)
    jammed = _one_map(jammed_engine)
    empty = np.abs(quiet.velocity_axis_mps) > 5.0
    assert jammed.data_linear[empty][:, far].mean() > 10.0 * quiet.data_linear[empty][:, far].mean()


def test_rain_echo_above_x_band_is_flagged_once():
    radar = _radar(frequency_hz=35e9, scan_rate_rpm=0.0)
    engine = SimulationEngine(
        radar, [_target([0.0, 5_000.0, 500.0])], scan_gated_detection=False, rain_rate_mm_hr=10.0, seed=1
    )
    engine.step()
    assert [e.kind for e in engine.events].count(EventKind.MODEL_LIMIT) == 1
    engine.step()
    assert EventKind.MODEL_LIMIT not in [e.kind for e in engine.events]

    x_band = SimulationEngine(
        _radar(frequency_hz=9e9, scan_rate_rpm=0.0), [_target([0.0, 5_000.0, 500.0])],
        scan_gated_detection=False, rain_rate_mm_hr=10.0, seed=1,
    )
    x_band.step()
    assert EventKind.MODEL_LIMIT not in [e.kind for e in x_band.events]


def test_repeater_false_echo_appears_in_the_range_doppler_map():
    engine = _map_engine()
    target = engine.targets[0]
    target.has_jammer = target.jammer_active = True
    target.ecm_type = "drfm"
    target.drfm_capture_dwell_s = 0.0
    target.drfm_pull_rate_mps = 20_000.0  # walks off by 2 km within a tenth of a second
    target.drfm_max_pull_m = 2_000.0
    engine.set_ecm_mode(True)
    for _ in range(120):
        engine.radar.antenna_azimuth = 0.0
        engine.step(0.001)
    assert engine.false_targets
    rd = engine._rd_map
    ghost_range = float(np.linalg.norm(engine.false_targets[-1].position - engine.radar.position))
    assert ghost_range > 13_000.0
    profile = rd.data_linear.max(axis=0)
    skin = np.argmin(np.abs(rd.range_axis_m - 12_010.0))
    ghost = np.argmin(np.abs(rd.range_axis_m - ghost_range))
    floor = np.median(profile)
    assert profile[skin - 2 : skin + 3].max() > 100.0 * floor
    assert profile[ghost - 3 : ghost + 4].max() > 100.0 * floor
