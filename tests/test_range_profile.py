"""The A-scope's range profile: noise statistics, echo level, thresholds."""

import numpy as np
import pytest

from radarsim.simulation.ascope import range_profile
from radarsim.simulation.engine import CFARConfig, SimulationEngine
from radarsim.simulation.frame import build_frame
from radarsim.simulation.objects import Radar, SwerlingModel, Target


def _engine(targets=(), pfa=1e-2, seed=11, **kwargs):
    radar = Radar(
        radar_id="r",
        position=np.array([0.0, 0.0, 10.0]),
        frequency_hz=3e9,
        power_watts=100e3,
        antenna_gain_db=34.0,
        prf_hz=1000.0,
        pulse_width_s=1e-6,
        scan_type="stare",
        stare_azimuth_deg=0.0,
    )
    return SimulationEngine(
        radar=radar,
        targets=list(targets),
        dt=0.05,
        seed=seed,
        probability_false_alarm=pfa,
        enable_atmospheric=False,
        earth_curvature=False,
        **kwargs,
    )


def _aircraft(range_m=40e3, rcs=20.0, azimuth_deg=0.0, **kwargs):
    azimuth = np.radians(azimuth_deg)
    return Target(
        target_id=1,
        position=np.array([range_m * np.sin(azimuth), range_m * np.cos(azimuth), 10.0]),
        velocity=np.zeros(3),
        rcs_m2=rcs,
        swerling_model=SwerlingModel.SWERLING_0,
        **kwargs,
    )


def test_noise_alone_has_unit_mean_and_crosses_the_threshold_at_the_false_alarm_rate():
    engine = _engine()
    samples, crossings = [], 0
    for _ in range(40):
        engine.step()
        profile = range_profile(engine)
        samples.append(profile.power)
        crossings += int(np.sum(profile.power > profile.threshold))
    power = np.concatenate(samples)
    assert profile.noise_level == 1.0 and profile.cfar == ""
    assert np.mean(power) == pytest.approx(1.0, abs=0.02)
    # Exponential power: the variance equals the squared mean.
    assert np.var(power) == pytest.approx(1.0, abs=0.06)
    assert crossings / power.size == pytest.approx(1e-2, rel=0.15)
    np.testing.assert_allclose(profile.threshold, -np.log(1e-2))


def test_the_bins_are_range_cells_from_the_end_of_the_pulse_to_the_instrumented_range():
    engine = _engine()
    profile = range_profile(engine)
    assert profile.range_m[0] == pytest.approx(150.0 + 75.0, abs=1.0)  # c tau / 2 and half a cell
    assert np.diff(profile.range_m) == pytest.approx(149.9, abs=0.1)
    assert profile.range_m[-1] < engine.radar.instrumented_range_m
    short = range_profile(engine, max_range_m=30e3)
    assert short.range_m[-1] < 30e3 and len(short.range_m) == pytest.approx(199, abs=1)


def test_an_echo_on_the_axis_stands_at_its_single_pulse_snr():
    engine = _engine([_aircraft()])
    peaks = []
    for _ in range(30):
        engine.step()
        profile = range_profile(engine)
        peak = int(np.argmax(profile.power))
        assert abs(profile.range_m[peak] - 40e3) <= 150.0
        peaks.append(profile.power[peak])
    expected = engine._thermal_snr(engine._last_looks[1])
    assert 10.0 * np.log10(expected) > 25.0
    # The mean of |sqrt(S) + n|^2 is S + 1; a sample off the cell centre loses up to 3.9 dB.
    assert 10.0 * np.log10(np.mean(peaks) / expected) == pytest.approx(-1.0, abs=3.0)


def test_an_echo_off_the_axis_is_weighted_by_the_two_way_pattern():
    half_beam = 0.5 * np.degrees(_engine().radar.beamwidth_rad)

    def level(offset_deg):
        engine = _engine([_aircraft(azimuth_deg=offset_deg)])
        peaks = []
        for _ in range(30):
            engine.step()
            profile = range_profile(engine)
            near = np.abs(profile.range_m - 40e3) < 300.0
            peaks.append(np.max(profile.power[near]))
        return 10.0 * np.log10(np.mean(peaks))

    # Half a beamwidth off: 3 dB down one way, 6 dB two ways.
    assert level(0.0) - level(half_beam) == pytest.approx(6.0, abs=1.0)


def test_cfar_threshold_follows_the_level_and_keeps_the_false_alarm_rate():
    engine = _engine(pfa=1e-2)
    engine.cfar = CFARConfig("CA", 32)
    crossings = total = 0
    for _ in range(40):
        engine.step()
        profile = range_profile(engine)
        valid = np.isfinite(profile.threshold)
        crossings += int(np.sum(profile.power[valid] > profile.threshold[valid]))
        total += int(np.sum(valid))
    assert profile.cfar == "CA"
    assert np.isnan(profile.threshold[0]) and np.isnan(profile.threshold[-1])
    assert crossings / total == pytest.approx(1e-2, rel=0.2)
    # 32 reference cells: the multiplier is N (Pfa^(-1/N) - 1).
    multiplier = 32 * (1e-2 ** (-1.0 / 32) - 1.0)
    assert np.nanmean(profile.threshold) == pytest.approx(multiplier, rel=0.1)


def test_noise_jamming_in_the_beam_lifts_the_floor_and_the_threshold():
    jammer = _aircraft(range_m=60e3, has_jammer=True, jammer_power_watts=50.0, ecm_type="noise_barrage")
    engine = _engine([jammer])
    engine.set_ecm_mode(True)
    for _ in range(5):
        engine.step()
    profile = range_profile(engine)
    assert profile.noise_level > 10.0
    assert np.median(profile.power) == pytest.approx(np.log(2.0) * profile.noise_level, rel=0.15)
    np.testing.assert_allclose(profile.threshold, -np.log(1e-2) * profile.noise_level)


def test_surface_clutter_fills_the_near_cells_and_the_canceller_takes_most_of_it_out():
    def near_level(mti):
        engine = _engine(enable_clutter=True, terrain_type="rural")
        engine.mti_enabled = mti
        engine.step()
        profile = range_profile(engine)
        return float(np.mean(profile.power[profile.range_m < 3000.0])), float(
            np.mean(profile.power[profile.range_m > 100e3])
        )

    raw_near, raw_far = near_level(False)
    mti_near, _ = near_level(True)
    assert raw_near > 100.0 * raw_far  # clutter stands far above the noise close in
    assert mti_near < raw_near / 100.0


def test_drawing_the_profile_leaves_the_run_as_it_was_and_repeats_for_the_same_step():
    plain, watched = _engine([_aircraft(rcs=0.5)]), _engine([_aircraft(rcs=0.5)])
    for _ in range(60):
        plain.step()
        watched.step()
        first = range_profile(watched)
        again = range_profile(watched)
        np.testing.assert_array_equal(first.power, again.power)
    assert [r.snr_db for r in plain.log.detection_history] == [
        r.snr_db for r in watched.log.detection_history
    ]


def test_frame_carries_the_profile_in_decibels_only_when_asked():
    engine = _engine([_aircraft()])
    engine.step()
    assert build_frame(engine, engine.dt).range_profile is None
    frame = build_frame(engine, engine.dt, include_range_profile=True)
    profile = frame.range_profile
    assert profile is not None and profile.cfar == "" and profile.noise_level_db == 0.0
    assert profile.power_db.shape == profile.range_m.shape == profile.threshold_db.shape
    assert profile.threshold_db[0] == pytest.approx(10.0 * np.log10(-np.log(1e-2)))
    assert np.max(profile.power_db) > 25.0
