"""Barker and Frank phase codes as the radar's intrapulse modulation."""

import numpy as np
import pytest

from radarsim.io.exporter import scenario_dict
from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.signal.pulse_doppler import PulseDopplerProcessor
from radarsim.signal.waveforms import (
    BARKER_CODES,
    code_length,
    doppler_mismatch,
    phase_code,
    pulse_samples,
)
from radarsim.simulation.engine import SimulationEngine
from radarsim.simulation.objects import Radar, SwerlingModel, Target

CHIP_S = 1e-6


def _radar(modulation, chips=13, **kwargs):
    return Radar(
        radar_id="r",
        position=np.zeros(3),
        frequency_hz=10e9,
        power_watts=100e3,
        antenna_gain_db=35.0,
        prf_hz=2000.0,
        pulse_width_s=chips * CHIP_S,
        receiver_bandwidth_hz=1.0 / CHIP_S,
        scan_type="stare",
        stare_azimuth_deg=0.0,
        modulation=modulation,
        **kwargs,
    )


def _engine(modulation, speed_mps, chips=13):
    target = Target(
        target_id=1,
        position=np.array([0.0, 20e3, 0.0]),
        velocity=np.array([0.0, -speed_mps, 0.0]),
        rcs_m2=5.0,
        swerling_model=SwerlingModel.SWERLING_0,
    )
    return SimulationEngine(
        radar=_radar(modulation, chips),
        targets=[target],
        dt=0.05,
        earth_curvature=False,
        enable_atmospheric=False,
        seed=3,
    )


def test_frank_code_has_no_periodic_sidelobes():
    """Frank & Zadoff (1962): the periodic autocorrelation is zero off the peak."""
    for root in (2, 3, 4, 8):
        code = phase_code("frank", root * root)
        spectrum = np.fft.fft(code)
        periodic = np.fft.ifft(spectrum * np.conj(spectrum))
        assert abs(periodic[0]) == pytest.approx(root * root)
        assert np.max(np.abs(periodic[1:])) < 1e-9


def test_barker_chips_are_the_tabulated_ones():
    for length, chips in BARKER_CODES.items():
        np.testing.assert_array_equal(phase_code("barker", length).real, chips)


def test_only_lengths_the_family_has_are_accepted():
    assert code_length("barker", 13.0) == 13 and code_length("frank", 16.1) == 16
    for modulation, product in (("barker", 10.0), ("barker", 12.5), ("frank", 12.0), ("frank", 1.0)):
        with pytest.raises(ValueError):
            code_length(modulation, product)
    with pytest.raises(ValueError):
        code_length("lfm", 16.0)


def test_pulse_samples_hold_each_chip_for_its_width():
    samples = pulse_samples("barker", 1.0 / CHIP_S, 13 * CHIP_S, 4.0 / CHIP_S)
    assert len(samples) == 52
    np.testing.assert_array_equal(samples.real, np.repeat(BARKER_CODES[13], 4))


def test_compressed_barker_13_has_sidelobes_one_thirteenth_of_the_peak():
    processor = PulseDopplerProcessor(
        prf_hz=2000.0,
        n_pulses=8,
        n_range_bins=256,
        bandwidth_hz=1.0 / CHIP_S,
        pulse_width_s=13 * CHIP_S,
        frequency_hz=10e9,
        window_type="none",
        modulation="barker",
    )
    target_range = float(processor.range_axis_m[100])
    cpi = processor.generate_cpi(
        np.array([target_range]), np.array([0.0]), np.array([1.0]), noise_power=0.0
    )
    profile = np.abs(processor.range_compress(cpi)[0])
    peak = int(np.argmax(profile))
    assert peak == 100
    sidelobes = np.delete(profile, peak)
    assert np.max(sidelobes) / profile[peak] == pytest.approx(1.0 / 13.0, rel=1e-9)
    # Twelve chips either side, every second one zero.
    assert np.count_nonzero(sidelobes > 1e-9) == 12


def test_doppler_mismatch_is_the_zero_delay_cut_of_the_ambiguity_function():
    """Correlate a Doppler-shifted coded pulse with its reference, sample by sample."""
    oversample = 64
    pulse_width = 13 * CHIP_S
    reference = pulse_samples("barker", 1.0 / CHIP_S, pulse_width, oversample / CHIP_S)
    time = (np.arange(len(reference)) + 0.5) * CHIP_S / oversample
    for product in (0.1, 0.3, 0.5, 1.0, 1.5):
        doppler = product / pulse_width
        echo = reference * np.exp(2j * np.pi * doppler * time)
        measured = abs(np.vdot(reference, echo)) / len(reference)
        assert float(doppler_mismatch(doppler, pulse_width)) == pytest.approx(measured, abs=2e-4)
    assert float(doppler_mismatch(0.0, pulse_width)) == 1.0


def test_fast_target_loses_snr_with_a_phase_code_and_not_with_lfm():
    speed = 600.0
    lfm = _engine("lfm", speed).step()[0]
    coded = _engine("barker", speed).step()[0]
    wavelength = 299_792_458.0 / 10e9
    product = 2.0 * speed / wavelength * 13 * CHIP_S
    expected_db = -20.0 * np.log10(np.sinc(product))
    assert expected_db > 0.9  # about 1 dB at 600 m/s, X band, 13 microseconds
    assert lfm.doppler_mismatch_loss_db == 0.0
    assert coded.doppler_mismatch_loss_db == pytest.approx(expected_db, abs=1e-6)
    assert lfm.snr_db - coded.snr_db == pytest.approx(expected_db, abs=1e-6)
    # A slow target is matched either way.
    slow = _engine("barker", 5.0).step()[0]
    assert slow.doppler_mismatch_loss_db < 1e-3


def test_engine_refuses_a_code_that_does_not_fit_the_pulse():
    with pytest.raises(ValueError, match="Barker codes have"):
        _engine("barker", 100.0, chips=10)
    with pytest.raises(ValueError, match="modulation must be one of"):
        _radar("costas")
    engine = _engine("frank", 100.0, chips=16)
    assert engine.configuration_problems() == []
    engine.radar.pulse_width_s = 12 * CHIP_S
    assert any("Frank codes have" in problem for problem in engine.configuration_problems())


def test_range_doppler_map_of_a_coded_radar_shows_the_target():
    engine = _engine("frank", 150.0, chips=16)
    engine.set_pulse_doppler_mode(True, n_pulses=32)
    for _ in range(6):
        engine.step()
    assert engine._pd_processor is not None and engine._pd_processor.modulation == "frank"
    rd_map = engine._rd_map
    assert rd_map is not None
    row, column = np.unravel_index(np.argmax(rd_map.data_db), rd_map.data_db.shape)
    target_range = engine._last_looks[1].true_range_m
    assert abs(rd_map.range_axis_m[column] - target_range) <= 2 * engine._pd_processor.range_resolution_m


def test_modulation_survives_the_scenario_round_trip():
    engine = _engine("barker", 100.0)
    description = scenario_dict(engine, "coded")
    assert description["radar"]["modulation"] == "barker"
    again = ScenarioLoader.from_dict(description).create_simulation_engine()
    assert again.radar.modulation == "barker"
    plain = scenario_dict(_engine("lfm", 100.0), "plain")
    assert "modulation" not in plain["radar"]
