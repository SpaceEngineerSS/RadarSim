"""
Dwell physics: beam-shape loss, ambiguity and eclipsing, MTI response, integration.

Checked against closed-form values from Skolnik (2001) and Blake (1953), direct
numerical integration, and Monte Carlo of the detector itself.
"""

import numpy as np
import pytest
from scipy import stats

from radarsim.physics.dwell import (
    apparent_range_m,
    beam_shape_loss_db,
    binary_integration_pd,
    binary_pulse_pfa,
    cosecant_squared_gain,
    eclipsing_factor,
    first_blind_speed_mps,
    gaussian_pattern_gain,
    hits_per_scan,
    integration_improvement_factor,
    mti_response,
    optimum_binary_m,
    unambiguous_range_m,
)
from radarsim.physics.metrics import calculate_pd_swerling

C = 299_792_458.0


# ------------------------------------------------------------ scanning beam


def test_hits_per_scan_matches_skolnik_worked_numbers():
    # Skolnik 2001, Sec. 2.6 example: 1.5 deg beam, 300 Hz PRF, 5 rpm (30 deg/s) -> 15 hits.
    assert hits_per_scan(np.radians(1.5), 300.0, np.radians(30.0)) == pytest.approx(15.0)
    assert hits_per_scan(np.radians(1.5), 300.0, 0.0) == float("inf")


def test_beam_shape_loss_is_blakes_1_6_db_over_the_half_power_beamwidth():
    assert beam_shape_loss_db(1.0) == pytest.approx(1.6, abs=0.1)
    assert beam_shape_loss_db(0.0) == 0.0


@pytest.mark.parametrize("fraction", [0.25, 0.5, 1.0, 1.5])
def test_beam_shape_loss_equals_the_numerical_mean_of_the_two_way_pattern(fraction):
    u = np.linspace(-fraction / 2, fraction / 2, 20_001)
    two_way = np.exp(-4 * np.log(2) * u**2) ** 2
    assert beam_shape_loss_db(fraction) == pytest.approx(-10 * np.log10(two_way.mean()), abs=1e-3)


def test_pattern_gains():
    assert gaussian_pattern_gain(np.radians(1.0), np.radians(2.0), -30.0) == pytest.approx(0.5)
    assert gaussian_pattern_gain(np.radians(20.0), np.radians(2.0), -30.0) == pytest.approx(1e-3)
    lo, hi = np.radians(3.0), np.radians(30.0)
    assert cosecant_squared_gain(np.radians(1.0), lo, hi) == 1.0
    assert cosecant_squared_gain(np.radians(40.0), lo, hi) == 0.0
    # Constant echo from constant height: G^2 / R^4 with R = h / sin(el) does not change.
    for elevation in np.radians([5.0, 12.0, 25.0]):
        gain = cosecant_squared_gain(elevation, lo, hi)
        assert gain**2 * np.sin(elevation) ** 4 == pytest.approx(np.sin(lo) ** 4)


# ------------------------------------------------------- ambiguity, eclipsing


def test_unambiguous_range_and_second_time_around_echo():
    assert unambiguous_range_m(1000.0) == pytest.approx(149_896.229)
    apparent, trip = apparent_range_m(80_000.0, 2000.0)  # R_u = 74.9 km
    assert trip == 1
    assert apparent == pytest.approx(80_000.0 - C / 4000.0)
    assert apparent_range_m(50_000.0, 2000.0) == (50_000.0, 0)


def test_eclipsing_follows_the_received_fraction_of_the_pulse():
    prf, pulse = 1000.0, 100e-6
    blind = C * pulse / 2.0  # 15 km: minimum range of the uncompressed pulse
    assert eclipsing_factor(0.0, prf, pulse) == 0.0
    assert eclipsing_factor(0.25 * blind, prf, pulse) == pytest.approx(0.25)
    assert eclipsing_factor(blind, prf, pulse) == pytest.approx(1.0)
    assert eclipsing_factor(60_000.0, prf, pulse) == 1.0
    unambiguous = unambiguous_range_m(prf)
    assert eclipsing_factor(unambiguous - 0.5 * blind, prf, pulse) == pytest.approx(0.5)
    assert eclipsing_factor(unambiguous + 0.25 * blind, prf, pulse) == pytest.approx(0.25)
    assert eclipsing_factor(10_000.0, 1000.0, 2e-3) == 0.0  # duty cycle above one


# ------------------------------------------------------------------------ MTI


def test_single_canceller_nulls_peaks_and_unit_noise_gain():
    wavelength, prf = 0.03, 1000.0
    blind = first_blind_speed_mps(wavelength, prf)
    assert blind == pytest.approx(15.0)
    for k in (0, 1, 2, 5):
        assert mti_response(k * blind, wavelength, prf) == pytest.approx(0.0, abs=1e-12)
    assert mti_response(blind / 2, wavelength, prf) == pytest.approx(2.0)  # +3 dB at mid-band
    speeds = np.linspace(0.0, blind, 20_001)
    for order in (1, 2, 3):
        mean = np.mean([mti_response(v, wavelength, prf, order) for v in speeds])
        assert mean == pytest.approx(1.0, abs=1e-3)


def test_double_canceller_has_a_wider_notch():
    slow = 1.0
    assert mti_response(slow, 0.03, 1000.0, 2) < mti_response(slow, 0.03, 1000.0, 1) ** 1.5


def test_staggered_prf_fills_the_first_blind_speed():
    wavelength, prf = 0.03, 1000.0
    blind = first_blind_speed_mps(wavelength, prf)
    assert mti_response(blind, wavelength, prf, 1, (25, 30, 27, 31)) > 0.05
    assert mti_response(0.0, wavelength, prf, 1, (25, 30, 27, 31)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- integration


def test_integration_improvement_lies_between_root_n_and_n():
    assert integration_improvement_factor(1, 1e-6) == 1.0
    for n in (2, 10, 30, 100):
        factor = integration_improvement_factor(n, 1e-6)
        assert np.sqrt(n) < factor < n
    # Skolnik 2001, Sec. 2.6: ten pulses give roughly 8 dB at Pd 0.5, Pfa 1e-6.
    assert 10 * np.log10(integration_improvement_factor(10, 1e-6)) == pytest.approx(8.0, abs=0.7)


def test_binary_first_threshold_gives_the_design_false_alarm_rate():
    for n, m in ((8, 3), (16, 6), (4, 4), (10, 1)):
        pulse_pfa = binary_pulse_pfa(1e-6, n, m)
        assert stats.binom.sf(m - 1, n, pulse_pfa) == pytest.approx(1e-6, rel=1e-6)
    assert binary_integration_pd(-90.0, 1e-4, 0, 8, 3) == pytest.approx(1e-4, rel=1e-2)


def test_one_of_one_is_the_single_pulse_detector():
    for case in range(5):
        single_case = {0: 0, 1: 1, 2: 1, 3: 3, 4: 3}[case]
        assert binary_integration_pd(12.0, 1e-6, case, 1, 1) == pytest.approx(
            calculate_pd_swerling(12.0, 1e-6, single_case, 1), abs=2e-4
        )


@pytest.mark.parametrize("case, snr_db", [(0, 8.0), (1, 12.0), (2, 12.0), (3, 11.0), (4, 11.0)])
def test_binary_integration_matches_a_pulse_level_monte_carlo(case, snr_db):
    n, m, pfa, trials = 8, 3, 1e-4, 200_000
    rng = np.random.default_rng(11)
    snr = 10 ** (snr_db / 10)
    threshold = -np.log(binary_pulse_pfa(pfa, n, m))
    if case == 0:
        rcs = np.ones((trials, n))
    else:
        shape = 1.0 if case in (1, 2) else 2.0
        size = (trials, 1) if case in (1, 3) else (trials, n)
        rcs = np.broadcast_to(rng.gamma(shape, 1.0 / shape, size), (trials, n))
    signal = np.sqrt(snr * rcs)
    noise = (rng.standard_normal((trials, n)) + 1j * rng.standard_normal((trials, n))) / np.sqrt(2)
    crossings = (np.abs(signal + noise) ** 2 > threshold).sum(axis=1)
    measured = np.mean(crossings >= m)
    assert binary_integration_pd(snr_db, pfa, case, n, m) == pytest.approx(measured, abs=0.006)


def test_binary_integration_costs_about_1_5_db_against_ideal_integration():
    # Skolnik 2001, Sec. 2.6: the double-threshold detector is 1 to 2 dB less efficient.
    n = 16
    m = optimum_binary_m(n)
    assert m == 6
    snrs = np.linspace(-2.0, 10.0, 241)
    ideal = np.array([calculate_pd_swerling(s, 1e-6, 0, n) for s in snrs])
    binary = np.array([binary_integration_pd(s, 1e-6, 0, n, m) for s in snrs])
    loss = np.interp(0.9, binary, snrs) - np.interp(0.9, ideal, snrs)
    assert 0.8 < loss < 2.2
