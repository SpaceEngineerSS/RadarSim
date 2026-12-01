"""
Detection probability against expressions worked out apart from the code.

For one pulse and a square-law detector the threshold on power, in units of
the noise power, is T = -ln(Pfa). With S the mean signal-to-noise ratio:

    steady target        Pd = Q1(sqrt(2S), sqrt(2T)), the tail of a Rice density
    Swerling 1 and 2     Pd = exp(-T / (1 + S))
    Swerling 3 and 4     Pd = (1 + 2 S T / (2 + S)^2) exp(-2 T / (2 + S))

The first is integrated numerically here from the Rice density; the other two
follow from averaging the steady-target result over an exponential and over a
chi-square density with four degrees of freedom, and the test repeats that
average by quadrature. For N pulses of a Swerling 2 target the sum of the
pulses is gamma distributed, which gives an incomplete gamma function.

Sources: Marcum (1960) and Swerling (1960), IRE Trans. Information Theory
IT-6; DiFranco & Rubin, "Radar Detection" (1968).
"""

import numpy as np
import pytest
from scipy import integrate, special, stats

from radarsim.physics.metrics import calculate_pd_swerling
from radarsim.physics.radar_equation import (
    RadarParameters,
    calculate_detection_range,
    calculate_received_power,
    calculate_snr,
)

SNRS_DB = (0.0, 6.0, 10.0, 13.0, 16.0, 20.0)
PFAS = (1e-4, 1e-6, 1e-8)


def rice_tail(snr: float, threshold: float) -> float:
    """Probability that the envelope of signal plus noise exceeds the threshold."""
    a, start = np.sqrt(2.0 * snr), np.sqrt(2.0 * threshold)

    def density(r):
        # r exp(-(r^2 + a^2)/2) I0(a r), with the scaled Bessel function for large a r.
        return r * np.exp(-0.5 * (r - a) ** 2) * special.i0e(a * r)

    value, _ = integrate.quad(density, start, max(start, a) + 40.0, epsabs=1e-13, epsrel=1e-11, limit=400)
    return float(value)


@pytest.mark.parametrize("pfa", PFAS)
@pytest.mark.parametrize("snr_db", SNRS_DB)
def test_steady_target_is_the_tail_of_the_rice_density(snr_db, pfa):
    snr = 10.0 ** (snr_db / 10.0)
    assert calculate_pd_swerling(snr_db, pfa, 0, 1) == pytest.approx(rice_tail(snr, -np.log(pfa)), abs=2e-8)


@pytest.mark.parametrize("case", [1, 2])
@pytest.mark.parametrize("pfa", PFAS)
@pytest.mark.parametrize("snr_db", SNRS_DB)
def test_swerling_1_and_2_single_pulse(snr_db, pfa, case):
    snr = 10.0 ** (snr_db / 10.0)
    assert calculate_pd_swerling(snr_db, pfa, case, 1) == pytest.approx(pfa ** (1.0 / (1.0 + snr)), rel=1e-6)


@pytest.mark.parametrize("case", [3, 4])
@pytest.mark.parametrize("pfa", PFAS)
@pytest.mark.parametrize("snr_db", SNRS_DB)
def test_swerling_3_and_4_single_pulse(snr_db, pfa, case):
    snr, threshold = 10.0 ** (snr_db / 10.0), -np.log(pfa)
    expected = (1.0 + 2.0 * snr * threshold / (2.0 + snr) ** 2) * np.exp(-2.0 * threshold / (2.0 + snr))
    assert calculate_pd_swerling(snr_db, pfa, case, 1) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("snr_db", (3.0, 10.0, 16.0))
def test_single_pulse_closed_forms_are_the_average_over_the_rcs_density(snr_db):
    mean, threshold = 10.0 ** (snr_db / 10.0), -np.log(1e-6)

    def steady(s):
        return stats.ncx2.sf(2.0 * threshold, 2, 2.0 * s)

    exponential, _ = integrate.quad(lambda s: np.exp(-s / mean) / mean * steady(s), 0.0, 60.0 * mean, limit=400)
    four_degrees, _ = integrate.quad(
        lambda s: 4.0 * s / mean**2 * np.exp(-2.0 * s / mean) * steady(s), 0.0, 60.0 * mean, limit=400
    )
    assert calculate_pd_swerling(snr_db, 1e-6, 1, 1) == pytest.approx(exponential, rel=1e-6)
    assert calculate_pd_swerling(snr_db, 1e-6, 3, 1) == pytest.approx(four_degrees, rel=1e-6)


@pytest.mark.parametrize("n", (2, 8, 32))
@pytest.mark.parametrize("snr_db", (-3.0, 3.0, 9.0))
def test_swerling_2_over_n_pulses_is_an_incomplete_gamma_function(snr_db, n):
    snr, pfa = 10.0 ** (snr_db / 10.0), 1e-6
    threshold = special.gammainccinv(n, pfa)
    expected = special.gammaincc(n, threshold / (1.0 + snr))
    assert calculate_pd_swerling(snr_db, pfa, 2, n) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("n", (4, 16))
@pytest.mark.parametrize("snr_db", (0.0, 6.0, 12.0))
def test_slowly_fluctuating_targets_over_n_pulses_by_quadrature(snr_db, n):
    """Swerling 1 and 3: one RCS value for the whole dwell, averaged over its density."""
    mean, pfa = 10.0 ** (snr_db / 10.0), 1e-6
    threshold = special.gammainccinv(n, pfa)

    def steady(s):
        return stats.ncx2.sf(2.0 * threshold, 2 * n, 2.0 * n * s)

    exponential, _ = integrate.quad(lambda s: np.exp(-s / mean) / mean * steady(s), 0.0, 60.0 * mean, limit=400)
    four_degrees, _ = integrate.quad(
        lambda s: 4.0 * s / mean**2 * np.exp(-2.0 * s / mean) * steady(s), 0.0, 60.0 * mean, limit=400
    )
    assert calculate_pd_swerling(snr_db, pfa, 1, n) == pytest.approx(exponential, rel=1e-5)
    assert calculate_pd_swerling(snr_db, pfa, 3, n) == pytest.approx(four_degrees, rel=1e-5)


def test_snr_needed_for_pd_0_9_at_pfa_1e_6():
    # Swerling 1, from the closed form: S = ln(Pfa)/ln(Pd) - 1 = 130.1, or 21.14 dB.
    needed = 10.0 * np.log10(np.log(1e-6) / np.log(0.9) - 1.0)
    assert needed == pytest.approx(21.14, abs=0.01)
    assert calculate_pd_swerling(needed, 1e-6, 1, 1) == pytest.approx(0.9, abs=1e-6)
    # A steady target needs about 13.2 dB; fluctuation costs the difference, about 8 dB.
    assert calculate_pd_swerling(13.2, 1e-6, 0, 1) == pytest.approx(0.9, abs=0.01)


# ------------------------------------------------------------- radar equation


def radar():
    return RadarParameters(
        frequency=10e9,
        power_transmitted=1e6,
        antenna_gain_tx=45.0,
        antenna_gain_rx=45.0,
        system_losses_tx=0.0,
        system_losses_rx=0.0,
        noise_figure=3.0,
        temperature=290.0,
        noise_bandwidth=1e6,
    )


def test_received_power_worked_by_hand():
    """
    Pt = 1 MW, G = 45 dB (31 623), lambda = 0.029979 m, sigma = 1 m^2, R = 100 km:

        Pt G^2 lambda^2 sigma = 1e6 x 1e9 x 8.9876e-4 = 8.9876e11
        (4 pi)^3 R^4          = 1984.4 x 1e20         = 1.9844e23
        Pr                    = 4.529e-12 W
    """
    assert calculate_received_power(radar(), 1.0, 100e3) == pytest.approx(4.529e-12, rel=5e-4)


def test_detection_range_inverts_the_snr():
    r_max = calculate_detection_range(radar(), 2.0, min_snr_db=13.0)
    assert calculate_snr(radar(), 2.0, r_max) == pytest.approx(13.0, abs=1e-6)
    # Sixteen times the cross-section doubles the range.
    assert calculate_detection_range(radar(), 32.0, min_snr_db=13.0) == pytest.approx(2.0 * r_max, rel=1e-9)
