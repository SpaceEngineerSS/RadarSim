"""
Core physics checked against reference values: the radar equation, CODATA
constants, ITU-R P.676 gaseous attenuation, Swerling RCS statistics, Doppler
shift and wavelength.

References:
    - Skolnik, M.I. (2008). "Radar Handbook", 3rd Edition, McGraw-Hill
    - ITU-R P.676-13 (08/2022). "Attenuation by atmospheric gases"
    - Swerling, P. (1960). "Probability of Detection for Fluctuating Targets"
    - CODATA 2018: Fundamental Physical Constants
    - IEEE Std 686-2008: Standard Radar Definitions
"""

import numpy as np
import pytest
from scipy import stats

from radarsim.physics.atmospheric import ITU_R_P676
from radarsim.physics.constants import (
    BOLTZMANN_CONSTANT,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    STANDARD_PRESSURE,
    STANDARD_TEMPERATURE,
)
from radarsim.physics.radar_equation import (
    RadarParameters,
    calculate_doppler_shift,
    calculate_received_power,
    calculate_snr,
    noise_power_watts,
)
from radarsim.physics.rcs import SwerlingModel, SwerlingRCS


class TestRadarEquationWorkedExample:
    """
    Pt = 1.5 MW, G = 45 dB, sigma = 1 m^2, R = 200 km, f = 10 GHz, F = 3 dB,
    B = 1 MHz, no losses. The radar equation of Skolnik (2008), worked
    by hand for these inputs gives SNR = 17.26 dB.
    """

    @pytest.fixture
    def radar(self):
        return RadarParameters(
            frequency=10e9,
            power_transmitted=1.5e6,
            antenna_gain_tx=45.0,
            system_losses_tx=0.0,
            system_losses_rx=0.0,
            noise_figure=3.0,
            temperature=290.0,
            noise_bandwidth=1e6,
        )

    def test_snr_at_200_km_is_17_26_db(self, radar):
        assert calculate_snr(radar, 1.0, 200e3) == pytest.approx(17.26, abs=0.01)

    def test_noise_power_is_k_t0_b_f(self):
        expected = BOLTZMANN_CONSTANT * 290.0 * 1e6 * 10 ** 0.3  # about 7.99e-15 W
        assert noise_power_watts(290.0, 1e6, 3.0) == pytest.approx(expected, rel=1e-12)


class TestCODATA2018Constants:
    """Exact SI values after the 2019 redefinition (CODATA 2018)."""

    def test_speed_of_light(self):
        assert SPEED_OF_LIGHT == 299_792_458.0

    def test_boltzmann_constant(self):
        assert BOLTZMANN_CONSTANT == 1.380649e-23

    def test_planck_constant(self):
        assert PLANCK_CONSTANT == 6.62607015e-34

    def test_standard_temperature(self):
        """T0 = 290 K, the reference temperature of the noise figure (IEEE)."""
        assert STANDARD_TEMPERATURE == 290.0

    def test_standard_pressure(self):
        """1013.25 hPa, the ITU-R reference atmosphere."""
        assert STANDARD_PRESSURE == 1013.25


def test_xband_oxygen_attenuation_is_below_0_02_db_per_km():
    # Sea level, 15 C: X-band lies far below the 60 GHz oxygen complex
    # (ITU-R P.676-13, Annex 1). The 60 GHz value itself is checked
    # against the ITU validation workbook in test_atmospheric_p676.py.
    assert ITU_R_P676.specific_attenuation_oxygen(10.0) < 0.02


def _swerling_samples(model, mean_rcs=10.0, n_samples=10_000, seed=314159):
    rng = np.random.default_rng(seed)
    return np.array(
        [SwerlingRCS.generate_rcs(mean_rcs, model, rng=rng) for _ in range(n_samples)]
    )


class TestSwerlingRCSDistributions:
    """
    Swerling (1960): case 0 is constant, cases 1 and 2 are exponential in RCS
    (chi-square with 2 degrees of freedom), cases 3 and 4 are chi-square with 4
    degrees of freedom, i.e. Gamma(shape 2, scale mean/2).
    """

    def test_swerling_0_rcs_is_constant(self):
        samples = _swerling_samples(SwerlingModel.SWERLING_0, n_samples=100)
        assert np.all(samples == 10.0)

    @pytest.mark.slow
    def test_swerling_1_rcs_is_exponential(self):
        samples = _swerling_samples(SwerlingModel.SWERLING_1)
        _, p_value = stats.kstest(samples, stats.expon(scale=10.0).cdf)
        assert p_value > 0.05

    @pytest.mark.slow
    def test_swerling_3_rcs_is_chi_square_with_four_degrees_of_freedom(self):
        samples = _swerling_samples(SwerlingModel.SWERLING_3)
        _, p_value = stats.kstest(samples, stats.gamma(2, scale=10.0 / 2).cdf)
        assert p_value > 0.05


class TestDopplerShift:
    """fd = -2 vr / lambda with vr > 0 receding (Skolnik 2008)."""

    @pytest.fixture
    def radar_10ghz(self):
        return RadarParameters(frequency=10e9, power_transmitted=1000, antenna_gain_tx=30)

    def test_approaching_target_has_positive_doppler(self, radar_10ghz):
        target_pos = np.array([1000.0, 0.0, 0.0])
        target_vel = np.array([-100.0, 0.0, 0.0])
        fd = calculate_doppler_shift(radar_10ghz, target_pos, target_vel)
        assert fd == pytest.approx(2 * 100 / radar_10ghz.wavelength, abs=1.0)

    def test_receding_target_has_negative_doppler(self, radar_10ghz):
        target_pos = np.array([1000.0, 0.0, 0.0])
        target_vel = np.array([100.0, 0.0, 0.0])
        fd = calculate_doppler_shift(radar_10ghz, target_pos, target_vel)
        assert fd == pytest.approx(-2 * 100 / radar_10ghz.wavelength, abs=1.0)


@pytest.mark.parametrize("frequency", [3e9, 10e9, 60e9])
def test_wavelength_is_c_over_f(frequency):
    radar = RadarParameters(frequency=frequency, power_transmitted=1000, antenna_gain_tx=30)
    assert radar.wavelength == pytest.approx(SPEED_OF_LIGHT / frequency, rel=1e-10)


class TestRadarEquationScaling:
    @pytest.fixture
    def radar(self):
        return RadarParameters(
            frequency=10e9,
            power_transmitted=1000,
            antenna_gain_tx=30,
            noise_figure=4.0,
            system_losses_tx=2.0,
            system_losses_rx=2.0,
        )

    def test_received_power_falls_as_range_to_the_fourth(self, radar):
        ratio = calculate_received_power(radar, 1.0, 10e3) / calculate_received_power(
            radar, 1.0, 20e3
        )
        assert ratio == pytest.approx(16.0, rel=0.01)

    def test_ten_times_the_rcs_adds_10_db_of_snr(self, radar):
        snr_1m2 = calculate_snr(radar, 1.0, 50e3)
        snr_10m2 = calculate_snr(radar, 10.0, 50e3)
        assert snr_10m2 - snr_1m2 == pytest.approx(10.0, abs=0.5)
