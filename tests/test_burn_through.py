"""Self-screening burn-through range against the jamming-to-signal ratio."""

import numpy as np
import pytest

from radarsim.physics.ecm import ECMSimulator

# Pt = 100 kW, Gt = 35 dB, Pj = 1 kW, Gj = 6 dBi, Bj = 100 MHz, Br = 1 MHz,
# sigma = 1 m^2, required SNR 13 dB.
RADAR_POWER_W = 100e3
RADAR_GAIN = 10 ** (35.0 / 10)
RADAR_BANDWIDTH_HZ = 1e6
JAMMER_POWER_W = 1000.0
JAMMER_GAIN = 10 ** (6.0 / 10)
JAMMER_BANDWIDTH_HZ = 100e6
TARGET_RCS_M2 = 1.0
REQUIRED_SNR_DB = 13.0


@pytest.fixture
def simulator():
    return ECMSimulator(radar_wavelength=0.03)


def _jsr_db(simulator, range_m):
    """J/S of a jammer carried by the target at ``range_m`` (self-screening)."""
    position = np.array([range_m, 0.0, 0.0])
    return simulator.calculate_jsr(
        radar_pos=np.zeros(3),
        target_pos=position,
        jammer_pos=position,
        radar_power=RADAR_POWER_W,
        radar_gain=RADAR_GAIN,
        jammer_power=JAMMER_POWER_W,
        target_rcs=TARGET_RCS_M2,
        radar_bandwidth=RADAR_BANDWIDTH_HZ,
        jammer_bandwidth=JAMMER_BANDWIDTH_HZ,
        jammer_gain=JAMMER_GAIN,
    )


def test_jsr_at_burn_through_range_equals_minus_required_snr(simulator):
    # Self-screening jammer equation, Schleher (1999): at R_bt the
    # echo exceeds the jamming by exactly the required SNR.
    burn_through_m = simulator.calculate_burn_through_range(
        radar_power_watts=RADAR_POWER_W,
        radar_gain_linear=RADAR_GAIN,
        jammer_power_watts=JAMMER_POWER_W,
        jammer_gain_linear=JAMMER_GAIN,
        target_rcs_m2=TARGET_RCS_M2,
        required_snr_linear=10 ** (REQUIRED_SNR_DB / 10),
        radar_bandwidth_hz=RADAR_BANDWIDTH_HZ,
        jammer_bandwidth_hz=JAMMER_BANDWIDTH_HZ,
    )

    assert _jsr_db(simulator, burn_through_m) == pytest.approx(-REQUIRED_SNR_DB, abs=0.01)
    assert _jsr_db(simulator, 0.5 * burn_through_m) < -REQUIRED_SNR_DB
    assert _jsr_db(simulator, 2.0 * burn_through_m) > -REQUIRED_SNR_DB
