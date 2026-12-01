"""
System noise temperature: Ts = Ta + T0 (F - 1), N = k Ts B.

Reference values are worked by hand from the definition of the noise figure
(Blake 1980, Sec. 4.1; Skolnik 2008, Sec. 2.5).
"""

import numpy as np
import pytest

from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.physics.radar_equation import (
    RadarParameters,
    calculate_snr,
    noise_power_watts,
    system_noise_temperature,
)

K = 1.380649e-23


def test_standard_antenna_temperature_gives_ktbf():
    # Ta = T0: Ts = T0 F, so N = k T0 B F. 3 dB noise figure, 1 MHz.
    assert system_noise_temperature(290.0, 3.0) == pytest.approx(290.0 * 10**0.3)
    assert noise_power_watts(290.0, 1e6, 3.0) == pytest.approx(K * 290.0 * 1e6 * 10**0.3)


def test_cold_sky_antenna_lowers_the_noise_by_the_hand_computed_amount():
    # Ta = 50 K, F = 2 (3.0103 dB): Ts = 50 + 290 = 340 K instead of 580 K.
    noise_figure_db = 10 * np.log10(2.0)
    assert system_noise_temperature(50.0, noise_figure_db) == pytest.approx(340.0)
    ratio_db = 10 * np.log10(noise_power_watts(290.0, 1e6, noise_figure_db) / noise_power_watts(50.0, 1e6, noise_figure_db))
    assert ratio_db == pytest.approx(10 * np.log10(580.0 / 340.0))  # 2.32 dB


def test_noise_figure_is_not_applied_to_the_antenna_temperature():
    # With a noiseless receiver (F = 1) the noise is k Ta B exactly.
    assert noise_power_watts(120.0, 2e6, 0.0) == pytest.approx(K * 120.0 * 2e6)


def test_snr_follows_the_antenna_temperature():
    def snr(temperature):
        radar = RadarParameters(
            frequency=3e9, power_transmitted=1e5, antenna_gain_tx=35.0, noise_figure=3.0103,
            temperature=temperature, noise_bandwidth=1e6,
        )
        return calculate_snr(radar, 1.0, 50_000.0)

    assert snr(50.0) - snr(290.0) == pytest.approx(10 * np.log10(580.0 / 340.0), abs=1e-3)


def _scenario(receiver: dict) -> dict:
    return {
        "scenario": {"name": "noise"},
        "radar": {"frequency_hz": 3e9, "power_watts": 1e5, "receiver": receiver},
        "targets": [],
    }


def test_scenario_key_and_its_old_name_mean_the_same():
    new = ScenarioLoader.from_dict(_scenario({"antenna_temperature_k": 80.0}))
    old = ScenarioLoader.from_dict(_scenario({"system_temperature_k": 80.0}))
    assert new.warnings == [] and old.warnings == []
    assert new.create_simulation_engine().radar.antenna_temperature_k == 80.0
    assert old.create_simulation_engine().radar.antenna_temperature_k == 80.0
